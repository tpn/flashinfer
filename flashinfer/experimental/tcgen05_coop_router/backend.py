"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""Experimental SM10x ``tcgen05`` Tensor Memory + ``cuda.coop.cutlass`` fused MoE router.

Fuses the BF16 MoE router projection GEMM (``[M, H] x [E, H]^T`` accumulated in
Tensor Memory via warp-specialized TMA + ``tcgen05.mma``) directly with a
TMEM-to-register ``coop.topk_max_pairs`` + ``coop.reduce`` + ``exp2`` +
``coop.sum`` Top-K softmax renormalization epilogue in a single kernel launch,
avoiding the intermediate ``[M, E]`` HBM logits round-trip.
"""

import functools
import hashlib
import os
from typing import Any, Callable, Optional

import torch

from ...cute_dsl.availability import (
    is_cuda_coop_cutlass_available,
    is_cute_dsl_arch_supported,
)
from ...jit.cute_dsl_core import _hash_source_files, build_and_load_cute_dsl_kernel
from ...utils import get_compute_capability

SUPPORTED_EXPERT_COUNTS = (128, 256)
MAX_SUPPORTED_HIDDEN_SIZE = 4096
HIDDEN_TILE_DIM = 128
EXPERT_TILE = 128
MAX_ROWS = 8
THREADS = 192
LOAD_WARP = 5
MMA_WARP = 4
STORE_WARPS = 4
ALIGN = 128
NEG_INF = -3.4028234663852886e38
LOG2_E = 1.4426950408889634

_MODULE_NAME = "tcgen05_coop_router"
_KERNEL_CACHE: dict[tuple[Any, ...], Callable[..., Any]] = {}
_SOURCE_SHA256: Optional[str] = None


def _get_source_sha256() -> Optional[str]:
    global _SOURCE_SHA256
    if _SOURCE_SHA256 is None:
        try:
            _SOURCE_SHA256 = _hash_source_files((__file__,))
        except Exception:
            return None
    return _SOURCE_SHA256


@functools.cache
def _nvrtc_supported_archs() -> frozenset[int]:
    try:
        from cuda.bindings import nvrtc

        err, archs = nvrtc.nvrtcGetSupportedArchs()
        if int(err) == 0 and archs:
            return frozenset(int(a) for a in archs)
    except Exception:
        pass
    return frozenset()


def _is_arch_str_nvrtc_supported(arch_str: str, supported: frozenset[int]) -> bool:
    s = arch_str.strip().lower()
    for prefix in ("compute_", "compute", "sm_", "sm"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
            break
    suffix = ""
    if s and s[-1] in ("a", "f"):
        suffix = s[-1]
        s = s[:-1]
    if not s.isdigit():
        return False
    num = int(s)
    if num in supported:
        return True
    return suffix == "f" and ((num // 10) * 10) in supported


def _resolve_coop_gpu_arch_override(major: int, minor: int) -> Optional[str]:
    supported = _nvrtc_supported_archs()
    if not supported or (major * 10 + minor) in supported:
        return None
    env_arch = os.environ.get("CUTE_DSL_ARCH", "")
    if env_arch and _is_arch_str_nvrtc_supported(env_arch, supported):
        return None
    if (major * 10) in supported:
        try:
            from cutlass.base_dsl.arch import Arch

            family = f"sm_{major}0f"
            Arch[family]
            return family
        except Exception:
            return None
    return None


def is_tcgen05_coop_router_supported(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    top_k: int,
) -> bool:
    """Return ``True`` when the SM10x ``tcgen05`` + ``coop`` router supports the inputs."""
    if not is_cuda_coop_cutlass_available():
        return False
    if not hidden_states.is_cuda or not router_weight.is_cuda:
        return False
    if hidden_states.device != router_weight.device:
        return False
    if (
        hidden_states.dtype != torch.bfloat16
        or router_weight.dtype != torch.bfloat16
        or hidden_states.dim() != 2
        or router_weight.dim() != 2
    ):
        return False
    num_experts, hidden_size = router_weight.shape
    if hidden_states.shape[1] != hidden_size:
        return False
    if num_experts not in SUPPORTED_EXPERT_COUNTS:
        return False
    if (
        hidden_size < HIDDEN_TILE_DIM
        or hidden_size > MAX_SUPPORTED_HIDDEN_SIZE
        or (hidden_size % HIDDEN_TILE_DIM) != 0
    ):
        return False
    if top_k < 1 or top_k > 32 or top_k > num_experts:
        return False
    if hidden_states.stride(-1) != 1 or router_weight.stride(-1) != 1:
        return False
    if (hidden_states.data_ptr() % 16) != 0 or (router_weight.data_ptr() % 16) != 0:
        return False
    if (hidden_states.stride(0) * 2) % 16 != 0 or (
        router_weight.stride(0) * 2
    ) % 16 != 0:
        return False
    major, minor = get_compute_capability(hidden_states.device)
    return major == 10 and is_cute_dsl_arch_supported(major, minor)


def _validate_inputs(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    top_k: int,
    topk_ids: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    if not is_cuda_coop_cutlass_available():
        raise RuntimeError(
            "tcgen05_fused_router_topk_softmax requires cuda-coop-cutlass and a "
            "compatible CUDA 13.1-13.4 + nvidia-cutlass-dsl[cu13]>=4.9.0.dev1,<5 toolchain"
        )
    if not hidden_states.is_cuda or not router_weight.is_cuda:
        raise ValueError("hidden_states and router_weight must be CUDA tensors")
    if hidden_states.device != router_weight.device:
        raise ValueError(
            "hidden_states and router_weight must reside on the same device"
        )
    if hidden_states.dim() != 2 or router_weight.dim() != 2:
        raise ValueError(
            f"expected 2D hidden_states [M, H] and router_weight [E, H], got "
            f"{tuple(hidden_states.shape)} and {tuple(router_weight.shape)}"
        )
    if hidden_states.dtype != torch.bfloat16 or router_weight.dtype != torch.bfloat16:
        raise ValueError(
            f"expected bfloat16 hidden_states and router_weight, got "
            f"{hidden_states.dtype} and {router_weight.dtype}"
        )
    num_tokens, hidden_size = hidden_states.shape
    num_experts, weight_hidden = router_weight.shape
    if weight_hidden != hidden_size:
        raise ValueError(
            f"hidden dimension mismatch: hidden_states has H={hidden_size}, "
            f"router_weight has H={weight_hidden}"
        )
    if num_experts not in SUPPORTED_EXPERT_COUNTS:
        raise ValueError(
            f"num_experts must be in {SUPPORTED_EXPERT_COUNTS}, got {num_experts}"
        )
    if (
        hidden_size < HIDDEN_TILE_DIM
        or hidden_size > MAX_SUPPORTED_HIDDEN_SIZE
        or (hidden_size % HIDDEN_TILE_DIM) != 0
    ):
        raise ValueError(
            f"hidden_size must be a multiple of {HIDDEN_TILE_DIM} in "
            f"[{HIDDEN_TILE_DIM}, {MAX_SUPPORTED_HIDDEN_SIZE}], got {hidden_size}"
        )
    if top_k < 1 or top_k > 32 or top_k > num_experts:
        raise ValueError(f"top_k must be in [1, 32] and <= num_experts, got {top_k}")
    if hidden_states.stride(-1) != 1 or router_weight.stride(-1) != 1:
        raise ValueError(
            "hidden_states and router_weight must be row-major contiguous along H"
        )
    if (hidden_states.data_ptr() % 16) != 0 or (router_weight.data_ptr() % 16) != 0:
        raise ValueError(
            "hidden_states and router_weight base pointers must be 16-byte aligned"
        )
    if (hidden_states.stride(0) * 2) % 16 != 0 or (
        router_weight.stride(0) * 2
    ) % 16 != 0:
        raise ValueError(
            "hidden_states and router_weight row strides must be 16-byte aligned"
        )

    major, minor = get_compute_capability(hidden_states.device)
    if major != 10 or not is_cute_dsl_arch_supported(major, minor):
        raise RuntimeError(
            f"tcgen05_fused_router_topk_softmax requires an SM10x device with "
            f"CuTe DSL arch support and tcgen05/TMEM, found sm_{major}{minor}"
        )

    if topk_ids is None:
        out_ids = torch.empty(
            (num_tokens, top_k), device=hidden_states.device, dtype=torch.int32
        )
    else:
        if (
            not topk_ids.is_cuda
            or topk_ids.device != hidden_states.device
            or topk_ids.dtype != torch.int32
            or tuple(topk_ids.shape) != (num_tokens, top_k)
            or not topk_ids.is_contiguous()
        ):
            raise ValueError(
                f"topk_ids must be a contiguous CUDA int32 tensor of shape "
                f"({num_tokens}, {top_k}) on {hidden_states.device}"
            )
        out_ids = topk_ids

    if topk_weights is None:
        out_weights = torch.empty(
            (num_tokens, top_k), device=hidden_states.device, dtype=torch.float32
        )
    else:
        if (
            not topk_weights.is_cuda
            or topk_weights.device != hidden_states.device
            or topk_weights.dtype != torch.float32
            or tuple(topk_weights.shape) != (num_tokens, top_k)
            or not topk_weights.is_contiguous()
        ):
            raise ValueError(
                f"topk_weights must be a contiguous CUDA float32 tensor of shape "
                f"({num_tokens}, {top_k}) on {hidden_states.device}"
            )
        out_weights = topk_weights

    return out_ids, out_weights


def _build_tcgen05_router_kernel(num_experts: int, top_k: int) -> Any:
    import cuda.bindings.driver as cuda
    import cuda.coop.cutlass as coop
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cutlass.cute.nvgpu import cpasync, tcgen05

    class FusedTcgen05RouterTopKSoftmax:
        """Fused ``[M, H] x [E, H]^T`` ``tcgen05`` BF16 GEMM -> TMEM -> ``coop`` Top-K softmax."""

        def __init__(self, experts: int, k: int) -> None:
            self.num_experts = experts
            self.e_tiles = experts // EXPERT_TILE
            self.top_k = k
            self.tile = (EXPERT_TILE, MAX_ROWS, HIDDEN_TILE_DIM)
            self.threads = THREADS
            self.w_stages = 3
            self.x_stages = 2
            self.tmem_columns = 32

        @cute.jit
        def __call__(
            self,
            x: cute.Tensor,
            w_router: cute.Tensor,
            topk_ids: cute.Tensor,
            topk_weights: cute.Tensor,
            num_tokens: cutlass.Int32,
            hidden_size: cutlass.Int32,
            stream: cuda.CUstream,
        ) -> None:
            m_ctas = (num_tokens + MAX_ROWS - 1) // MAX_ROWS
            k_tiles = hidden_size // HIDDEN_TILE_DIM
            k_major = cute.nvgpu.OperandMajorMode.K

            matrix_w = cute.make_tensor(
                cute.recast_ptr(w_router.iterator, dtype=cutlass.BFloat16),
                cute.make_layout(
                    (EXPERT_TILE, HIDDEN_TILE_DIM, self.e_tiles, k_tiles),
                    stride=(
                        w_router.stride[0],
                        1,
                        EXPERT_TILE * w_router.stride[0],
                        HIDDEN_TILE_DIM,
                    ),
                ),
            )
            matrix_x = cute.make_tensor(
                cute.recast_ptr(x.iterator, dtype=cutlass.BFloat16),
                cute.make_layout(
                    (num_tokens, HIDDEN_TILE_DIM, k_tiles),
                    stride=(x.stride[0], 1, HIDDEN_TILE_DIM),
                ),
            )

            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cutlass.BFloat16,
                k_major,
                k_major,
                cutlass.Float32,
                tcgen05.CtaGroup.ONE,
                self.tile[:2],
            )
            layout_w = sm100_utils.make_smem_layout_a(
                tiled_mma, self.tile, cutlass.BFloat16, self.w_stages
            )
            layout_x = sm100_utils.make_smem_layout_b(
                tiled_mma, self.tile, cutlass.BFloat16, self.x_stages
            )
            tma_w, tensor_w = cute.nvgpu.make_tiled_tma_atom_A(
                cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
                matrix_w,
                cute.slice_(layout_w, (None, None, None, 0)),
                self.tile,
                tiled_mma,
            )
            tma_x, tensor_x = cute.nvgpu.make_tiled_tma_atom_B(
                cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
                matrix_x,
                cute.slice_(layout_x, (None, None, None, 0)),
                self.tile,
                tiled_mma,
            )
            self.kernel(
                tiled_mma,
                tma_w,
                tensor_w,
                tma_x,
                tensor_x,
                topk_ids,
                topk_weights,
                layout_w,
                layout_x,
                num_tokens,
                k_tiles,
            ).launch(
                grid=(m_ctas, 1, 1),
                block=(self.threads, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_w: cute.CopyAtom,
            tensor_w: cute.Tensor,
            tma_x: cute.CopyAtom,
            tensor_x: cute.Tensor,
            topk_ids: cute.Tensor,
            topk_weights: cute.Tensor,
            layout_w: cute.ComposedLayout,
            layout_x: cute.ComposedLayout,
            num_tokens: cutlass.Int32,
            k_tiles: cutlass.Int32,
        ) -> None:
            thread, _, _ = cute.arch.thread_idx()
            m_cta, _, _ = cute.arch.block_idx()
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            local_thread = thread % EXPERT_TILE

            @cute.struct
            class RouterSharedStorage:
                w_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.w_stages]
                x_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.x_stages]
                acc_barriers: cute.struct.MemRange[cutlass.Int64, 2]
                tmem_address: cutlass.Int32
                scalar_bcast: cutlass.Float32

            shared = utils.SmemAllocator()
            storage = shared.allocate(RouterSharedStorage)
            scratch = coop.TempStorage()
            block = coop.this_block()

            tmem = utils.TmemAllocator(
                storage.tmem_address.ptr,
                barrier_for_retrieve=pipeline.NamedBarrier(1, self.threads),
            )
            tmem_pool = tmem.reserve(self.tmem_columns)
            tmem.relinquish_alloc_permit()
            base = tmem_pool.base_ptr

            shared_w = shared.allocate_tensor(
                cutlass.BFloat16, layout_w.outer, ALIGN, layout_w.inner
            )
            shared_x = shared.allocate_tensor(
                cutlass.BFloat16, layout_x.outer, ALIGN, layout_x.inner
            )
            accumulator = tmem_pool.allocate_tensor(
                tiled_mma.make_fragment_C(
                    cute.append(
                        tiled_mma.partition_shape_C(self.tile[:2]), self.e_tiles
                    )
                ).layout,
                cutlass.Float32,
            )
            fragment_w = tiled_mma.make_fragment_A(shared_w)
            fragment_x = tiled_mma.make_fragment_B(shared_x)

            producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            w_producer, w_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.w_barriers.data_ptr(),
                num_stages=self.w_stages,
                producer_group=producer_group,
                consumer_group=consumer_group,
                tx_count=cute.size_in_bytes(cutlass.BFloat16, shared_w.layout)
                // self.w_stages,
            ).make_participants()
            x_producer, x_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.x_barriers.data_ptr(),
                num_stages=self.x_stages,
                producer_group=producer_group,
                consumer_group=consumer_group,
                tx_count=cute.size_in_bytes(cutlass.BFloat16, shared_x.layout)
                // self.x_stages,
            ).make_participants()
            acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_barriers.data_ptr(),
                num_stages=1,
                producer_group=producer_group,
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32 * STORE_WARPS
                ),
            ).make_participants()

            mma_slice = tiled_mma.get_slice(0)
            w_tile = cute.local_tile(
                tensor_w, (EXPERT_TILE, HIDDEN_TILE_DIM), (None, None, None, None)
            )
            load_w_dst, load_w_src = cpasync.tma_partition(
                tma_w,
                0,
                cute.make_layout(1),
                cute.group_modes(shared_w, 0, 3),
                cute.group_modes(mma_slice.partition_A(w_tile), 0, 3),
            )
            load_w_dst = cute.filter_zeros(load_w_dst)
            load_w_src = cute.filter_zeros(load_w_src)

            x_tile = cute.local_tile(
                tensor_x, (MAX_ROWS, HIDDEN_TILE_DIM), (None, None, None)
            )
            load_x_dst, load_x_src = cpasync.tma_partition(
                tma_x,
                0,
                cute.make_layout(1),
                cute.group_modes(shared_x, 0, 3),
                cute.group_modes(mma_slice.partition_B(x_tile), 0, 3),
            )
            load_x_dst = cute.filter_zeros(load_x_dst)
            load_x_src = cute.filter_zeros(load_x_src)

            atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(MAX_ROWS), tcgen05.Pack.NONE),
                cutlass.Float32,
            )
            resident_layout = cute.make_layout(
                (EXPERT_TILE, MAX_ROWS), stride=(1 << 16, 1)
            )
            resident = cute.make_tensor(base, resident_layout)
            tiled_copy = tcgen05.make_tmem_copy(atom, resident)
            thread_copy = tiled_copy.get_slice(local_thread)
            regs_e0 = cute.make_fragment_like(
                thread_copy.partition_D(
                    cute.make_identity_tensor((EXPERT_TILE, MAX_ROWS))
                ),
                cutlass.Float32,
            )
            regs_e1 = cute.make_fragment_like(regs_e0, cutlass.Float32)

            if warp == LOAD_WARP:
                for kt in cutlass.range(k_tiles):
                    x_empty = x_producer.acquire_and_advance()
                    cute.copy(
                        tma_x,
                        load_x_src[None, m_cta, 0, kt],
                        load_x_dst[None, x_empty.index],
                        tma_bar_ptr=x_empty.barrier,
                    )
                    for et in cutlass.range_constexpr(self.e_tiles):
                        w_empty = w_producer.acquire_and_advance()
                        cute.copy(
                            tma_w,
                            load_w_src[None, 0, 0, et, kt],
                            load_w_dst[None, w_empty.index],
                            tma_bar_ptr=w_empty.barrier,
                        )
            elif warp == MMA_WARP:
                acc_empty = acc_producer.acquire_and_advance()
                for kt in cutlass.range(k_tiles):
                    x_full = x_consumer.wait_and_advance()
                    for et in cutlass.range_constexpr(self.e_tiles):
                        w_full = w_consumer.wait_and_advance()
                        partial = accumulator[None, None, None, et]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, kt > 0)
                        for depth in cutlass.range(
                            cute.size(fragment_w, mode=[2]), unroll_full=True
                        ):
                            cute.gemm(
                                tiled_mma,
                                partial,
                                fragment_w[None, None, depth, w_full.index],
                                fragment_x[None, None, depth, x_full.index],
                                partial,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        w_full.release()
                    x_full.release()
                acc_empty.commit()
            elif warp < STORE_WARPS:
                acc_full = acc_consumer.wait_and_advance()
                cute.copy(
                    tiled_copy,
                    thread_copy.partition_S(
                        cute.make_tensor(
                            accumulator[None, None, None, 0].iterator, resident_layout
                        )
                    ),
                    regs_e0,
                )
                if cutlass.const_expr(self.e_tiles == 2):
                    cute.copy(
                        tiled_copy,
                        thread_copy.partition_S(
                            cute.make_tensor(
                                accumulator[None, None, None, 1].iterator,
                                resident_layout,
                            )
                        ),
                        regs_e1,
                    )
                cute.arch.fence_view_async_tmem_load()
                acc_full.release()

            cute.arch.barrier()
            tmem.free(base)

            neg_inf = cutlass.Float32(NEG_INF)
            log2_e = cutlass.Float32(LOG2_E)
            bcast = cute.make_tensor(storage.scalar_bcast.ptr, cute.make_layout(1))
            live_rows = cutlass.min(MAX_ROWS, num_tokens - m_cta * MAX_ROWS)

            for r in cutlass.range(live_rows):
                logits_td = coop.ThreadData(self.e_tiles, cutlass.Float32)
                experts_td = coop.ThreadData(self.e_tiles, cutlass.Int32)
                for i in cutlass.range_constexpr(self.e_tiles):
                    logits_td[i] = neg_inf
                    experts_td[i] = cutlass.Int32(-1)
                s0 = neg_inf
                s1 = neg_inf
                if thread < EXPERT_TILE:
                    for col in cutlass.range_constexpr(MAX_ROWS):
                        hit = r == col
                        s0 = cutlass.select_(hit, regs_e0[col], s0)
                        if cutlass.const_expr(self.e_tiles == 2):
                            s1 = cutlass.select_(hit, regs_e1[col], s1)
                    logits_td[0] = s0
                    experts_td[0] = thread
                    if cutlass.const_expr(self.e_tiles == 2):
                        logits_td[1] = s1
                        experts_td[1] = EXPERT_TILE + thread

                sel_s, sel_e = coop.topk_max_pairs(
                    block,
                    logits_td,
                    experts_td,
                    k=self.top_k,
                    valid_items=self.num_experts,
                    temp_storage=scratch,
                )

                max_in = coop.ThreadData(self.e_tiles, cutlass.Float32)
                for i in cutlass.range_constexpr(self.e_tiles):
                    pos = thread * self.e_tiles + i
                    max_in[i] = cutlass.select_(pos < self.top_k, sel_s[i], neg_inf)
                row_max = coop.reduce(
                    block, max_in, binary_op="max", temp_storage=scratch
                )
                if thread == 0:
                    bcast[0] = row_max
                cute.arch.barrier()
                max_val = bcast[0]

                exp_td = coop.ThreadData(self.e_tiles, cutlass.Float32)
                for i in cutlass.range_constexpr(self.e_tiles):
                    pos = thread * self.e_tiles + i
                    ev = cutlass.Float32(0.0)
                    if pos < self.top_k:
                        ev = cute.arch.exp2((sel_s[i] - max_val) * log2_e)
                    exp_td[i] = ev
                row_sum = coop.sum(block, exp_td, temp_storage=scratch)
                if thread == 0:
                    bcast[0] = cutlass.Float32(1.0) / row_sum
                cute.arch.barrier()
                inv_sum = bcast[0]

                tok = m_cta * MAX_ROWS + r
                for i in cutlass.range_constexpr(self.e_tiles):
                    pos = thread * self.e_tiles + i
                    if pos < self.top_k:
                        topk_ids[tok, pos] = sel_e[i]
                        topk_weights[tok, pos] = exp_td[i] * inv_sum
                cute.arch.barrier()

    return FusedTcgen05RouterTopKSoftmax(num_experts, top_k)


def _get_compiled_router(
    device: torch.device,
    num_experts: int,
    top_k: int,
    x_wide: bool,
    w_wide: bool,
) -> Callable[..., Any]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    major, minor = get_compute_capability(torch.device("cuda", dev_idx))
    arch_override = _resolve_coop_gpu_arch_override(major, minor)
    cache_key = (dev_idx, num_experts, top_k, x_wide, w_wide, arch_override)
    cached = _KERNEL_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Warm up tcgen05_fused_router_topk_softmax before CUDA graph capture"
        )

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    compile_options = "--enable-tvm-ffi"
    if arch_override is not None:
        compile_options = f"{compile_options} --gpu-arch {arch_override}"

    key_digest = hashlib.sha256(repr(cache_key[1:]).encode()).hexdigest()[:12]
    kernel_name = f"router_e{num_experts}_k{top_k}_{key_digest}"
    inst = _build_tcgen05_router_kernel(num_experts, top_k)

    def _compile_specialization(no_jit_engine: bool) -> Any:
        x_stride = cute.sym_int64 if x_wide else cute.sym_int
        w_stride = cute.sym_int64 if w_wide else cute.sym_int
        t_x = cute.runtime.make_fake_tensor(
            cutlass.BFloat16,
            (cute.sym_int(), cute.sym_int()),
            (x_stride(divisibility=8), 1),
            assumed_align=16,
        )
        t_w = cute.runtime.make_fake_tensor(
            cutlass.BFloat16,
            (num_experts, cute.sym_int()),
            (w_stride(divisibility=8), 1),
            assumed_align=16,
        )
        t_ids = cute.runtime.make_fake_tensor(
            cutlass.Int32,
            (cute.sym_int(), top_k),
            (top_k, 1),
            assumed_align=4,
        )
        t_weights = cute.runtime.make_fake_tensor(
            cutlass.Float32,
            (cute.sym_int(), top_k),
            (top_k, 1),
            assumed_align=4,
        )
        with torch.cuda.device(dev_idx):
            return cute.compile(
                inst,
                t_x,
                t_w,
                t_ids,
                t_weights,
                cutlass.Int32(8),
                cutlass.Int32(2048),
                cuda.CUstream(0),
                options=compile_options,
                no_jit_engine=no_jit_engine,
            )

    with torch.cuda.device(dev_idx):
        compiled = build_and_load_cute_dsl_kernel(
            _MODULE_NAME,
            kernel_name,
            lambda: _compile_specialization(False),
            extra_key_files=(__file__,),
            export_compile_fn=lambda: _compile_specialization(True),
            source_sha256=_get_source_sha256(),
        )
    _KERNEL_CACHE[cache_key] = compiled
    return compiled


def run_tcgen05_fused_router_topk_softmax(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    *,
    top_k: int,
    topk_ids: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the fused SM10x ``tcgen05`` + ``cuda.coop.cutlass`` Top-K softmax MoE router."""
    out_ids, out_weights = _validate_inputs(
        hidden_states, router_weight, top_k, topk_ids, topk_weights
    )
    num_tokens, hidden_size = hidden_states.shape
    if num_tokens == 0:
        return out_ids, out_weights

    num_experts = int(router_weight.shape[0])
    x_wide = (num_tokens * hidden_states.stride(0)) >= 2**31
    w_wide = (num_experts * router_weight.stride(0)) >= 2**31
    fn = _get_compiled_router(
        device=hidden_states.device,
        num_experts=num_experts,
        top_k=int(top_k),
        x_wide=x_wide,
        w_wide=w_wide,
    )
    fn(
        hidden_states,
        router_weight,
        out_ids,
        out_weights,
        int(num_tokens),
        int(hidden_size),
        torch.cuda.current_stream(hidden_states.device).cuda_stream,
    )
    return out_ids, out_weights
