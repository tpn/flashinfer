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

"""Fused CuTe DSL + ``cuda.coop.cutlass`` route-packing kernels for W4A16 MoE.

Fuses per-expert route counting in shared memory (``coop.histogram_init`` +
``coop.histogram_composite`` with a sentinel padding bin, plus per-tile
``coop.histogram`` batch reservation in multi-CTA scatter), block-size alignment
and prefix scan (``coop.exclusive_sum``), active-expert compaction + M-tile
expert schedule expansion (``coop.exchange`` + ``coop.run_length_decode_into``),
and disjoint single-write route permutation + padding/tail sentinel fill.

Both the single-CTA path (``numel <= 8192``, 1 kernel launch) and the 3-stage
multi-CTA path (``numel > 8192``, 1 TVM-FFI call, zero dynamic allocations) are
100% CUDA-graph capture safe across decode and large-batch prefill.
"""

import functools
from typing import Any, Callable

import cuda.coop.cutlass as coop
import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass.cute.runtime import make_fake_compact_tensor

from flashinfer.jit.cute_dsl_core import (
    _hash_source_files,
    build_and_load_cute_dsl_kernel,
)
from flashinfer.utils import get_compute_capability

_SmemAllocator = (
    getattr(getattr(cutlass, "memory", None), "SmemAllocator", None)
    or cutlass.utils.SmemAllocator
)
_HAS_HISTOGRAM_COMPOSITE = hasattr(coop, "histogram_init") and hasattr(
    coop, "histogram_composite"
)

MAX_COOP_ROUTE_PACK_EXPERTS = 2048
_MULTI_CTA_THRESHOLD = 8192
_MULTI_CTA_COUNT = 16
_RLD_DECODED_ITEMS_PER_THREAD = 4

_MODULE_NAME = "w4a16_route_pack_coop"
_KERNEL_CACHE: dict[tuple[Any, ...], Callable[..., Any]] = {}
_FAILED_COMPILE_KEYS: set[tuple[Any, ...]] = set()
_SOURCE_SHA256: str | None = None


class CoopRoutePackCompileError(RuntimeError):
    """Raised when ``cuda.coop.cutlass`` kernel compilation fails for a specialization."""


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _get_source_sha256() -> str | None:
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


def _resolve_coop_gpu_arch_override(major: int, minor: int) -> str | None:
    """Return a family-conditional ``--gpu-arch`` override when NVRTC predates
    the device's minor arch (e.g. ``sm_100f`` on Vera Rubin ``SM107`` with
    NVRTC 13.1--13.3, where CuTe DSL 4.9 auto-selects ``sm_107a``)."""
    supported = _nvrtc_supported_archs()
    if not supported or (major * 10 + minor) in supported:
        return None
    try:
        import os

        env_arch = os.environ.get("CUTE_DSL_ARCH", "")
        if env_arch and _is_arch_str_nvrtc_supported(env_arch, supported):
            return None
    except Exception:
        pass
    if (major * 10) in supported:
        try:
            from cutlass.base_dsl.arch import Arch

            family = f"sm_{major}0f"
            Arch[family]
            return family
        except Exception:
            return None
    return None


def _select_coop_tier(
    numel: int,
    max_packed_routes: int,
    num_experts: int,
) -> tuple[str, int, int]:
    """Select ``(tier_kind, block_threads, items_per_thread)`` for ``numel`` routes."""
    if numel <= 256:
        return ("single", 256, 1)
    if numel <= 1024:
        return ("single", 256, 4)
    if numel <= 4096:
        return ("single", 256, 16)
    if numel <= _MULTI_CTA_THRESHOLD:
        return ("single", 512, 16)
    if max_packed_routes >= _MULTI_CTA_COUNT * num_experts:
        return ("multi", 256, 8)
    return ("stream", 512, 8)


def _build_single_cta_coop_launcher(
    *,
    block_threads: int,
    items_per_thread: int,
    block_size: int,
    num_experts: int,
    has_expert_map: bool,
    streaming: bool,
):
    """Build a single-CTA fused ``cuda.coop.cutlass`` route-packing launcher."""
    bins = num_experts + 1
    bpt = _ceil_div(bins, block_threads)
    total_expert_slots = block_threads * bpt
    sentinel_bin = num_experts
    tile_items = block_threads * items_per_thread
    rld_ipt = _RLD_DECODED_ITEMS_PER_THREAD

    @cute.struct
    class SharedState:
        cursor: cute.struct.Align[
            cute.struct.MemRange[cutlass.Int32, total_expert_slots], 16
        ]
        expert_map_smem: cute.struct.Align[
            cute.struct.MemRange[cutlass.Int32, total_expert_slots], 16
        ]

    @cute.kernel
    def _single_cta_kernel(
        topk_ids: cute.Tensor,
        expert_map: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        expert_offsets: cute.Tensor,
        live_numel: cutlass.Int32,
        max_packed_routes: cutlass.Int32,
        max_route_blocks: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        smem = _SmemAllocator()
        s = smem.allocate(SharedState)
        s_cursor = s.cursor.get_tensor(cute.make_layout(total_expert_slots))
        s_emap = s.expert_map_smem.get_tensor(cute.make_layout(total_expert_slots))

        if cutlass.const_expr(has_expert_map):
            for e_idx in range(tidx, num_experts, block_threads):
                em_raw = expert_map[e_idx]
                s_emap[e_idx] = (
                    cutlass.Int32(em_raw)
                    if (em_raw >= 0 and em_raw < num_experts)
                    else cutlass.Int32(-1)
                )
            cute.arch.sync_threads()

        scratch = coop.TempStorage()
        block = coop.this_block()
        use_composite = _HAS_HISTOGRAM_COMPOSITE
        if cutlass.const_expr(use_composite):
            s_counts = coop.histogram_init(block, bins=bins)
        else:
            for b in cutlass.range_constexpr(bpt):
                s_cursor[tidx + b * block_threads] = cutlass.Int32(0)
            cute.arch.sync_threads()

        if cutlass.const_expr(not streaming):
            # Single-tile register path: read topk_ids ONCE in striped coalesced order.
            mapped_keys = coop.ThreadData(items_per_thread, cutlass.Uint32)
            route_indices = coop.ThreadData(items_per_thread, cutlass.Int32)
            for i in cutlass.range_constexpr(items_per_thread):
                r = tidx + i * block_threads
                route_indices[i] = r
                key = cutlass.Uint32(sentinel_bin)
                if r < live_numel:
                    raw_val = topk_ids[r]
                    # Check bounds at native width (int32 or int64) before narrowing.
                    if raw_val >= 0 and raw_val < num_experts:
                        raw_i32 = cutlass.Int32(raw_val)
                        if cutlass.const_expr(has_expert_map):
                            m_val = s_emap[raw_i32]
                            if m_val >= 0:
                                key = cutlass.Uint32(m_val)
                        else:
                            key = cutlass.Uint32(raw_i32)
                mapped_keys[i] = key

            if cutlass.const_expr(use_composite):
                coop.histogram_composite(
                    block,
                    mapped_keys,
                    s_counts,
                    algorithm="atomic",
                )
            else:
                tile_c = coop.histogram(
                    block,
                    mapped_keys,
                    bins=bins,
                    bins_per_thread=bpt,
                    algorithm="atomic",
                    temp_storage=scratch,
                )
                cute.arch.sync_threads()
                for b in cutlass.range_constexpr(bpt):
                    e_s = tidx + b * block_threads
                    if e_s < num_experts:
                        s_cursor[e_s] = tile_c[b]
                cute.arch.sync_threads()
        else:
            # Multi-tile streaming fallback: accumulate directly in shared counters.
            for tile_start in range(0, live_numel, tile_items):
                tile_keys = coop.ThreadData(items_per_thread, cutlass.Uint32)
                for i in cutlass.range_constexpr(items_per_thread):
                    r_cnt = tile_start + tidx + i * block_threads
                    key_cnt = cutlass.Uint32(sentinel_bin)
                    if r_cnt < live_numel:
                        raw_cnt_v = topk_ids[r_cnt]
                        if raw_cnt_v >= 0 and raw_cnt_v < num_experts:
                            raw_cnt_i32 = cutlass.Int32(raw_cnt_v)
                            if cutlass.const_expr(has_expert_map):
                                m_cnt_v = s_emap[raw_cnt_i32]
                                if m_cnt_v >= 0:
                                    key_cnt = cutlass.Uint32(m_cnt_v)
                            else:
                                key_cnt = cutlass.Uint32(raw_cnt_i32)
                    tile_keys[i] = key_cnt
                if cutlass.const_expr(use_composite):
                    coop.histogram_composite(
                        block,
                        tile_keys,
                        s_counts,
                        algorithm="atomic",
                    )
                else:
                    tile_c = coop.histogram(
                        block,
                        tile_keys,
                        bins=bins,
                        bins_per_thread=bpt,
                        algorithm="atomic",
                        temp_storage=scratch,
                    )
                    cute.arch.sync_threads()
                    for b in cutlass.range_constexpr(bpt):
                        e_s = tidx + b * block_threads
                        if e_s < num_experts:
                            s_cursor[e_s] = s_cursor[e_s] + tile_c[b]
                    cute.arch.sync_threads()

        # Read shared per-expert counts directly in blocked order -> exclusive_sum.
        raw_cnt = coop.ThreadData(bpt, cutlass.Int32)
        blks_td = coop.ThreadData(bpt, cutlass.Int32)
        pad_td = coop.ThreadData(bpt, cutlass.Int32)
        active_td = coop.ThreadData(bpt, cutlass.Int32)
        expert_id_td = coop.ThreadData(bpt, cutlass.Int32)

        for b in cutlass.range_constexpr(bpt):
            e = tidx * bpt + b
            expert_id_td[b] = e
            c = cutlass.Int32(0)
            if e < num_experts:
                if cutlass.const_expr(use_composite):
                    c = s_counts[e]
                else:
                    c = s_cursor[e]
            raw_cnt[b] = c
            blks = (c + (block_size - 1)) // block_size
            blks_td[b] = blks
            pad_td[b] = blks * block_size
            active_td[b] = cutlass.Int32(1) if blks > 0 else cutlass.Int32(0)
        if cutlass.const_expr(not use_composite):
            cute.arch.sync_threads()

        total_padded_td = coop.ThreadData(1, cutlass.Int32)
        offset_td = coop.exclusive_sum(
            block, pad_td, temp_storage=scratch, aggregate_output=total_padded_td
        )
        total_padded = total_padded_td[0]

        for b in cutlass.range_constexpr(bpt):
            e = tidx * bpt + b
            if e < num_experts:
                off_val = offset_td[b]
                s_cursor[e] = off_val
                expert_offsets[e] = off_val
        if tidx == 0:
            expert_offsets[num_experts] = total_padded
            packed_route_count[0] = total_padded

        # Bijective active-first compaction so all positive run lengths strictly precede
        # trailing zeros (required by coop.run_length_decode_into), then decode M-tiles.
        num_active_td = coop.ThreadData(1, cutlass.Int32)
        act_rank_td = coop.exclusive_sum(
            block, active_td, temp_storage=scratch, aggregate_output=num_active_td
        )
        num_active = num_active_td[0]
        dest_rank = coop.ThreadData(bpt, cutlass.Int32)
        for b in cutlass.range_constexpr(bpt):
            k = tidx * bpt + b
            ar = act_rank_td[b]
            dest_rank[b] = ar if active_td[b] > 0 else (num_active + (k - ar))

        compact_experts = coop.exchange(
            block, expert_id_td, mode="scatter_to_blocked", ranks=dest_rank
        )
        compact_blks = coop.exchange(
            block, blks_td, mode="scatter_to_blocked", ranks=dest_rank
        )
        decoded_blocks = cutlass.Int32(
            coop.run_length_decode_into(
                block,
                compact_experts,
                compact_blks,
                block_expert_ids,
                decoded_items_per_thread=rld_ipt,
                temp_storage=scratch,
            )
        )

        for b_idx in range(decoded_blocks + tidx, max_route_blocks, block_threads):
            block_expert_ids[b_idx] = cutlass.Int32(-1)

        cute.arch.sync_threads()

        # Disjoint single-write scatter of valid route indices + sentinel fill of gaps & tail.
        if cutlass.const_expr(not streaming):
            for i in cutlass.range_constexpr(items_per_thread):
                e_u32 = mapped_keys[i]
                if e_u32 < cutlass.Uint32(num_experts):
                    e_i32 = cutlass.Int32(e_u32)
                    dst = cutlass.Int32(
                        cute.arch.atomic_add(
                            s_cursor.iterator + e_i32,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                    )
                    packed_route_indices[dst] = route_indices[i]
        else:
            for tile_start_s in range(0, live_numel, tile_items):
                for i in cutlass.range_constexpr(items_per_thread):
                    r_sct = tile_start_s + tidx + i * block_threads
                    if r_sct < live_numel:
                        raw_sct = topk_ids[r_sct]
                        if raw_sct >= 0 and raw_sct < num_experts:
                            raw_sct_i32 = cutlass.Int32(raw_sct)
                            if cutlass.const_expr(has_expert_map):
                                mapped_sct = s_emap[raw_sct_i32]
                                if mapped_sct >= 0:
                                    dst_m = cutlass.Int32(
                                        cute.arch.atomic_add(
                                            s_cursor.iterator + mapped_sct,
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                    )
                                    packed_route_indices[dst_m] = r_sct
                            else:
                                dst_u = cutlass.Int32(
                                    cute.arch.atomic_add(
                                        s_cursor.iterator + raw_sct_i32,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                                )
                                packed_route_indices[dst_u] = r_sct

        # Fill per-expert block padding gaps [offset[e] + count[e], offset[e] + padded[e]).
        for b in cutlass.range_constexpr(bpt):
            e = tidx * bpt + b
            if e < num_experts:
                for g in range(offset_td[b] + raw_cnt[b], offset_td[b] + pad_td[b]):
                    packed_route_indices[g] = live_numel

        # Coalesced fill of unused tail [total_padded, max_packed_routes).
        for t_idx in range(total_padded + tidx, max_packed_routes, block_threads):
            packed_route_indices[t_idx] = live_numel

    @cute.jit
    def _launch_single_cta(
        topk_ids: cute.Tensor,
        expert_map: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        expert_offsets: cute.Tensor,
        live_numel: cutlass.Int32,
        max_packed_routes: cutlass.Int32,
        max_route_blocks: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        _single_cta_kernel(
            topk_ids,
            expert_map,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            expert_offsets,
            live_numel,
            max_packed_routes,
            max_route_blocks,
        ).launch(grid=(1, 1, 1), block=(block_threads, 1, 1), stream=stream)

    return _launch_single_cta


def _build_multi_cta_coop_launcher(
    *,
    num_ctas: int,
    block_threads: int,
    items_per_thread: int,
    block_size: int,
    num_experts: int,
    has_expert_map: bool,
):
    """Build a 3-stage multi-CTA ``cuda.coop.cutlass`` launcher for large prefill.

    Emits all three stages inside a single TVM-FFI host entry point with zero
    extra allocations (reusing ``packed_route_indices[:num_ctas * num_experts]``
    for per-CTA histograms in Stage 1, consumed into registers before ``sync_threads``
    in single-CTA Stage 2), making large-batch prefill 100% CUDA-graph safe.
    """
    bins = num_experts + 1
    bpt = _ceil_div(bins, block_threads)
    total_expert_slots = block_threads * bpt
    sentinel_bin = num_experts
    tile_items = block_threads * items_per_thread
    grid_stride = num_ctas * tile_items
    rld_ipt = _RLD_DECODED_ITEMS_PER_THREAD

    @cute.struct
    class CountShared:
        expert_map_smem: cute.struct.Align[
            cute.struct.MemRange[cutlass.Int32, total_expert_slots], 16
        ]

    @cute.struct
    class ScatterShared:
        cursor: cute.struct.Align[
            cute.struct.MemRange[cutlass.Int32, total_expert_slots], 16
        ]
        expert_map_smem: cute.struct.Align[
            cute.struct.MemRange[cutlass.Int32, total_expert_slots], 16
        ]

    @cute.kernel
    def _stage1_count(
        topk_ids: cute.Tensor,
        expert_map: cute.Tensor,
        cta_counts_scratch: cute.Tensor,
        live_numel: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = _SmemAllocator()
        s = smem.allocate(CountShared)
        s_emap = s.expert_map_smem.get_tensor(cute.make_layout(total_expert_slots))

        if cutlass.const_expr(has_expert_map):
            for e_idx in range(tidx, num_experts, block_threads):
                em_raw = expert_map[e_idx]
                s_emap[e_idx] = (
                    cutlass.Int32(em_raw)
                    if (em_raw >= 0 and em_raw < num_experts)
                    else cutlass.Int32(-1)
                )
            cute.arch.sync_threads()

        scratch = coop.TempStorage()
        block = coop.this_block()
        use_composite = _HAS_HISTOGRAM_COMPOSITE
        if cutlass.const_expr(use_composite):
            s_counts = coop.histogram_init(block, bins=bins)
        else:
            acc_counts = coop.ThreadData(bpt, cutlass.Int32)
            for b in cutlass.range_constexpr(bpt):
                acc_counts[b] = cutlass.Int32(0)

        for tile_base in range(bidx * tile_items, live_numel, grid_stride):
            keys = coop.ThreadData(items_per_thread, cutlass.Uint32)
            for i in cutlass.range_constexpr(items_per_thread):
                r = tile_base + tidx + i * block_threads
                key = cutlass.Uint32(sentinel_bin)
                if r < live_numel:
                    raw_v = topk_ids[r]
                    if raw_v >= 0 and raw_v < num_experts:
                        raw_i32 = cutlass.Int32(raw_v)
                        if cutlass.const_expr(has_expert_map):
                            mv = s_emap[raw_i32]
                            if mv >= 0:
                                key = cutlass.Uint32(mv)
                        else:
                            key = cutlass.Uint32(raw_i32)
                keys[i] = key
            if cutlass.const_expr(use_composite):
                coop.histogram_composite(
                    block,
                    keys,
                    s_counts,
                    algorithm="atomic",
                )
            else:
                tile_c = coop.histogram(
                    block,
                    keys,
                    bins=bins,
                    bins_per_thread=bpt,
                    algorithm="atomic",
                    temp_storage=scratch,
                )
                for b in cutlass.range_constexpr(bpt):
                    acc_counts[b] = acc_counts[b] + tile_c[b]
                cute.arch.sync_threads()

        row_base = bidx * num_experts
        for b in cutlass.range_constexpr(bpt):
            e = tidx + b * block_threads
            if e < num_experts:
                if cutlass.const_expr(use_composite):
                    cta_counts_scratch[row_base + e] = s_counts[e]
                else:
                    cta_counts_scratch[row_base + e] = acc_counts[b]

    @cute.kernel
    def _stage2_prefix_and_schedule(
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        expert_offsets: cute.Tensor,
        live_numel: cutlass.Int32,
        max_route_blocks: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        scratch = coop.TempStorage()
        block = coop.this_block()

        raw_cnt = coop.ThreadData(bpt, cutlass.Int32)
        blks_td = coop.ThreadData(bpt, cutlass.Int32)
        pad_td = coop.ThreadData(bpt, cutlass.Int32)
        active_td = coop.ThreadData(bpt, cutlass.Int32)
        expert_id_td = coop.ThreadData(bpt, cutlass.Int32)

        for b in cutlass.range_constexpr(bpt):
            e = tidx * bpt + b
            expert_id_td[b] = e
            acc = cutlass.Int32(0)
            if e < num_experts:
                for c in cutlass.range_constexpr(num_ctas):
                    acc = acc + packed_route_indices[c * num_experts + e]
            raw_cnt[b] = acc
            blks = (acc + (block_size - 1)) // block_size
            blks_td[b] = blks
            pad_td[b] = blks * block_size
            active_td[b] = cutlass.Int32(1) if blks > 0 else cutlass.Int32(0)

        # Complete all reads of packed_route_indices[:num_ctas * num_experts]
        # before writing per-expert padding gap sentinels below.
        cute.arch.sync_threads()

        total_padded_td = coop.ThreadData(1, cutlass.Int32)
        offset_td = coop.exclusive_sum(
            block, pad_td, temp_storage=scratch, aggregate_output=total_padded_td
        )
        total_padded = total_padded_td[0]

        for b in cutlass.range_constexpr(bpt):
            e = tidx * bpt + b
            if e < num_experts:
                expert_offsets[e] = offset_td[b]
        if tidx == 0:
            expert_offsets[num_experts] = total_padded
            packed_route_count[0] = total_padded

        num_active_td = coop.ThreadData(1, cutlass.Int32)
        act_rank_td = coop.exclusive_sum(
            block, active_td, temp_storage=scratch, aggregate_output=num_active_td
        )
        num_active = num_active_td[0]
        dest_rank = coop.ThreadData(bpt, cutlass.Int32)
        for b in cutlass.range_constexpr(bpt):
            k = tidx * bpt + b
            ar = act_rank_td[b]
            dest_rank[b] = ar if active_td[b] > 0 else (num_active + (k - ar))

        compact_experts = coop.exchange(
            block, expert_id_td, mode="scatter_to_blocked", ranks=dest_rank
        )
        compact_blks = coop.exchange(
            block, blks_td, mode="scatter_to_blocked", ranks=dest_rank
        )
        decoded_blocks = cutlass.Int32(
            coop.run_length_decode_into(
                block,
                compact_experts,
                compact_blks,
                block_expert_ids,
                decoded_items_per_thread=rld_ipt,
                temp_storage=scratch,
            )
        )

        for b_idx in range(decoded_blocks + tidx, max_route_blocks, block_threads):
            block_expert_ids[b_idx] = cutlass.Int32(-1)

        for b in cutlass.range_constexpr(bpt):
            e = tidx * bpt + b
            if e < num_experts:
                for g in range(offset_td[b] + raw_cnt[b], offset_td[b] + pad_td[b]):
                    packed_route_indices[g] = live_numel

    @cute.kernel
    def _stage3_scatter(
        topk_ids: cute.Tensor,
        expert_map: cute.Tensor,
        packed_route_indices: cute.Tensor,
        packed_route_count: cute.Tensor,
        expert_offsets: cute.Tensor,
        live_numel: cutlass.Int32,
        max_packed_routes: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = _SmemAllocator()
        s = smem.allocate(ScatterShared)
        s_cursor = s.cursor.get_tensor(cute.make_layout(total_expert_slots))
        s_emap = s.expert_map_smem.get_tensor(cute.make_layout(total_expert_slots))

        if cutlass.const_expr(has_expert_map):
            for e_idx in range(tidx, num_experts, block_threads):
                em_raw = expert_map[e_idx]
                s_emap[e_idx] = (
                    cutlass.Int32(em_raw)
                    if (em_raw >= 0 and em_raw < num_experts)
                    else cutlass.Int32(-1)
                )
            cute.arch.sync_threads()

        scratch = coop.TempStorage()
        block = coop.this_block()

        for tile_base in range(bidx * tile_items, live_numel, grid_stride):
            keys = coop.ThreadData(items_per_thread, cutlass.Uint32)
            routes = coop.ThreadData(items_per_thread, cutlass.Int32)
            for i in cutlass.range_constexpr(items_per_thread):
                r = tile_base + tidx + i * block_threads
                routes[i] = r
                key = cutlass.Uint32(sentinel_bin)
                if r < live_numel:
                    raw_v = topk_ids[r]
                    if raw_v >= 0 and raw_v < num_experts:
                        raw_i32 = cutlass.Int32(raw_v)
                        if cutlass.const_expr(has_expert_map):
                            mv = s_emap[raw_i32]
                            if mv >= 0:
                                key = cutlass.Uint32(mv)
                        else:
                            key = cutlass.Uint32(raw_i32)
                keys[i] = key

            tile_counts = coop.histogram(
                block,
                keys,
                bins=bins,
                bins_per_thread=bpt,
                algorithm="atomic",
                temp_storage=scratch,
            )
            # Reserve a contiguous slice per active expert with 1 global atomic per CTA tile.
            for b in cutlass.range_constexpr(bpt):
                e = tidx + b * block_threads
                if e < num_experts:
                    c = tile_counts[b]
                    if c > 0:
                        base_off = cutlass.Int32(
                            cute.arch.atomic_add(
                                expert_offsets.iterator + e,
                                c,
                                sem="relaxed",
                                scope="gpu",
                            )
                        )
                        s_cursor[e] = base_off
            cute.arch.sync_threads()

            for i in cutlass.range_constexpr(items_per_thread):
                ku = keys[i]
                if ku < cutlass.Uint32(num_experts):
                    ei = cutlass.Int32(ku)
                    dst = cutlass.Int32(
                        cute.arch.atomic_add(
                            s_cursor.iterator + ei,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                    )
                    packed_route_indices[dst] = routes[i]
            cute.arch.sync_threads()

        total_padded = packed_route_count[0]
        for t_idx in range(
            total_padded + bidx * block_threads + tidx,
            max_packed_routes,
            num_ctas * block_threads,
        ):
            packed_route_indices[t_idx] = live_numel

    @cute.jit
    def _launch_multi_cta(
        topk_ids: cute.Tensor,
        expert_map: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        expert_offsets: cute.Tensor,
        live_numel: cutlass.Int32,
        max_packed_routes: cutlass.Int32,
        max_route_blocks: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        _stage1_count(topk_ids, expert_map, packed_route_indices, live_numel).launch(
            grid=(num_ctas, 1, 1), block=(block_threads, 1, 1), stream=stream
        )
        _stage2_prefix_and_schedule(
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            expert_offsets,
            live_numel,
            max_route_blocks,
        ).launch(grid=(1, 1, 1), block=(block_threads, 1, 1), stream=stream)
        _stage3_scatter(
            topk_ids,
            expert_map,
            packed_route_indices,
            packed_route_count,
            expert_offsets,
            live_numel,
            max_packed_routes,
        ).launch(grid=(num_ctas, 1, 1), block=(block_threads, 1, 1), stream=stream)

    return _launch_multi_cta


def _get_compiled_coop_route_pack(
    *,
    device: torch.device,
    tier_kind: str,
    block_threads: int,
    items_per_thread: int,
    block_size: int,
    num_experts: int,
    ids_dtype: torch.dtype,
    emap_dtype: torch.dtype,
    has_expert_map: bool,
) -> Callable[..., Any]:
    major, minor = get_compute_capability(device)
    arch_override = _resolve_coop_gpu_arch_override(major, minor)
    cache_key = (
        major,
        minor,
        arch_override,
        bool(_HAS_HISTOGRAM_COMPOSITE),
        tier_kind,
        block_threads,
        items_per_thread,
        block_size,
        num_experts,
        ids_dtype,
        emap_dtype,
        has_expert_map,
    )
    cached = _KERNEL_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if cache_key in _FAILED_COMPILE_KEYS:
        raise CoopRoutePackCompileError(
            f"Cached cuda.coop.cutlass compile failure for {cache_key}"
        )

    if tier_kind == "multi":
        launcher = _build_multi_cta_coop_launcher(
            num_ctas=_MULTI_CTA_COUNT,
            block_threads=block_threads,
            items_per_thread=items_per_thread,
            block_size=block_size,
            num_experts=num_experts,
            has_expert_map=has_expert_map,
        )
    else:
        launcher = _build_single_cta_coop_launcher(
            block_threads=block_threads,
            items_per_thread=items_per_thread,
            block_size=block_size,
            num_experts=num_experts,
            has_expert_map=has_expert_map,
            streaming=(tier_kind == "stream"),
        )

    ids_tag = "i64" if ids_dtype == torch.int64 else "i32"
    emap_tag = "i64" if emap_dtype == torch.int64 else "i32"
    map_tag = f"map_{emap_tag}" if has_expert_map else "nomap"
    arch_tag = f"_{arch_override}" if arch_override else ""
    hc_tag = f"_hc{int(bool(_HAS_HISTOGRAM_COMPOSITE))}"
    kernel_name = (
        f"{tier_kind}_t{block_threads}_ipt{items_per_thread}"
        f"_bs{block_size}_e{num_experts}_{ids_tag}_{map_tag}{hc_tag}{arch_tag}"
    )
    compile_options = (
        f"--enable-tvm-ffi --gpu-arch {arch_override}"
        if arch_override
        else "--enable-tvm-ffi"
    )

    def _compile_specialization(no_jit_engine: bool) -> Any:
        ids_cutlass_dtype = cutlass.Int64 if ids_dtype == torch.int64 else cutlass.Int32
        emap_cutlass_dtype = (
            cutlass.Int64 if emap_dtype == torch.int64 else cutlass.Int32
        )
        ids_align = 8 if ids_dtype == torch.int64 else 4
        emap_align = 8 if emap_dtype == torch.int64 else 4
        t_ids = make_fake_compact_tensor(
            ids_cutlass_dtype,
            (cute.sym_int(),),
            stride_order=(0,),
            assumed_align=ids_align,
        )
        t_emap = make_fake_compact_tensor(
            emap_cutlass_dtype,
            (cute.sym_int(),),
            stride_order=(0,),
            assumed_align=emap_align,
        )
        t_routes = make_fake_compact_tensor(
            cutlass.Int32,
            (cute.sym_int(),),
            stride_order=(0,),
            assumed_align=4,
        )
        t_blks = make_fake_compact_tensor(
            cutlass.Int32,
            (cute.sym_int(),),
            stride_order=(0,),
            assumed_align=4,
        )
        t_cnt = make_fake_compact_tensor(
            cutlass.Int32,
            (1,),
            stride_order=(0,),
            assumed_align=4,
        )
        t_off = make_fake_compact_tensor(
            cutlass.Int32,
            (cute.sym_int(),),
            stride_order=(0,),
            assumed_align=4,
        )
        return cute.compile(
            launcher,
            t_ids,
            t_emap,
            t_routes,
            t_blks,
            t_cnt,
            t_off,
            cutlass.Int32(8),
            cutlass.Int32(16),
            cutlass.Int32(16),
            cuda.CUstream(0),
            options=compile_options,
            no_jit_engine=no_jit_engine,
        )

    try:
        compiled = build_and_load_cute_dsl_kernel(
            _MODULE_NAME,
            kernel_name,
            lambda: _compile_specialization(False),
            extra_key_files=(__file__,),
            export_compile_fn=lambda: _compile_specialization(True),
            source_sha256=_get_source_sha256(),
        )
    except Exception as exc:
        _FAILED_COMPILE_KEYS.add(cache_key)
        raise CoopRoutePackCompileError(str(exc)) from exc
    _KERNEL_CACHE[cache_key] = compiled
    return compiled


def pack_topk_routes_by_expert_coop(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    *,
    expert_map: torch.Tensor | None,
    packed_route_indices: torch.Tensor,
    block_expert_ids: torch.Tensor,
    packed_route_count: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute W4A16 MoE route packing with the fused ``cuda.coop.cutlass`` kernel."""
    numel = int(topk_ids.numel())
    max_packed_routes = int(packed_route_indices.numel())
    max_route_blocks = int(block_expert_ids.numel())

    ids_1d = topk_ids.contiguous().view(-1)
    has_expert_map = expert_map is not None
    if has_expert_map:
        assert expert_map is not None
        emap_1d = expert_map.contiguous().view(-1)
    else:
        emap_1d = packed_route_count

    tier_kind, block_threads, items_per_thread = _select_coop_tier(
        numel, max_packed_routes, int(num_experts)
    )
    compiled = _get_compiled_coop_route_pack(
        device=ids_1d.device,
        tier_kind=tier_kind,
        block_threads=block_threads,
        items_per_thread=items_per_thread,
        block_size=int(block_size),
        num_experts=int(num_experts),
        ids_dtype=ids_1d.dtype,
        emap_dtype=emap_1d.dtype,
        has_expert_map=has_expert_map,
    )
    compiled(
        ids_1d,
        emap_1d,
        packed_route_indices,
        block_expert_ids,
        packed_route_count,
        expert_offsets,
        numel,
        max_packed_routes,
        max_route_blocks,
        torch.cuda.current_stream(ids_1d.device).cuda_stream,
    )
    return packed_route_indices, block_expert_ids, packed_route_count


__all__ = [
    "CoopRoutePackCompileError",
    "MAX_COOP_ROUTE_PACK_EXPERTS",
    "_select_coop_tier",
    "pack_topk_routes_by_expert_coop",
]
