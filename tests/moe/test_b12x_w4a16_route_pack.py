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

Route-packing tests for the SM12x W4A16 fused MoE path.
"""

from __future__ import annotations

import math

import pytest
import torch

from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_kernel import (
    pack_topk_routes_by_expert,
)


def _expected_route_pack(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raw_ids = topk_ids.detach().cpu().reshape(-1).to(torch.int64)
    valid = (raw_ids >= 0) & (raw_ids < num_experts)
    block_expert_ids = raw_ids.clone()
    if expert_map is not None:
        host_map = expert_map.detach().cpu().to(torch.int64)
        safe_raw = raw_ids.clamp(0, num_experts - 1)
        block_expert_ids = host_map[safe_raw]
        valid &= (block_expert_ids >= 0) & (block_expert_ids < num_experts)

    counts = torch.bincount(block_expert_ids[valid], minlength=num_experts)
    padded_counts = torch.tensor(
        [math.ceil(int(count.item()) / block_size) * block_size for count in counts],
        dtype=torch.int64,
    )
    expected_packed_route_count = padded_counts.sum().to(torch.int32).reshape(1)
    block_experts = [
        expert
        for expert, count in enumerate(counts.tolist())
        for _ in range(math.ceil(count / block_size))
    ]
    expected_block_experts = torch.tensor(block_experts, dtype=torch.int32)
    return block_expert_ids, valid, expected_packed_route_count, expected_block_experts


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("shape", [(1, 6), (23, 3), (128, 6), (160, 6), (512, 6)])
@pytest.mark.parametrize("block_size", [8, 16, 32, 48, 64])
def test_pack_topk_routes_by_expert_groups_and_pads_routes(
    dtype: torch.dtype,
    shape: tuple[int, int],
    block_size: int,
) -> None:
    torch.manual_seed(20260514 + shape[0] + shape[1] + block_size)
    num_experts = 16 if shape[1] == 3 else 128
    topk_ids = torch.randint(
        0,
        num_experts,
        shape,
        dtype=dtype,
        device="cuda",
    )

    local_packed_routes, local_block_experts, local_packed_route_count = (
        pack_topk_routes_by_expert(
            topk_ids,
            block_size,
            num_experts,
        )
    )
    (
        expected_ids,
        expected_valid,
        expected_packed_route_count,
        expected_block_experts,
    ) = _expected_route_pack(topk_ids, block_size, num_experts)

    sentinel = int(topk_ids.numel())
    valid = int(expected_packed_route_count.item())
    valid_blocks = valid // block_size
    assert torch.equal(local_packed_route_count.cpu(), expected_packed_route_count)
    assert torch.equal(local_block_experts[:valid_blocks].cpu(), expected_block_experts)
    assert bool(torch.all(local_packed_routes[valid:] == sentinel).item())

    host_packed_routes = local_packed_routes[:valid].detach().cpu().to(torch.int64)
    host_route_payload = host_packed_routes[host_packed_routes < sentinel]
    assert host_route_payload.numel() == int(expected_valid.sum().item())
    for expert in range(num_experts):
        actual = (
            host_route_payload[expected_ids[host_route_payload] == expert].sort().values
        )
        expected = torch.nonzero(
            expected_valid & (expected_ids == expert), as_tuple=False
        )
        expected = expected.flatten().sort().values
        assert torch.equal(actual, expected), expert

    host_block_experts = (
        local_block_experts[:valid_blocks].detach().cpu().to(torch.int64)
    )
    for block, expert in enumerate(host_block_experts.tolist()):
        block_routes = host_packed_routes[block * block_size : (block + 1) * block_size]
        payload = block_routes[block_routes < sentinel]
        if payload.numel() > 0:
            assert bool(torch.all(expected_ids[payload] == expert).item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pack_topk_routes_by_expert_handles_large_prefill_plan_shape() -> None:
    tokens = 8192
    topk = 6
    num_experts = 256
    block_size = 64
    topk_ids = (
        torch.arange(tokens * topk, dtype=torch.int32, device="cuda")
        .reshape(tokens, topk)
        .remainder_(num_experts)
    )

    local_packed_routes, local_block_experts, local_packed_route_count = (
        pack_topk_routes_by_expert(
            topk_ids,
            block_size,
            num_experts,
        )
    )
    (
        expected_ids,
        expected_valid,
        expected_packed_route_count,
        expected_block_experts,
    ) = _expected_route_pack(topk_ids, block_size, num_experts)

    sentinel = int(topk_ids.numel())
    valid = int(expected_packed_route_count.item())
    valid_blocks = valid // block_size
    assert torch.equal(local_packed_route_count.cpu(), expected_packed_route_count)
    assert torch.equal(local_block_experts[:valid_blocks].cpu(), expected_block_experts)
    assert bool(torch.all(local_packed_routes[valid:] == sentinel).item())

    host_packed_routes = local_packed_routes[:valid].detach().cpu().to(torch.int64)
    host_route_payload = host_packed_routes[host_packed_routes < sentinel]
    assert host_route_payload.numel() == int(expected_valid.sum().item())
    for expert in range(num_experts):
        actual = (
            host_route_payload[expected_ids[host_route_payload] == expert].sort().values
        )
        expected = torch.nonzero(
            expected_valid & (expected_ids == expert), as_tuple=False
        )
        expected = expected.flatten().sort().values
        assert torch.equal(actual, expected), expert


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("block_size", [8, 16, 32, 48, 64])
def test_pack_topk_routes_by_expert_applies_expert_map(
    dtype: torch.dtype,
    block_size: int,
) -> None:
    torch.manual_seed(20260516 + block_size)
    global_experts = 16
    local_experts = 8
    shape = (65, 4)
    topk_ids = torch.randint(
        0,
        global_experts,
        shape,
        dtype=dtype,
        device="cuda",
    )
    expert_map = torch.full((global_experts,), -1, dtype=torch.int32, device="cuda")
    expert_map[::2] = torch.arange(local_experts, dtype=torch.int32, device="cuda")

    local_packed_routes, local_block_experts, local_packed_route_count = (
        pack_topk_routes_by_expert(
            topk_ids,
            block_size,
            global_experts,
            expert_map=expert_map,
        )
    )
    (
        expected_ids,
        expected_valid,
        expected_packed_route_count,
        expected_block_experts,
    ) = _expected_route_pack(topk_ids, block_size, global_experts, expert_map)

    sentinel = int(topk_ids.numel())
    valid = int(expected_packed_route_count.item())
    valid_blocks = valid // block_size
    assert torch.equal(local_packed_route_count.cpu(), expected_packed_route_count)
    assert torch.equal(local_block_experts[:valid_blocks].cpu(), expected_block_experts)
    assert bool(torch.all(local_packed_routes[valid:] == sentinel).item())

    host_packed_routes = local_packed_routes[:valid].detach().cpu().to(torch.int64)
    host_route_payload = host_packed_routes[host_packed_routes < sentinel]
    assert host_route_payload.numel() == int(expected_valid.sum().item())
    for local_expert in range(local_experts):
        actual = (
            host_route_payload[expected_ids[host_route_payload] == local_expert]
            .sort()
            .values
        )
        expected = torch.nonzero(
            expected_valid & (expected_ids == local_expert),
            as_tuple=False,
        )
        expected = expected.flatten().sort().values
        assert torch.equal(actual, expected), local_expert


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pack_topk_routes_by_expert_ignores_invalid_ids() -> None:
    topk_ids = torch.tensor(
        [[0, -1, 4], [7, 99, 4], [3, 3, -5]],
        dtype=torch.int32,
        device="cuda",
    )
    block_size = 4
    num_experts = 8

    local_packed_routes, local_block_experts, local_packed_route_count = (
        pack_topk_routes_by_expert(
            topk_ids,
            block_size,
            num_experts,
        )
    )
    (
        expected_ids,
        expected_valid,
        expected_packed_route_count,
        expected_block_experts,
    ) = _expected_route_pack(topk_ids, block_size, num_experts)

    sentinel = int(topk_ids.numel())
    valid = int(expected_packed_route_count.item())
    valid_blocks = valid // block_size
    assert torch.equal(local_packed_route_count.cpu(), expected_packed_route_count)
    assert torch.equal(local_block_experts[:valid_blocks].cpu(), expected_block_experts)
    payload = local_packed_routes[:valid].detach().cpu().to(torch.int64)
    payload = payload[payload < sentinel]
    assert payload.numel() == int(expected_valid.sum().item())
    assert torch.equal(
        payload[expected_ids[payload] == 4].sort().values, torch.tensor([2, 5])
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pack_topk_routes_single_exact_capacity_buffer_degrades() -> None:
    """A preallocated buffer sized for the exact-numel capacity degrades the
    packing capacity instead of raising, even when it is the only buffer
    provided."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_host import (
        max_packed_route_slots,
    )

    tokens, topk, num_experts, block_size = 48, 8, 32, 8
    topk_ids = torch.randint(
        0, num_experts, (tokens, topk), dtype=torch.int32, device="cuda"
    )
    exact_slots = max_packed_route_slots(tokens * topk, block_size, num_experts)
    preallocated = torch.empty((exact_slots,), dtype=torch.int32, device="cuda")

    packed, _, count = pack_topk_routes_by_expert(
        topk_ids,
        block_size,
        num_experts,
        packed_route_indices=preallocated,
    )
    reference, _, reference_count = pack_topk_routes_by_expert(
        topk_ids, block_size, num_experts
    )
    valid = int(reference_count.item())
    assert int(count.item()) == valid
    # Route order within an expert's blocks depends on the capacity
    # specialization, so compare the payload as a set.
    sentinel = tokens * topk
    payload = packed[:valid][packed[:valid] < sentinel]
    reference_payload = reference[:valid][reference[:valid] < sentinel]
    assert torch.equal(payload.sort().values, reference_payload.sort().values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_w4a16_workspace_route_buffers_cover_route_pack_capacity(monkeypatch):
    """The dispatch workspace must size route buffers for the power-of-2
    capacity route packing specializes on, so packing never degrades to
    per-token-count capacities."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_host import (
        _W4A16_ALLOWED_ROUTED_SIZES,
        max_packed_route_slots,
        route_pack_numel_capacity,
    )

    tokens, topk, num_experts = 48, 8, 32  # 48 tokens round up to 64
    routed_rows = tokens * topk
    monkeypatch.setattr(moe_dispatch, "get_num_sm", lambda device: 120)
    slots, blocks, _, _, _ = moe_dispatch._w4a16_workspace_geometry(
        routed_rows=routed_rows,
        route_num_experts=num_experts,
        num_topk=topk,
        k=4096,
        n=4096,
        is_gated=True,
        device=torch.device("cuda"),
    )
    numel_capacity = route_pack_numel_capacity(routed_rows, topk=topk)
    assert numel_capacity > routed_rows
    for block_size in _W4A16_ALLOWED_ROUTED_SIZES:
        required = max_packed_route_slots(numel_capacity, block_size, num_experts)
        assert slots >= required
        assert blocks >= (required + block_size - 1) // block_size


def _assert_valid_route_pack(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    expert_map: torch.Tensor | None = None,
) -> None:
    local_packed_routes, local_block_experts, local_packed_route_count = outputs
    (
        expected_ids,
        expected_valid,
        expected_packed_route_count,
        expected_block_experts,
    ) = _expected_route_pack(topk_ids, block_size, num_experts, expert_map)

    sentinel = int(topk_ids.numel())
    valid = int(expected_packed_route_count.item())
    valid_blocks = valid // block_size
    assert torch.equal(local_packed_route_count.cpu(), expected_packed_route_count)
    assert torch.equal(local_block_experts[:valid_blocks].cpu(), expected_block_experts)
    assert bool(torch.all(local_block_experts[valid_blocks:] == -1).item())
    assert bool(torch.all(local_packed_routes[valid:] == sentinel).item())

    host_packed_routes = local_packed_routes[:valid].detach().cpu().to(torch.int64)
    host_route_payload = host_packed_routes[host_packed_routes < sentinel]
    assert host_route_payload.numel() == int(expected_valid.sum().item())
    assert torch.equal(
        host_route_payload.sort().values,
        torch.nonzero(expected_valid, as_tuple=False).flatten(),
    )
    for block, expert in enumerate(expected_block_experts.tolist()):
        block_routes = host_packed_routes[block * block_size : (block + 1) * block_size]
        payload = block_routes[block_routes < sentinel]
        padding = block_routes[block_routes >= sentinel]
        assert bool(torch.all(padding == sentinel).item())
        if payload.numel() > 0:
            assert bool(torch.all(expected_ids[payload] == expert).item())


def test_cuda_coop_cutlass_availability_gating(monkeypatch) -> None:
    """Verify toolchain gating respects env override and version/toolkit checks."""
    import importlib.metadata
    from types import SimpleNamespace

    from flashinfer.cute_dsl import availability

    availability.is_cuda_coop_cutlass_available.cache_clear()
    try:
        if availability.is_cuda_coop_cutlass_available():
            monkeypatch.setenv("FLASHINFER_DISABLE_CUDA_COOP_CUTLASS", "1")
            assert not availability.is_cuda_coop_cutlass_available()
            monkeypatch.delenv("FLASHINFER_DISABLE_CUDA_COOP_CUTLASS", raising=False)
            assert availability.is_cuda_coop_cutlass_available()

        # Older nvidia-cutlass-dsl (< 4.9.0.dev1) must cleanly return False.
        availability.is_cuda_coop_cutlass_available.cache_clear()
        monkeypatch.setattr(
            importlib.metadata,
            "version",
            lambda name: "4.8.0" if name == "nvidia-cutlass-dsl" else "0.1.0",
        )
        assert not availability.is_cuda_coop_cutlass_available()

        # CUDA 12-only libs distribution must cleanly return False.
        availability.is_cuda_coop_cutlass_available.cache_clear()
        monkeypatch.setattr(
            importlib.metadata,
            "version",
            lambda name: "4.9.0" if name == "nvidia-cutlass-dsl" else "0.1.0",
        )
        monkeypatch.setattr(
            importlib.metadata,
            "distributions",
            lambda: [
                SimpleNamespace(metadata={"Name": "nvidia-cutlass-dsl-libs-cu12"})
            ],
        )
        assert not availability.is_cuda_coop_cutlass_available()
    finally:
        monkeypatch.undo()
        availability.is_cuda_coop_cutlass_available.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("backend", ["coop", "triton"])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_pack_topk_routes_coop_and_triton_fallback_parity(
    backend: str,
    ids_dtype: torch.dtype,
    monkeypatch,
) -> None:
    """Verify both the cuda.coop.cutlass path and the gated Triton fallback."""
    from flashinfer.cute_dsl.availability import is_cuda_coop_cutlass_available
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import (
        moe_w4a16_route_pack as rp_mod,
    )

    if backend == "coop":
        if not is_cuda_coop_cutlass_available():
            pytest.skip("cuda.coop.cutlass toolchain unavailable")

        def _forbid_triton(*_args, **_kwargs):
            raise AssertionError("Triton fallback should not run when coop is active")

        monkeypatch.setattr(rp_mod, "_pack_topk_routes_sort_kernel", _forbid_triton)
    else:
        monkeypatch.setenv("FLASHINFER_DISABLE_CUDA_COOP_CUTLASS", "1")
        assert not is_cuda_coop_cutlass_available()

    # Include negative IDs and >2^32 int64 IDs that would wrap to valid experts if narrowed early.
    beyond = [(1 << 32) + 4, 1 << 32] if ids_dtype == torch.int64 else [99, 8]
    topk_ids = torch.tensor(
        [[0, -1, 4], [7, beyond[0], 4], [3, 3, -5], [beyond[1], 8, 1]],
        dtype=ids_dtype,
        device="cuda",
    )
    outputs = pack_topk_routes_by_expert(topk_ids, 4, 8)
    _assert_valid_route_pack(topk_ids, 4, 8, outputs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pack_topk_routes_coop_edge_cases_and_cudagraph() -> None:
    """Exercise all coop tiers: empty active stream, 100% skew, large E, streaming, and CUDA graphs."""
    from flashinfer.cute_dsl.availability import is_cuda_coop_cutlass_available
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_host import (
        max_packed_route_slots,
        route_pack_numel_capacity,
    )

    if not is_cuda_coop_cutlass_available():
        pytest.skip("cuda.coop.cutlass toolchain unavailable")

    # 1. Zero active experts (all routes masked/invalid -> empty run_length_decode_into stream).
    all_invalid = torch.full((19, 8), -1, dtype=torch.int32, device="cuda")
    _assert_valid_route_pack(
        all_invalid, 8, 256, pack_topk_routes_by_expert(all_invalid, 8, 256)
    )

    # 2. 100% single-expert collision and large expert counts (E=896, E=1024).
    skewed = torch.zeros((257, 8), dtype=torch.int32, device="cuda")
    _assert_valid_route_pack(
        skewed, 32, 256, pack_topk_routes_by_expert(skewed, 32, 256)
    )
    large_e = (
        torch.arange(64 * 16, dtype=torch.int32, device="cuda")
        .reshape(64, 16)
        .remainder_(1024)
    )
    _assert_valid_route_pack(
        large_e, 8, 1024, pack_topk_routes_by_expert(large_e, 8, 1024)
    )

    # 3. Single-CTA streaming tier (numel > 8192 with exact workspace < 16 * num_experts).
    stream_ids = (
        torch.arange(1250 * 8, dtype=torch.int32, device="cuda")
        .reshape(1250, 8)
        .remainder_(1024)
    )
    exact_slots = max_packed_route_slots(stream_ids.numel(), 4, 1024)
    assert exact_slots < 16 * 1024
    exact_buf = torch.empty((exact_slots,), dtype=torch.int32, device="cuda")
    _assert_valid_route_pack(
        stream_ids,
        4,
        1024,
        pack_topk_routes_by_expert(stream_ids, 4, 1024, packed_route_indices=exact_buf),
    )

    # 4. Multi-CTA large prefill CUDA Graph capture + input mutation + replay (M=4096, E=256, K=8).
    m, topk, num_experts, block_size = 4096, 8, 256, 64
    graph_ids = (
        torch.arange(m * topk, dtype=torch.int32, device="cuda")
        .reshape(m, topk)
        .remainder_(num_experts)
    )
    expert_map = torch.full((num_experts,), -1, dtype=torch.int32, device="cuda")
    expert_map[::2] = torch.arange(num_experts // 2, dtype=torch.int32, device="cuda")

    cap = route_pack_numel_capacity(m * topk, topk=topk)
    max_routes = max_packed_route_slots(cap, block_size, num_experts)
    max_blocks = (max_routes + block_size - 1) // block_size
    workspaces = {
        "packed_route_indices": torch.empty(
            max_routes, dtype=torch.int32, device="cuda"
        ),
        "block_expert_ids": torch.empty(max_blocks, dtype=torch.int32, device="cuda"),
        "packed_route_count": torch.empty(1, dtype=torch.int32, device="cuda"),
        "expert_offsets": torch.empty(
            num_experts + 1, dtype=torch.int32, device="cuda"
        ),
    }

    # Warmup compile outside graph capture, then capture and replay with mutated inputs.
    pack_topk_routes_by_expert(
        graph_ids, block_size, num_experts, expert_map=expert_map, **workspaces
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_out = pack_topk_routes_by_expert(
            graph_ids, block_size, num_experts, expert_map=expert_map, **workspaces
        )
    for buf in workspaces.values():
        buf.fill_(-777)
    graph_ids.add_(13).remainder_(num_experts)
    graph.replay()
    torch.cuda.synchronize()
    _assert_valid_route_pack(
        graph_ids, block_size, num_experts, captured_out, expert_map=expert_map
    )


def test_coop_nvrtc_family_arch_fallback(monkeypatch) -> None:
    """Verify automatic family-conditional NVRTC target selection (e.g. Vera Rubin SM107 -> sm_100f)."""
    from flashinfer.cute_dsl.availability import is_cuda_coop_cutlass_available

    if not is_cuda_coop_cutlass_available():
        pytest.skip("cuda.coop.cutlass toolchain unavailable")

    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_fake_compact_tensor
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import (
        moe_w4a16_route_pack_cute as coop_rp,
    )

    monkeypatch.setattr(
        coop_rp,
        "_nvrtc_supported_archs",
        lambda: frozenset({80, 90, 100, 103, 120, 121}),
    )
    assert coop_rp._resolve_coop_gpu_arch_override(10, 7) == "sm_100f"
    assert coop_rp._resolve_coop_gpu_arch_override(10, 0) is None
    assert coop_rp._resolve_coop_gpu_arch_override(10, 3) is None
    assert coop_rp._resolve_coop_gpu_arch_override(12, 0) is None
    assert coop_rp._resolve_coop_gpu_arch_override(12, 1) is None

    # Once NVRTC natively lists 107, no family override is needed.
    monkeypatch.setattr(
        coop_rp,
        "_nvrtc_supported_archs",
        lambda: frozenset({80, 90, 100, 103, 107, 120, 121}),
    )
    assert coop_rp._resolve_coop_gpu_arch_override(10, 7) is None

    # Cross-compile the actual single-CTA coop kernel for sm_100f to verify LTO-IR link succeeds.
    launcher = coop_rp._build_single_cta_coop_launcher(
        block_threads=256,
        items_per_thread=1,
        block_size=8,
        num_experts=32,
        has_expert_map=False,
        streaming=False,
    )
    t_1d = make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=4
    )
    t_cnt = make_fake_compact_tensor(
        cutlass.Int32, (1,), stride_order=(0,), assumed_align=4
    )
    compiled = cute.compile(
        launcher,
        t_1d,
        t_1d,
        t_1d,
        t_1d,
        t_cnt,
        t_1d,
        cutlass.Int32(8),
        cutlass.Int32(16),
        cutlass.Int32(16),
        cuda.CUstream(0),
        options="--enable-tvm-ffi --gpu-arch sm_100f",
        no_jit_engine=True,
    )
    assert compiled is not None


def test_safe_find_spec_missing_parent(monkeypatch) -> None:
    """Verify missing-parent `find_spec` returns False rather than raising."""
    import importlib.util
    from flashinfer.cute_dsl import availability as avail_mod

    def _missing_parent(_name: str):
        raise ModuleNotFoundError("No module named 'cuda'")

    orig_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", _missing_parent)
    avail_mod.is_cuda_coop_cutlass_available.cache_clear()
    try:
        assert avail_mod.is_cuda_coop_cutlass_available() is False
    finally:
        monkeypatch.setattr(importlib.util, "find_spec", orig_find)
        avail_mod.is_cuda_coop_cutlass_available.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_coop_010_histogram_fallback_parity(monkeypatch) -> None:
    """Verify PyPI `cuda-coop-cutlass==0.1.0` (`_HAS_HISTOGRAM_COMPOSITE=False`)
    parity across single-CTA, streaming, and multi-iteration multi-CTA (>32768).
    """
    from flashinfer.cute_dsl import availability as avail_mod

    if not avail_mod.is_cuda_coop_cutlass_available():
        pytest.skip("cuda.coop.cutlass toolchain unavailable")

    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import (
        moe_w4a16_route_pack as rp_mod,
        moe_w4a16_route_pack_cute as coop_rp,
    )

    monkeypatch.setattr(rp_mod, "_COOP_DISABLED_KEYS", set())
    monkeypatch.setattr(coop_rp, "_HAS_HISTOGRAM_COMPOSITE", False)
    coop_rp._KERNEL_CACHE.clear()
    for tokens, topk, num_experts, block_size, force_exact in (
        (32, 4, 16, 8, False),
        (2500, 4, 1024, 4, True),
        (5200, 8, 64, 16, False),  # 41,600 routes > 32,768 multi-CTA grid_stride
    ):
        topk_ids = torch.randint(
            -1, num_experts + 1, (tokens, topk), dtype=torch.int32, device="cuda"
        )
        kw = (
            {
                "packed_route_indices": torch.empty(
                    tokens * topk + num_experts * block_size,
                    dtype=torch.int32,
                    device="cuda",
                )
            }
            if force_exact
            else {}
        )
        got = rp_mod.pack_topk_routes_by_expert(topk_ids, block_size, num_experts, **kw)
        _assert_valid_route_pack(topk_ids, block_size, num_experts, got)
    assert not rp_mod._COOP_DISABLED_KEYS
    assert {k[4] for k in coop_rp._KERNEL_CACHE} >= {"single", "stream", "multi"}
    coop_rp._KERNEL_CACHE.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_coop_route_pack_per_config_negative_cache(monkeypatch) -> None:
    """Verify negative compile-failure cache disables only the failing specialization
    while transient runtime errors fall back without poisoning the cache.
    """
    from flashinfer.cute_dsl import availability as avail_mod

    if not avail_mod.is_cuda_coop_cutlass_available():
        pytest.skip("cuda.coop.cutlass toolchain unavailable")

    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import (
        moe_w4a16_route_pack as rp_mod,
        moe_w4a16_route_pack_cute as coop_rp,
    )

    orig_coop = coop_rp.pack_topk_routes_by_expert_coop
    calls = []
    transient_once = {"raise": True}

    def _stub(topk_ids, block_size, num_experts, **kw):
        calls.append((int(topk_ids.numel()), int(block_size), int(num_experts)))
        if int(num_experts) == 8 and int(topk_ids.numel()) > 8192:
            raise coop_rp.CoopRoutePackCompileError(
                "simulated multi-CTA NVRTC failure for num_experts=8"
            )
        if int(num_experts) == 16 and transient_once["raise"]:
            transient_once["raise"] = False
            raise RuntimeError("simulated transient runtime error")
        return orig_coop(topk_ids, block_size, num_experts, **kw)

    monkeypatch.setattr(rp_mod, "_COOP_DISABLED_KEYS", set())
    monkeypatch.setattr(rp_mod, "_COOP_FALLBACK_WARNED", False)
    monkeypatch.setattr(coop_rp, "_FAILED_COMPILE_KEYS", set())
    monkeypatch.setattr(coop_rp, "pack_topk_routes_by_expert_coop", _stub)

    # Multi-CTA failure on (bs=8, E=8) disables multi-CTA retries, but decode single-CTA still works.
    ids_e8_multi = torch.randint(0, 8, (4500, 2), dtype=torch.int32, device="cuda")
    ids_e8_single = torch.randint(0, 8, (16, 2), dtype=torch.int32, device="cuda")
    ids_e16 = torch.randint(0, 16, (16, 2), dtype=torch.int32, device="cuda")

    rp_mod.pack_topk_routes_by_expert(ids_e8_multi, 8, 8)
    rp_mod.pack_topk_routes_by_expert(ids_e8_multi, 8, 8)
    got_single = rp_mod.pack_topk_routes_by_expert(ids_e8_single, 8, 8)
    _assert_valid_route_pack(ids_e8_single, 8, 8, got_single)

    # Transient runtime error falls back once and succeeds on the next call.
    rp_mod.pack_topk_routes_by_expert(ids_e16, 8, 16)
    got_e16 = rp_mod.pack_topk_routes_by_expert(ids_e16, 8, 16)
    _assert_valid_route_pack(ids_e16, 8, 16, got_e16)

    assert calls == [(9000, 8, 8), (32, 8, 8), (32, 8, 16), (32, 8, 16)]
    assert len(rp_mod._COOP_DISABLED_KEYS) == 1
