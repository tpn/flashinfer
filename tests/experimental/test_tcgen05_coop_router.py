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

import warnings

import pytest
import torch

from flashinfer.api_logging import ExperimentalWarning
from flashinfer.cute_dsl.availability import is_cuda_coop_cutlass_available
from flashinfer.fused_moe import (
    is_tcgen05_fused_router_supported,
    tcgen05_fused_router_topk_softmax,
)


def _has_sm10x_tcgen05_device() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 10


@pytest.mark.cpu_only
def test_tcgen05_coop_router_cpu_rejection_and_experimental_tag():
    assert getattr(tcgen05_fused_router_topk_softmax, "is_experimental", False) is True
    x_cpu = torch.zeros((4, 128), dtype=torch.bfloat16)
    w_cpu = torch.zeros((128, 128), dtype=torch.bfloat16)
    assert not is_tcgen05_fused_router_supported(x_cpu, w_cpu, top_k=8)
    if is_cuda_coop_cutlass_available():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ExperimentalWarning)
            with pytest.raises(ValueError, match="CUDA tensors"):
                tcgen05_fused_router_topk_softmax(x_cpu, w_cpu, top_k=8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tcgen05_coop_router_domain_and_capability_guards(monkeypatch):
    from flashinfer.experimental.tcgen05_coop_router import backend as router_backend

    x = torch.randn((8, 256), device="cuda", dtype=torch.bfloat16)
    w_bad_e = torch.randn((64, 256), device="cuda", dtype=torch.bfloat16)
    assert not is_tcgen05_fused_router_supported(x, w_bad_e, top_k=8)

    x_wide_h = torch.randn((8, 7168), device="cuda", dtype=torch.bfloat16)
    w_wide_h = torch.randn((256, 7168), device="cuda", dtype=torch.bfloat16)
    assert not is_tcgen05_fused_router_supported(x_wide_h, w_wide_h, top_k=8)

    w_ok = torch.randn((128, 256), device="cuda", dtype=torch.bfloat16)
    major, _ = torch.cuda.get_device_capability()
    if major != 10:
        assert not is_tcgen05_fused_router_supported(x, w_ok, top_k=8)
        if is_cuda_coop_cutlass_available():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ExperimentalWarning)
                with pytest.raises(RuntimeError, match="SM10x"):
                    tcgen05_fused_router_topk_softmax(x, w_ok, top_k=8)

    # Verify stride(-1) == 1 and 16-byte alignment predicates match _validate_inputs
    # even when the target device capability is SM10x.
    if is_cuda_coop_cutlass_available():
        monkeypatch.setattr(
            router_backend, "get_compute_capability", lambda _d: (10, 0)
        )
        monkeypatch.setattr(
            router_backend, "is_cute_dsl_arch_supported", lambda _maj, _min: True
        )
        assert is_tcgen05_fused_router_supported(x, w_ok, top_k=8)

        x_strided = torch.randn((8, 512), device="cuda", dtype=torch.bfloat16)[:, ::2]
        assert x_strided.shape == (8, 256) and x_strided.stride(-1) == 2
        assert not is_tcgen05_fused_router_supported(x_strided, w_ok, top_k=8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ExperimentalWarning)
            with pytest.raises(ValueError, match="row-major contiguous"):
                tcgen05_fused_router_topk_softmax(x_strided, w_ok, top_k=8)

        # Isolate pointer alignment (16B-aligned row stride 528B, +2B pointer offset).
        x_bad_ptr = torch.randn((8, 264), device="cuda", dtype=torch.bfloat16)[:, 1:257]
        assert x_bad_ptr.shape == (8, 256) and (x_bad_ptr.stride(0) * 2) % 16 == 0
        assert (x_bad_ptr.data_ptr() % 16) != 0
        assert not is_tcgen05_fused_router_supported(x_bad_ptr, w_ok, top_k=8)

        # Isolate row-stride alignment (16B-aligned base pointer, 514B row stride).
        x_bad_stride = torch.randn((8, 257), device="cuda", dtype=torch.bfloat16)[
            :, :256
        ]
        assert x_bad_stride.shape == (8, 256) and (x_bad_stride.data_ptr() % 16) == 0
        assert (x_bad_stride.stride(0) * 2) % 16 != 0
        assert not is_tcgen05_fused_router_supported(x_bad_stride, w_ok, top_k=8)

        # Isolate CuTe DSL arch-probe rejection on an SM10x target.
        monkeypatch.setattr(
            router_backend, "is_cute_dsl_arch_supported", lambda _maj, _min: False
        )
        assert not is_tcgen05_fused_router_supported(x, w_ok, top_k=8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ExperimentalWarning)
            with pytest.raises(RuntimeError, match="CuTe DSL arch support"):
                tcgen05_fused_router_topk_softmax(x, w_ok, top_k=8)


@pytest.mark.skipif(
    not (is_cuda_coop_cutlass_available() and _has_sm10x_tcgen05_device()),
    reason="Requires SM10x GPU with tcgen05/TMEM and cuda.coop.cutlass",
)
@pytest.mark.parametrize("num_tokens", [1, 7, 32, 129])
@pytest.mark.parametrize(
    "num_experts,hidden_size,top_k", [(128, 2048, 8), (256, 4096, 8)]
)
def test_tcgen05_coop_router_numerical_parity_and_cudagraph(
    num_tokens: int,
    num_experts: int,
    hidden_size: int,
    top_k: int,
):
    torch.manual_seed(42 + num_tokens + num_experts)
    x = (
        torch.randn((num_tokens, hidden_size), device="cuda", dtype=torch.bfloat16)
        * 0.2
    )
    w = (
        torch.randn((num_experts, hidden_size), device="cuda", dtype=torch.bfloat16)
        * 0.2
    )
    assert is_tcgen05_fused_router_supported(x, w, top_k=top_k)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        ids_got, weights_got = tcgen05_fused_router_topk_softmax(x, w, top_k=top_k)

    logits_ref = x.float() @ w.float().t()
    top_vals_ref, top_ids_ref = torch.topk(logits_ref, k=top_k, dim=-1)
    weights_ref = torch.softmax(top_vals_ref, dim=-1)

    torch.testing.assert_close(
        weights_got.sum(dim=-1),
        torch.ones((num_tokens,), device="cuda", dtype=torch.float32),
        rtol=1e-4,
        atol=1e-4,
    )
    got_score_sum = torch.gather(logits_ref, 1, ids_got.long()).sum(dim=-1)
    ref_score_sum = top_vals_ref.sum(dim=-1)
    torch.testing.assert_close(got_score_sum, ref_score_sum, rtol=1e-3, atol=2e-3)

    exact_rows = (ids_got.sort(dim=-1).values == top_ids_ref.sort(dim=-1).values).all(
        dim=-1
    )
    if bool(exact_rows.any().item()):
        ord_got = ids_got[exact_rows].argsort(dim=-1)
        ord_ref = top_ids_ref[exact_rows].argsort(dim=-1)
        torch.testing.assert_close(
            torch.gather(weights_got[exact_rows], 1, ord_got),
            torch.gather(weights_ref[exact_rows], 1, ord_ref),
            rtol=1e-2,
            atol=2e-3,
        )

    # Verify zero-allocation CUDA Graph replay
    ids_buf = torch.empty((num_tokens, top_k), device="cuda", dtype=torch.int32)
    weights_buf = torch.empty((num_tokens, top_k), device="cuda", dtype=torch.float32)
    graph = torch.cuda.CUDAGraph()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        with torch.cuda.graph(graph):
            tcgen05_fused_router_topk_softmax(
                x, w, top_k=top_k, topk_ids=ids_buf, topk_weights=weights_buf
            )
    x_new = torch.randn_like(x) * 0.2
    x.copy_(x_new)
    graph.replay()
    torch.cuda.synchronize()
    logits_new = x_new.float() @ w.float().t()
    top_new_vals, _ = torch.topk(logits_new, k=top_k, dim=-1)
    torch.testing.assert_close(
        torch.gather(logits_new, 1, ids_buf.long()).sum(dim=-1),
        top_new_vals.sum(dim=-1),
        rtol=1e-3,
        atol=2e-3,
    )
