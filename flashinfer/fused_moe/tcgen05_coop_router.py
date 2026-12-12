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

from __future__ import annotations

from typing import Optional

import torch

from ..api_logging import flashinfer_experimental_api


def is_tcgen05_fused_router_supported(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    top_k: int,
) -> bool:
    """Return ``True`` when :func:`tcgen05_fused_router_topk_softmax` supports the inputs."""
    from ..experimental.tcgen05_coop_router import is_tcgen05_coop_router_supported

    return is_tcgen05_coop_router_supported(hidden_states, router_weight, top_k)


@flashinfer_experimental_api(feature="tcgen05 + cuda.coop.cutlass fused MoE router")
def tcgen05_fused_router_topk_softmax(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    *,
    top_k: int,
    topk_ids: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Fused SM10x ``tcgen05`` Tensor Memory MoE router GEMM + Top-K softmax.

    Computes ``logits = hidden_states @ router_weight.T`` in ``Float32`` inside
    Tensor Memory (`TMEM`) and fuses Top-K selection + softmax renormalization
    over the selected experts via ``cuda.coop.cutlass`` (``coop.topk_max_pairs``,
    ``coop.reduce``, and ``coop.sum``) without materializing ``[M, E]`` logits
    in global memory.

    Parameters
    ----------
    hidden_states : torch.Tensor
        Row-major ``bfloat16`` ``[num_tokens, hidden_size]`` activations on an
        SM10x CUDA device (16-byte aligned base pointer and row stride).
    router_weight : torch.Tensor
        Row-major ``bfloat16`` ``[num_experts, hidden_size]`` router weights
        with ``num_experts in {128, 256}`` and ``hidden_size`` a multiple of
        ``128`` up to ``4096``.
    top_k : int
        Number of routed experts per token (``1 <= top_k <= 32``).
    topk_ids : Optional[torch.Tensor]
        Optional pre-allocated contiguous ``int32`` ``[num_tokens, top_k]``
        output buffer (recommended for CUDA Graph capture).
    topk_weights : Optional[torch.Tensor]
        Optional pre-allocated contiguous ``float32`` ``[num_tokens, top_k]``
        output buffer (recommended for CUDA Graph capture).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(topk_ids, topk_weights)`` of shapes ``[num_tokens, top_k]`` with
        dtypes ``(torch.int32, torch.float32)``.
    """
    from ..experimental.tcgen05_coop_router import run_tcgen05_fused_router_topk_softmax

    return run_tcgen05_fused_router_topk_softmax(
        hidden_states,
        router_weight,
        top_k=top_k,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
    )


__all__ = [
    "is_tcgen05_fused_router_supported",
    "tcgen05_fused_router_topk_softmax",
]
