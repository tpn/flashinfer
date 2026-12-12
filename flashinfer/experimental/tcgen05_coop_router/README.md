# Experimental `tcgen05` + `cuda.coop.cutlass` Fused MoE Router

## Overview

`flashinfer.fused_moe.tcgen05_fused_router_topk_softmax` is an experimental
SM10x CuTe DSL kernel that fuses the BF16 MoE router projection GEMM
(`hidden_states @ router_weight.T`) directly with Top-K selection and softmax
renormalization in a single kernel launch:

1. **Warp-specialized TMA + `tcgen05.mma` mainloop**: Streams `128`-element
   hidden chunks of `[M, H]` tokens (`M_BOX = 8`) and `[E, H]` router weights
   (`E in {128, 256}`) into shared memory via TMA and accumulates `Float32`
   logits inside Tensor Memory (`TMEM`).
2. **On-chip `TMEM` -> `cuda.coop.cutlass` epilogue**: Loads `TMEM` accumulators
   into registers via `tcgen05.Ld32x32bOp`, selects the top-`k` experts via
   `coop.topk_max_pairs`, and normalizes the selected logits via `coop.reduce`
   (`max`), `exp2`, and `coop.sum` without writing `[M, E]` logits to global
   memory.

## Opt-In and Requirements

- Calling `flashinfer.fused_moe.tcgen05_fused_router_topk_softmax` explicitly
  opts in and emits one `ExperimentalWarning` per process.
- Requires `cuda-coop-cutlass`, `nvidia-cutlass-dsl[cu13]>=4.9.0.dev1,<5`,
  CUDA 13.1-13.4 NVRTC/nvJitLink, and an `SM10x` GPU with `tcgen05` Tensor
  Memory (`major == 10`).
- Current qualified domain:
  - `hidden_states`: `bfloat16` `[M, H]`, 16-byte base and row-stride aligned
  - `router_weight`: `bfloat16` `[E, H]` with `E in {128, 256}` and
    `H in [128, 4096]` (`H % 128 == 0`)
  - `top_k`: `1 <= top_k <= 32`
  - CUDA Graph capture is supported after a prior warmup call outside capture.
