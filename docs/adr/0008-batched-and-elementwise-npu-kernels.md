# 0008 — Batched matmul and element-wise ops on the NPU

**Status:** accepted (2026-10-08)

## Context
`bmm` (attention) ran one NPU launch per matrix: hundreds of launches per
attention layer. GELU, softmax and LayerNorm always ran on the backward device,
so the forward pass could never be entirely on the NPU.

## Decision
- `batched_matmul`, a design derived from mlir-aie's `whole_array`: A and C are
  the batch stacked along rows, B is stacked too and each row block streams the
  B of its own batch. One launch per chunk of matrices (chunks of fixed size,
  last one zero-padded, at most 8192 stacked rows). Verified exact (relative
  error ~1e-7) on the first try.
- Element-wise kernels from the IRON library: GELU (bf16, tanh approximation,
  LUT), softmax over rows up to 1024 (bf16, rows padded with -inf), LayerNorm
  (`layer_f32`: float32, eps 1e-5, columns multiple of 16 up to 1024). Wired
  into `OffloadMode` for `aten.gelu`, `aten._softmax`, `aten._safe_softmax`
  (used by attention; fully-masked rows are zeroed as PyTorch does) and
  `aten.native_layer_norm` (mean and 1/std for the backward are computed on
  the device; weight and bias applied there too).
- Element-wise offload is **opt-in** (`OffloadPolicy(elementwise=...)`): each
  call moves the tensor to the NPU and back, which costs more than computing
  it on a GPU. It exists to study a forward pass entirely on the NPU.
- `offload()` turns off the fused "fast path" of `nn.TransformerEncoderLayer`
  / `nn.MultiheadAttention` (taken in eval mode without grad), which otherwise
  hides every operation of the layer — found by an NPU test.

## Consequences
- Attention products cost one launch per chunk instead of one per matrix.
- GELU/softmax add ~1e-2 absolute error (bf16 + LUT); LayerNorm is float32
  exact. The backward keeps PyTorch's exact formulas.
- IRON designs whose compile-time parameters are read from annotations must
  live at module level without `from __future__ import annotations`
  (`kernels/eltwise_designs.py`).
