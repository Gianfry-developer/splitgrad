# 0001 — Forward pass on the NPU, backward pass on the GPU

**Status:** accepted (2026-10-07)

## Context
Ryzen AI PCs have three compute devices sharing the same RAM: CPU, an
integrated GPU and an XDNA 2 NPU. The NPU is fast and power-efficient for
bf16/int8 matrix multiplication but has no training software stack. The GPU
runs PyTorch autograd.

## Decision
Split each training step: the forward-pass matrix multiplications run on the
NPU (bf16); loss, backward and optimizer run on the GPU (fp32) with fp32
master weights; the updated weights are copied back to the NPU in bf16.

## Consequences
- Forward activations must be returned by the NPU for the backward pass.
- The backward (~2x the forward FLOPs) dominates a sequential step; real
  speed-ups require overlapping NPU forward and GPU backward (pipelining).
- Numerics equal standard mixed-precision training (validated with the
  `sim` backend before using hardware).
