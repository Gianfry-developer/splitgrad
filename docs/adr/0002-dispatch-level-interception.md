# 0002 — Intercept matmuls with a TorchDispatchMode

**Status:** accepted (2026-10-07)

## Context
The framework must work with MLPs, CNNs, RNN/LSTM/GRU and Transformers. Two
options were considered:
1. custom `autograd.Function` + replacement module per layer type;
2. intercept the ATen ops that carry the FLOPs (`mm`, `addmm`, `bmm`,
   `baddbmm`, `convolution`) below autograd.

A probe on PyTorch 2.11 showed option 2 catches linear, conv, attention
(`nn.MultiheadAttention`, SDPA math path) and GRU on CPU, while the fused
LSTM kernel and fused SDPA kernels hide their matmuls.

## Decision
Use a `TorchDispatchMode` (`OffloadMode`). Force the math SDPA backend inside
`offload()`. Replace `nn.RNNBase` modules with `DecomposedRNN` (sharing
parameters) via `convert()`.

## Consequences
- Any model works without rewriting layers; backward uses PyTorch's own
  derivative formulas.
- Every ATen op passes through a Python check during the forward: small
  overhead, acceptable while the NPU transfer cost dominates.
- New fused ops in future PyTorch versions may need a handler or a
  decomposition; tests compare offloaded vs. plain results to catch this.
