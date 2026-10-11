# Precision

## Data types per device

| Device | Compute type | Notes |
|---|---|---|
| XDNA 2 NPU | **bf16** multiply, fp32 accumulate (also int8/int4) | no native fp32 matmul |
| GPU (e.g. Radeon 860M) | **fp32** | fp64 is very slow on consumer GPUs and not needed |
| Master weights | **fp32** | the only copy the optimizer updates |

bf16 keeps the fp32 exponent range with an 8-bit significand: rounding an
fp32 value to bf16 has a relative error of at most 2⁻⁸ ≈ 0.39%.
Converting bf16 back to fp32 is exact.

## Why master weights must stay fp32

Weight updates are tiny compared with the weights. In bf16,
`1.0 + 0.0001 == 1.0`: the update is lost ("swamping"). Keeping fp32
master weights and rounding only the copy sent to the NPU avoids it. This is
the same principle as standard mixed-precision training.
`tests/test_precision.py::test_swamping_is_why_master_weights_are_fp32`
demonstrates it.

## Gradients

The forward is computed with bf16-rounded operands; the backward uses
PyTorch's exact derivative formulas in fp32 on the saved activations
(straight-through with respect to the rounding). Empirically this matches
fp32 training: `tests/test_trainer.py::test_sim_training_tracks_exact_training`
and the MNIST results below.

## Measured: MNIST, 1 epoch, Adam lr 1e-3, batch 64, backward on CPU

Test accuracy (`sim` emulates the NPU; `npu` is the real Ryzen AI 7 350 NPU):

| Model | reference (fp32) | sim (bf16 forward) | **npu (real hardware)** | Matmul FLOPs on the NPU |
|---|---|---|---|---|
| MLP 784-256-10 | 96.15% | 96.28% | **96.07%** | 98.9% |
| CNN (2 conv + linear) | 98.10% | 98.11% | **98.15%** | 100% |
| LSTM (28 steps × 28 px, hidden 128) | 96.77% | 96.85% | **96.42%** | 99.9% |
| Transformer (ViT-like, 2 layers, dim 64) | 91.27% | 90.72% | **91.45%** | 84.2% (small attention products stay on CPU) |

Single seed (0), single epoch: differences of ~0.5 points are within run-to-run
noise. A multi-seed study is planned before drawing conclusions.

## Training speed (ms per step, median; `benchmarks/train_speed.py`, final runtime)

PyTorch 2.14 ROCm build (GPU = Radeon 860M via ROCm; this build's CPU kernels are
slow, so "cpu" rows understate a CPU-only PyTorch build). Batch 64, `mlp_large`
= 784-4096-4096-4096-10 with batch 1024.

| Model | cpu only | gpu only | npu (all matmuls) + cpu | npu (break-even) + gpu | npu (all matmuls) + gpu | npu + gpu, pipelined |
|---|---|---|---|---|---|---|
| MLP | 4.8 | **1.4** | 10.1 | 1.9 | 9.1 | 1.6 |
| CNN | 35.4 | **11.4** | 36.3 | 15.7 | 54.4 | **11.4** |
| LSTM | 378.6 | 15.3 | 88.9 | 21.7 | 47.1 | **14.0** |
| Transformer | 205.7 | 19.2 | 488.8 | **17.7** | 806.2 | 18.4 |
| MLP large | 8677.7 | **477.9** | 5966.7 | 570.6 | 606.1 | 623.6 |

What the numbers say:

- On this laptop the Radeon 860M is the fastest single device for training.
- The NPU accelerates the forward pass over a slow CPU (LSTM 4x, large MLP
  1.5x on the whole step) and, for large matmuls, over the GPU (large MLP
  forward: 150 ms on the NPU vs 225 ms on the GPU), but the whole step does not
  get faster: NPU activity slows the GPU backward by 20-40% (shared SoC
  power/memory budget, measured with unrelated NPU work; see ADR 0006).
- Pipelining (forward k+1 overlapped with backward k) gives up to ~1.3x where
  Python overhead dominates (LSTM 15-22 -> 14 ms).
- "All matmuls" (`min_flops=0`) is slower on small models: each NPU call costs
  ~0.13 ms of latency plus transfers. The default threshold keeps only the
  products where the NPU wins (break-even ~5e8 FLOPs, `benchmarks/matmul_crossover.py`).

Single runs on one machine; numbers vary by ~10-20% with temperature.
