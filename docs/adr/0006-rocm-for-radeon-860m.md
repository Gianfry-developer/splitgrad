# 0006 — ROCm (not DirectML) for the Radeon 860M backward pass

**Status:** accepted (2026-10-08); refines 0004

## Context
The NPU path needs CPython 3.13 (the XRT SDK ships `pyxrt` for 3.13 only).
`torch-directml`'s last release (0.2.5, Sept 2024) supports PyTorch 2.4.1 and
Python <= 3.12, so it cannot share a process with the NPU runtime. AMD now
publishes PyTorch builds for gfx1152 (Radeon 860M/840M) on Windows:
`torch[device-gfx1152]==2.14.0+rocm10.1.0` from
`https://stable.repo.amd.com/rocm/whl-next/`, for Python 3.11-3.14.

## Decision
Use the ROCm build of PyTorch in the IRON environment. The GPU appears as
`cuda` (HIP), so no splitgrad code is GPU-vendor specific.

## Consequences
- Forward on the NPU and backward on the 860M run in one process (tested).
- The ROCm build's CPU kernels are much slower than the CPU-only build
  (large MLP step on CPU: ~8.7 s vs ~0.5 s on the GPU), so CPU-only
  comparisons must use the `.venv` CPU build.
- Measured: NPU activity right before or during GPU work slows the GPU backward
  by ~20-40% (shared power/memory budget of the SoC), which limits the gain of
  combining both on this laptop.
- `torchvision` from PyPI is a CPU build compiled against a different PyTorch
  version: datasets and transforms work; its compiled ops may not.
