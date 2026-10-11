# 0004 — Backward device is any PyTorch device

**Status:** accepted (2026-10-07)

## Context
The target laptop GPU (Radeon 860M, gfx1152) is not in ROCm's official
PyTorch-on-Windows support list (ROCm 7.2.1 lists gfx1150/gfx1151). Other
users will have NVIDIA, other AMD, Intel or Apple GPUs.

## Decision
The backward pass is plain PyTorch, so the backward device is any
`torch.device`. `resolve_device("auto")` prefers cuda (NVIDIA and AMD ROCm),
xpu, mps, DirectML, then CPU. For the 860M on Windows the first candidate is
DirectML (`torch-directml`); on Linux, ROCm with an architecture override.

## Consequences
- Supporting a new GPU vendor needs no framework code, only PyTorch support.
- `torch-directml` pins specific PyTorch versions and is in maintenance mode:
  to be evaluated (TIMELINE F11); CPU remains the fallback.
