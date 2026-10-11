"""Selection of the backward device (the GPU that runs backward + optimizer).

Any device PyTorch supports works, because the backward pass is plain
PyTorch: NVIDIA and AMD ROCm GPUs (``cuda``), Intel GPUs (``xpu``),
Apple GPUs (``mps``), DirectML on Windows (any DirectX 12 GPU, including the
Radeon 860M, via the optional ``torch-directml`` package), or the CPU.
"""

from __future__ import annotations

import importlib

import torch


def _directml_device() -> torch.device | None:
    try:
        torch_directml = importlib.import_module("torch_directml")
    except ImportError:
        return None
    if torch_directml.device_count() == 0:
        return None
    return torch_directml.device()


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Turn ``"auto"``, ``"directml"`` or any PyTorch device string into a device.

    ``"auto"`` prefers, in order: cuda, xpu, mps, directml, cpu.
    """
    if isinstance(device, torch.device):
        return device
    if device == "directml":
        dml = _directml_device()
        if dml is None:
            raise RuntimeError("DirectML requested but torch-directml is not installed or no GPU.")
        return dml
    if device != "auto":
        return torch.device(device)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    dml = _directml_device()
    if dml is not None:
        return dml
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    """Wait for queued work on ``device`` (needed for honest timings)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xpu":
        torch.xpu.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
