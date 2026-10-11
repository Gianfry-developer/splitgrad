"""Forward-pass backends and the registry used to pick one."""

from __future__ import annotations

import warnings

from splitgrad.backends.base import Backend
from splitgrad.backends.cpu import CpuBackend
from splitgrad.backends.npu import NpuBackend
from splitgrad.backends.reference import ReferenceBackend
from splitgrad.backends.sim import SimNpuBackend

_REGISTRY: dict[str, type[Backend]] = {
    NpuBackend.name: NpuBackend,
    SimNpuBackend.name: SimNpuBackend,
    ReferenceBackend.name: ReferenceBackend,
    CpuBackend.name: CpuBackend,
}


def available_backends() -> list[str]:
    """Names of the backends that can run on this machine."""
    return [name for name, cls in _REGISTRY.items() if cls.is_available()]


def get_backend(backend: str | Backend = "auto") -> Backend:
    """Return a backend instance.

    ``"auto"`` picks the real NPU when its runtime is available, otherwise the
    ``"sim"`` emulation (with a warning, so results are never silently
    simulated).
    """
    if isinstance(backend, Backend):
        return backend
    if backend == "auto":
        if NpuBackend.is_available():
            return NpuBackend()
        warnings.warn(
            "NPU runtime not available: using the 'sim' backend (bf16 emulation).",
            RuntimeWarning,
            stacklevel=2,
        )
        return SimNpuBackend()
    try:
        cls = _REGISTRY[backend]
    except KeyError:
        raise ValueError(f"unknown backend {backend!r}; choose from {sorted(_REGISTRY)}") from None
    return cls()


__all__ = [
    "Backend",
    "CpuBackend",
    "NpuBackend",
    "ReferenceBackend",
    "SimNpuBackend",
    "available_backends",
    "get_backend",
]
