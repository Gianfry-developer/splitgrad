"""Expose NPU buffers to the GPU without copies (shared memory on AMD APUs).

On a Ryzen AI APU the CPU, the integrated GPU and the NPU share the same
physical RAM. An XRT buffer is host memory mapped into the process; registering
it with HIP as *mapped* host memory gives the GPU a device address for the same
bytes. A GPU kernel can then write the NPU's inputs and read its outputs
directly: no staging copy, no CPU memcpy (measured: 32 GB/s against 12 GB/s
for a copy to pinned memory, on a strided 576x4096 bf16 block).

Only HIP (PyTorch ROCm) is supported; elsewhere :func:`map_to_device` returns
``None`` and callers fall back to host copies.
"""

from __future__ import annotations

import ctypes
import functools
import glob
import os
import sys
import types
from collections.abc import Callable

import numpy as np
import torch

_HIP_HOST_REGISTER_MAPPED = 0x02


@functools.cache
def _hip():
    """The HIP runtime library used by this PyTorch build, or None."""
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is None:
        return None
    base = os.path.dirname(torch.__file__)
    if sys.platform == "win32":
        patterns = [
            os.path.join(base, "lib", "amdhip64*.dll"),
            os.path.join(base, "..", "_rocm_sdk_core", "bin", "amdhip64*.dll"),
        ]
        loader = ctypes.WinDLL
    else:
        patterns = [
            os.path.join(base, "lib", "libamdhip64.so*"),
            os.path.join(base, "..", "_rocm_sdk_core", "lib", "libamdhip64.so*"),
        ]
        loader = ctypes.CDLL
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            try:
                return loader(path)
            except OSError:
                continue
    return None


def _cuda_array(pointer: int, shape: tuple[int, ...], typestr: str) -> torch.Tensor:
    interface = types.SimpleNamespace(
        __cuda_array_interface__={
            "shape": shape,
            "typestr": typestr,
            "data": (pointer, False),
            "version": 3,
            "strides": None,
        }
    )
    return torch.as_tensor(interface, device="cuda")


def map_to_device(view: np.ndarray) -> tuple[torch.Tensor, Callable[[], None]] | None:
    """A CUDA/HIP tensor aliasing ``view`` (a contiguous host array), and its release.

    bf16 arrays come back as ``torch.bfloat16``, float32 as ``torch.float32``.
    The release function unregisters the memory: call it before the buffer is
    freed, and drop the tensor first.
    """
    hip = _hip()
    if hip is None or not view.flags.c_contiguous:
        return None
    pointer = ctypes.c_void_p(view.ctypes.data)
    if hip.hipHostRegister(pointer, ctypes.c_size_t(view.nbytes), _HIP_HOST_REGISTER_MAPPED):
        return None
    device_pointer = ctypes.c_void_p()
    if hip.hipHostGetDevicePointer(ctypes.byref(device_pointer), pointer, ctypes.c_uint(0)):
        hip.hipHostUnregister(pointer)
        return None
    if view.dtype.itemsize == 2:
        tensor = _cuda_array(device_pointer.value, view.shape, "<i2").view(torch.bfloat16)
    elif view.dtype == np.float32:
        tensor = _cuda_array(device_pointer.value, view.shape, "<f4")
    else:
        hip.hipHostUnregister(pointer)
        return None
    return tensor, lambda: hip.hipHostUnregister(pointer)
