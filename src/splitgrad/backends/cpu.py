"""Forward matmuls on the CPU while the model lives on another device.

The "CPU forward + GPU backward" configuration of the heterogeneous-training
idea. The product is computed with NumPy (float32): NumPy wheels ship an
optimised OpenBLAS, while some PyTorch builds (the ROCm build for Windows,
``BLAS_INFO=open``) use a generic BLAS ~16x slower on the CPU.
"""

from __future__ import annotations

import numpy as np
import torch

from splitgrad.backends.base import Backend


class CpuBackend(Backend):
    """Exact float32 matmul on the CPU (NumPy/OpenBLAS); result back on the input's device."""

    name = "cpu"

    def matmul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a_np = a.detach().to("cpu", torch.float32).numpy()
        b_np = b.detach().to("cpu", torch.float32).numpy()
        out = torch.from_numpy(np.matmul(a_np, b_np))
        return out.to(device=a.device, dtype=a.dtype)
