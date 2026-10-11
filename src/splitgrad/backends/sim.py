"""Software emulation of the NPU numerics.

Runs on the backward device, but rounds inputs to bf16 and accumulates in
float32, as the XDNA 2 matrix engine does. Lets you develop and test
everything (and validate the training idea) without NPU hardware.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F

from splitgrad.backends.base import Backend
from splitgrad.precision import bf16_roundtrip


class SimNpuBackend(Backend):
    """Emulates an NPU that multiplies bf16 inputs with float32 accumulation.

    Args:
        output: precision of the result written back by the NPU kernel.
            ``"fp32"`` (default) keeps the float32 accumulator, as the real
            ``npu`` backend does; ``"bf16"`` also rounds the output.
    """

    name = "sim"

    def __init__(self, output: Literal["bf16", "fp32"] = "fp32") -> None:
        if output not in ("bf16", "fp32"):
            raise ValueError(f"output must be 'bf16' or 'fp32', got {output!r}")
        self.output = output

    def matmul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # Products of bf16 values are exact in float32, so a float32 matmul of
        # rounded inputs reproduces "bf16 multiply, fp32 accumulate".
        out = torch.matmul(bf16_roundtrip(a.float()), bf16_roundtrip(b.float()))
        if self.output == "bf16":
            out = bf16_roundtrip(out)
        return out.to(a.dtype)

    def supports_elementwise(self, op: str, x: torch.Tensor) -> bool:
        if op in ("gelu", "softmax"):
            return op == "gelu" or 0 < x.shape[-1] <= 1024
        if op == "layer_norm":
            return x.shape[-1] % 16 == 0 and 0 < x.shape[-1] <= 1024
        return False

    def elementwise(self, op: str, x: torch.Tensor) -> torch.Tensor:
        # Same numerics as the NPU kernels: GELU and softmax take and return
        # bf16 (GELU in its tanh form); LayerNorm runs in float32.
        if op == "gelu":
            out = F.gelu(bf16_roundtrip(x.float()), approximate="tanh")
            return bf16_roundtrip(out).to(x.dtype)
        if op == "softmax":
            out = torch.softmax(bf16_roundtrip(x.float()), dim=-1)
            return bf16_roundtrip(out).to(x.dtype)
        if op == "layer_norm":
            return F.layer_norm(x.float(), x.shape[-1:], eps=1e-5).to(x.dtype)
        raise ValueError(op)

    def __repr__(self) -> str:
        return f"SimNpuBackend(output={self.output!r})"
