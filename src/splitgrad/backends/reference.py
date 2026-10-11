"""Exact backend: plain PyTorch matmul, no precision loss.

Useful as a control in experiments and to check that offloading itself does
not change results (only the NPU precision should).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from splitgrad.backends.base import Backend


class ReferenceBackend(Backend):
    name = "reference"

    def matmul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.matmul(a, b)

    def supports_elementwise(self, op: str, x: torch.Tensor) -> bool:
        return op in self.ELEMENTWISE_OPS

    def elementwise(self, op: str, x: torch.Tensor) -> torch.Tensor:
        if op == "gelu":
            return F.gelu(x)
        if op == "softmax":
            return torch.softmax(x, dim=-1)
        if op == "layer_norm":
            return F.layer_norm(x, x.shape[-1:], eps=1e-5)
        raise ValueError(op)
