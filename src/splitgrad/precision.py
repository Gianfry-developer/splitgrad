"""Numeric precision helpers.

The XDNA 2 NPU multiplies in bfloat16 (bf16) and accumulates in float32.
bf16 keeps the float32 exponent range but only 8 bits of mantissa
(relative rounding error <= 2**-8). These helpers make that behaviour
explicit and measurable.
"""

from __future__ import annotations

import torch

#: Maximum relative error introduced by rounding a float32 value to bf16
#: (round-to-nearest-even, half an ulp of an 8-bit significand).
BF16_MAX_REL_ERROR = 2.0**-8


def to_bf16(t: torch.Tensor) -> torch.Tensor:
    """Round ``t`` to bfloat16 (round-to-nearest-even)."""
    return t.to(torch.bfloat16)


def bf16_roundtrip(t: torch.Tensor) -> torch.Tensor:
    """Round ``t`` to bf16 and convert it back to its original dtype.

    This is exactly the value the NPU "sees" when it receives ``t``.
    The bf16 -> float32 conversion is exact, so all the error comes from the
    first rounding.
    """
    if t.dtype == torch.bfloat16:
        return t
    return t.to(torch.bfloat16).to(t.dtype)


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Max absolute difference, normalised by the largest magnitude in ``expected``."""
    actual = actual.detach().to(torch.float64)
    expected = expected.detach().to(torch.float64)
    scale = expected.abs().max().clamp_min(torch.finfo(torch.float64).tiny)
    return float((actual - expected).abs().max() / scale)
