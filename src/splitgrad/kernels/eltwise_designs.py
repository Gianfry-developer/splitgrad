"""IRON designs for element-wise NPU kernels (GELU, softmax).

Kept in their own module, at module level and *without*
``from __future__ import annotations``: IRON reads the ``CompileTime[...]``
annotations at runtime to know which arguments are compile-time parameters.
Requires the IRON environment.
"""

import aie.iron as iron
import numpy as np
from aie.iron import CompileTime, In, Out, kernels
from aie.iron.algorithms import transform_parallel
from ml_dtypes import bfloat16


@iron.jit
def gelu_design(a_in: In, b_out: Out, *, size: CompileTime[int]):
    """bf16 GELU (tanh approximation) over ``size`` elements, 8 columns x 2 channels."""
    return transform_parallel(
        kernels.gelu(tile_size=1024),
        np.ndarray[(size,), np.dtype[bfloat16]],
        tile_size=1024,
        num_channels=2,
        pass_size_to_kernel=False,
    )


@iron.jit
def softmax_design(a_in: In, b_out: Out, *, size: CompileTime[int], row: CompileTime[int]):
    """bf16 softmax over consecutive rows of ``row`` elements (``size`` in total)."""
    return transform_parallel(
        kernels.softmax(tile_size=row),
        np.ndarray[(size,), np.dtype[bfloat16]],
        tile_size=row,
        num_channels=2,
        pass_size_to_kernel=True,
    )
