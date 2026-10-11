"""Element-wise operations on the NPU: GELU, softmax (last dim), LayerNorm.

Designs come from the IRON kernel library (``kernels.gelu``,
``kernels.softmax``) and from the vendored ``norm`` example (``layer_f32``).
They are compiled per padded static size and launched through
:mod:`splitgrad.kernels.runtime`.

Numerics and constraints (measured on XDNA 2, IRON 1.4.4)
--------------------------------------------------------
- GELU: bf16 in/out, tanh approximation with a lookup table; abs error ~1e-2.
  Sizes must be multiples of 16384 elements (tile 1024 x 8 columns x 2 channels).
- Softmax: bf16 in/out over rows of up to 1024 elements; rows are padded to a
  multiple of 32 with ``-inf`` (contributes exp(-inf) = 0); abs error ~1e-2,
  row sums 0.996-1.004. Total size: multiple of row length x 16.
- LayerNorm: float32 in/out (no rounding, abs error ~5e-7), eps = 1e-5, no
  affine part (weight and bias are applied by the caller). Columns must be a
  multiple of 16 (they cannot be padded without changing mean and variance);
  rows a multiple of 8 (8 cores). 64-256 columns verified; 4096 does not compile.

Sizes are rounded up to power-of-two multiples of the alignment, so a model
needs few distinct compiled sizes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from splitgrad.kernels.runtime import LoadedKernel, runtime

#: Elements per GELU launch granule: tile 1024 x 8 columns x 2 channels.
GELU_GRANULE = 16384
#: Softmax rows are padded to a multiple of this (kernel vector step).
SOFTMAX_ROW_ALIGN = 32
#: Longest softmax row handled on the NPU.
SOFTMAX_MAX_ROW = 1024
#: Workers of the softmax design (8 columns x 2 channels): rows come in groups.
SOFTMAX_ROW_GROUP = 16
#: LayerNorm limits (columns must divide by 16; rows come in groups of 8 cores).
LAYER_NORM_COL_ALIGN = 16
LAYER_NORM_MAX_COLS = 1024
LAYER_NORM_ROW_GROUP = 8
#: LayerNorm epsilon hard-coded in the kernel.
LAYER_NORM_EPS = 1e-5


def _bucket(n: int, granule: int) -> int:
    """Smallest ``granule * 2**k`` >= n."""
    size = granule
    while size < n:
        size *= 2
    return size


def _round_up(x: int, multiple: int) -> int:
    return -(-x // multiple) * multiple


class NpuElementwise:
    """GELU / softmax / LayerNorm on the NPU. Results keep the input's device and dtype."""

    def __init__(self) -> None:
        from aie.iron import str_to_dtype

        from splitgrad.kernels._vendor.norm import norm
        from splitgrad.kernels.eltwise_designs import gelu_design, softmax_design

        self._np_bf16 = str_to_dtype("bf16")
        self.runtime = runtime()
        self._artifacts: dict[tuple, tuple[Any, Any]] = {}
        self._gelu_design = gelu_design
        self._softmax_design = softmax_design
        self._norm_design = norm

    @property
    def compiled(self) -> list[tuple]:
        """Keys of the designs compiled so far in this process."""
        return list(self._artifacts)

    def _load(self, key: tuple, design, buffers: list[tuple[tuple[int, ...], Any]]) -> LoadedKernel:
        if key not in self._artifacts:
            self._artifacts[key] = design.compile()
        xclbin_path, insts_path = self._artifacts[key]
        return self.runtime.load(("eltwise", key), xclbin_path, insts_path, buffers)

    def _to_bf16_np(self, t: torch.Tensor) -> np.ndarray:
        t = t.detach().to(torch.bfloat16)
        if t.device.type != "cpu":
            t = t.cpu()
        return t.contiguous().view(torch.int16).numpy().view(self._np_bf16)

    @staticmethod
    def _back(out: np.ndarray, like: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(np.array(out, dtype=np.float32)).to(like.device, like.dtype)

    # -- GELU -----------------------------------------------------------------------

    def gelu(self, x: torch.Tensor) -> torch.Tensor:
        n = x.numel()
        size = _bucket(n, GELU_GRANULE)
        bf16 = self._np_bf16
        with self.runtime.lock:
            entry = self._load(
                ("gelu", size),
                self._gelu_design.specialize(size=size),
                [((size,), bf16), ((size,), bf16)],
            )
            entry.views[0][:n] = self._to_bf16_np(x.reshape(-1))
            entry.views[0][n:] = 0
            self.runtime.run(entry, inputs=[0], outputs=[1])
            return self._back(entry.views[1][:n], x).reshape(x.shape)

    # -- softmax ----------------------------------------------------------------------

    @staticmethod
    def softmax_supported(x: torch.Tensor) -> bool:
        return 0 < x.shape[-1] <= SOFTMAX_MAX_ROW

    def softmax(self, x: torch.Tensor) -> torch.Tensor:
        """Softmax over the last dimension."""
        length = x.shape[-1]
        rows = x.numel() // length
        row = _round_up(length, SOFTMAX_ROW_ALIGN)
        rows_padded = _bucket(rows, SOFTMAX_ROW_GROUP)
        size = rows_padded * row
        bf16 = self._np_bf16
        with self.runtime.lock:
            entry = self._load(
                ("softmax", size, row),
                self._softmax_design.specialize(size=size, row=row),
                [((size,), bf16), ((size,), bf16)],
            )
            view = entry.views[0].reshape(rows_padded, row)
            view[:rows, :length] = self._to_bf16_np(x.reshape(rows, length))
            view[:rows, length:] = -np.inf  # padding columns contribute exp(-inf) = 0
            view[rows:, :] = 0
            self.runtime.run(entry, inputs=[0], outputs=[1])
            out = entry.views[1].reshape(rows_padded, row)[:rows, :length]
            return self._back(out, x).reshape(x.shape)

    # -- LayerNorm -----------------------------------------------------------------------

    @staticmethod
    def layer_norm_supported(cols: int) -> bool:
        return cols % LAYER_NORM_COL_ALIGN == 0 and 0 < cols <= LAYER_NORM_MAX_COLS

    def layer_norm(self, x: torch.Tensor) -> torch.Tensor:
        """``(x - mean) / sqrt(var + 1e-5)`` over the last dimension (no affine part)."""
        cols = x.shape[-1]
        rows = x.numel() // cols
        rows_padded = _bucket(rows, LAYER_NORM_ROW_GROUP)
        f32 = np.float32
        with self.runtime.lock:
            entry = self._load(
                ("layer_norm", rows_padded, cols),
                self._norm_design.specialize(
                    sequence_length=rows_padded, embedding_dim=cols, op="layer_f32"
                ),
                [((rows_padded, cols), f32), ((rows_padded, cols), f32)],
            )
            src = x.detach().reshape(rows, cols).to(torch.float32)
            if src.device.type != "cpu":
                src = src.cpu()
            entry.views[0][:rows] = src.numpy()
            entry.views[0][rows:] = 0
            self.runtime.run(entry, inputs=[0], outputs=[1])
            return self._back(entry.views[1][:rows], x).reshape(x.shape)
