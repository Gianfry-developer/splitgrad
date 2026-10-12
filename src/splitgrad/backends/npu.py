"""Real AMD XDNA 2 NPU backend (IRON matmul design + direct XRT launches).

Needs the IRON environment: ``mlir_aie`` and ``pyxrt`` importable and an NPU
visible to XRT (see docs/it/setup-windows.md). When they are missing,
``is_available()`` is False and ``get_backend("auto")`` falls back to ``sim``.
"""

from __future__ import annotations

import functools
import importlib.util
import warnings
from typing import Any

import torch

from splitgrad.backends.base import Backend

#: Below this many FLOPs per call the CPU is faster than the NPU on the reference
#: machine (Ryzen AI 7 350, 16 threads, XDNA 2 with 8 columns): every NPU call pays
#: ~0.22 ms of launch + transfer latency. Measured with
#: benchmarks/matmul_crossover.py (break-even ~5.4e8 FLOPs, 2x faster at 2e9).
NPU_BREAK_EVEN_FLOPS = 500_000_000


@functools.cache
def _npu_runtime_present() -> bool:
    if importlib.util.find_spec("aie") is None or importlib.util.find_spec("pyxrt") is None:
        return False
    try:
        from splitgrad.kernels.runtime import runtime

        return "NPU" in runtime().name
    except Exception:
        return False


def _content_tag(t: torch.Tensor) -> tuple[Any, ...]:
    """Identifies the current content of ``t`` without reading it.

    The version counter is shared by a tensor and its views and is bumped by
    every in-place operation (optimizer steps included), so the tag changes
    whenever the weights change. The backend keeps ``t`` alive while the tag is
    in use, so no other tensor can take over the same address.
    """
    return (t.data_ptr(), t._version, tuple(t.shape), t.stride(), t.dtype, str(t.device))


class NpuBackend(Backend):
    """Runs forward matmuls on the NPU: bf16 inputs, fp32 accumulation and output.

    Args:
        n_cols: AIE columns used by the matmul design (8 = whole XDNA 2 array).
        min_flops: products below this size (per NPU call) stay on the backward
            device. The default is the measured break-even point, so offloading
            never slows a matmul down; use ``min_flops=0`` to send every matmul
            to the NPU (useful to study the numerics, slower on small models).
        cache_weights: skip re-uploading a right-hand matrix that is already
            on the NPU (weights between optimizer steps, recurrent weights
            across time steps).
        conv_zero_copy: let the GPU write convolution blocks straight into the
            NPU buffers (PyTorch ROCm on an APU); False copies through host
            memory (ablation).

    Batched products (``bmm``, attention) run as one launch per chunk of
    matrices (``batched_matmul`` design). Element-wise GELU / softmax /
    LayerNorm run on the NPU when the offload policy asks for them.
    """

    name = "npu"

    @classmethod
    def is_available(cls) -> bool:
        return _npu_runtime_present()

    def __init__(
        self,
        *,
        n_cols: int = 8,
        min_flops: int = NPU_BREAK_EVEN_FLOPS,
        cache_weights: bool = True,
        conv_zero_copy: bool = True,
    ) -> None:
        if not self.is_available():
            raise RuntimeError(
                "NPU runtime not available: activate the IRON environment "
                "(see docs/it/setup-windows.md) or use backend='sim'."
            )
        from splitgrad.kernels.matmul import NpuMatmul, TileConfig

        self.min_flops = min_flops
        self.cache_weights = cache_weights
        self.conv_zero_copy = conv_zero_copy
        self._matmul = NpuMatmul(TileConfig(n_cols=n_cols))
        self._eltwise = None  # NpuElementwise, created on first use
        self._conv = None  # NpuConv2d, created on first use
        # Shapes whose design failed to compile or run: computed by PyTorch instead.
        self._failed: set[tuple] = set()

    @property
    def compiled_shapes(self) -> list[tuple[int, int, int]]:
        """Padded matmul shapes compiled so far (each costs ~2.5 s once)."""
        return self._matmul.compiled_shapes

    @property
    def compiled_batched_shapes(self) -> list[tuple[int, int, int, int]]:
        """Padded (batch, M, K, N) of the batched matmul designs compiled so far."""
        return self._matmul.compiled_batched_shapes

    @property
    def compiled_conv_shapes(self) -> list[tuple]:
        """(tile m, k, n, padded M, K, N) of the convolution designs compiled so far."""
        return [] if self._conv is None else self._conv.compiled_shapes

    @property
    def launches(self) -> int:
        """NPU kernel launches since the process started (all backends share the NPU)."""
        return self._matmul.runtime.launches

    @property
    def weight_cache_hits(self) -> int:
        """How many weight uploads were skipped because the NPU already had them."""
        return self._matmul.weight_cache_hits

    def supports(self, a: torch.Tensor, b: torch.Tensor) -> bool:
        if not super().supports(a, b):
            return False
        # Batched products are one launch per chunk, so the whole batch counts.
        flops = 2 * a.shape[-2] * a.shape[-1] * b.shape[-1]
        if a.dim() == 3:
            flops *= a.shape[0]
        return flops >= self.min_flops and self._shape_key(a, b) not in self._failed

    @staticmethod
    def _shape_key(a: torch.Tensor, b: torch.Tensor) -> tuple:
        return (*a.shape, b.shape[-1])

    def weights_updated(self) -> None:
        self._matmul.invalidate_weights()

    def matmul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        tag = _content_tag(b) if self.cache_weights else None
        # Tensors stay on their device: NpuMatmul rounds them to bf16 there and
        # copies them only when needed (cached weights are not copied at all).
        a_in, b_in = a.detach(), b.detach()
        key = self._shape_key(a, b)
        run = self._matmul if a.dim() == 2 else self._matmul.bmm
        out = self._with_fallback(
            "matmul",
            key,
            lambda: run(a_in, b_in, b_tag=tag, b_owner=b),
            lambda: a.float() @ b.float(),
        )
        return out.to(device=a.device, dtype=a.dtype)

    def _with_fallback(self, what: str, key: tuple, npu_fn, torch_fn):
        """Run ``npu_fn``; on a compile/kernel error, warn once and use PyTorch from then on."""
        if key in self._failed:
            return torch_fn()
        try:
            return npu_fn()
        except RuntimeError as exc:  # IRON compilation or kernel error for this shape
            self._failed.add(key)
            first_line = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            warnings.warn(
                f"NPU {what} {key} failed ({first_line}); computing it with PyTorch from now on.",
                RuntimeWarning,
                stacklevel=3,
            )
            return torch_fn()

    # -- convolutions -------------------------------------------------------------------

    def conv2d(self, x, weight, stride, padding, dilation) -> torch.Tensor:
        """Streamed im2col + matmul on the NPU (see :mod:`splitgrad.kernels.conv`)."""
        if self._conv is None:
            from splitgrad.kernels.conv import NpuConv2d

            self._conv = NpuConv2d(n_cols=self._matmul.tiles.n_cols, zero_copy=self.conv_zero_copy)
        key = ("conv2d", *x.shape, *weight.shape, *stride, *padding, *dilation)
        return self._with_fallback(
            "conv2d",
            key,
            lambda: self._conv(x, weight, stride, padding, dilation),
            lambda: torch.nn.functional.conv2d(
                x.detach(), weight.detach(), None, stride, padding, dilation
            ),
        )

    # -- element-wise operations -------------------------------------------------------

    def _elementwise_kernels(self):
        if self._eltwise is None:
            from splitgrad.kernels.elementwise import NpuElementwise

            self._eltwise = NpuElementwise()
        return self._eltwise

    def supports_elementwise(self, op: str, x: torch.Tensor) -> bool:
        from splitgrad.kernels.elementwise import NpuElementwise

        if (op, *x.shape) in self._failed:
            return False
        if op == "gelu":
            return x.numel() > 0
        if op == "softmax":
            return NpuElementwise.softmax_supported(x)
        if op == "layer_norm":
            return NpuElementwise.layer_norm_supported(x.shape[-1])
        return False

    def elementwise(self, op: str, x: torch.Tensor) -> torch.Tensor:
        from splitgrad.backends.reference import ReferenceBackend

        kernels = self._elementwise_kernels()
        return self._with_fallback(
            op,
            (op, *x.shape),
            lambda: getattr(kernels, op)(x),
            lambda: ReferenceBackend().elementwise(op, x),
        )

    def __repr__(self) -> str:
        return (
            f"NpuBackend(n_cols={self._matmul.tiles.n_cols}, min_flops={self.min_flops}, "
            f"cache_weights={self.cache_weights})"
        )
