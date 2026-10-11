"""The interface every forward-pass backend implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class Backend(ABC):
    """Executes the matrix multiplications of the forward pass.

    Matrix multiplications (linear layers, convolutions via im2col, attention,
    recurrent gates) are where almost all of the forward FLOPs are, so they are
    the only operation a backend must provide. Everything else (activations,
    normalisations, the loss) stays on the backward device.

    Tensors are given and returned on the *backward device* (the device the
    model lives on). Moving data to the accelerator and back is the backend's
    job.
    """

    #: Short identifier used by :func:`splitgrad.get_backend`.
    name: str = "abstract"

    @classmethod
    def is_available(cls) -> bool:
        """Whether this backend can run on the current machine."""
        return True

    @abstractmethod
    def matmul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Return ``a @ b``.

        Shapes: ``(M, K) @ (K, N)`` or batched ``(B, M, K) @ (B, K, N)``.
        The result has the dtype and device of ``a``.
        """

    def supports(self, a: torch.Tensor, b: torch.Tensor) -> bool:
        """Whether this backend can compute ``a @ b``; if not, PyTorch does it."""
        return a.dim() in (2, 3) and a.dim() == b.dim()

    def conv2d(self, x, weight, stride, padding, dilation) -> torch.Tensor | None:
        """Optional dedicated 2-D convolution (no bias, ``groups == 1``).

        Return ``None`` (the default) to let splitgrad compute it as im2col +
        :meth:`matmul`. A backend overrides it when it has a faster data path
        for convolutions. Same shapes, dtype and device as ``F.conv2d``.
        """
        return None

    #: Element-wise operations a backend may implement (see :meth:`elementwise`).
    ELEMENTWISE_OPS = ("gelu", "softmax", "layer_norm")

    def supports_elementwise(self, op: str, x: torch.Tensor) -> bool:
        """Whether :meth:`elementwise` can compute ``op`` on ``x``. Default: no."""
        return False

    def elementwise(self, op: str, x: torch.Tensor) -> torch.Tensor:
        """Compute an element-wise operation, keeping ``x``'s device and dtype.

        - ``"gelu"``: GELU (tanh approximation on the NPU);
        - ``"softmax"``: softmax over the last dimension;
        - ``"layer_norm"``: ``(x - mean) / sqrt(var + 1e-5)`` over the last
          dimension, without weight and bias.

        Offloading them is opt-in (``OffloadPolicy(elementwise=...)``): each
        call moves the tensor to the accelerator and back.
        """
        raise NotImplementedError(f"{type(self).__name__} has no element-wise ops")

    def weights_updated(self) -> None:  # noqa: B027 - optional hook, no-op by default
        """Called after every optimizer step.

        Backends that keep a copy of the weights on the accelerator (the real
        NPU does) must refresh or invalidate it here. This is step (1) of the
        training cycle: master fp32 weights -> bf16 copy on the NPU.
        """

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
