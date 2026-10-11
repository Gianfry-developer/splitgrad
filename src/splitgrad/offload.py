"""Route the forward-pass matrix multiplications of any PyTorch model to a backend.

How it works
------------
Every PyTorch layer that does real work ends up calling a handful of ATen
operators: ``mm``/``addmm`` (linear layers), ``bmm``/``baddbmm`` (attention),
``convolution`` (CNNs). :class:`OffloadMode` is a ``TorchDispatchMode``: it
sits *below* autograd, sees each of those calls and computes the result on the
backend (the NPU) instead of the backward device.

Because it sits below autograd, PyTorch still records the graph as usual, so
``loss.backward()`` - run *outside* the mode - computes gradients with the
standard formulas on the backward device (the GPU). This is the
"forward on NPU, backward on GPU" cycle, for any architecture, without
rewriting layers.

Element-wise operations (activations, normalisations, softmax) stay on the
backward device by default. GELU, softmax (last dimension) and LayerNorm can
be sent to the backend too, opt-in through ``OffloadPolicy(elementwise=...)``:
each such call moves the tensor to the accelerator and back, so measure first.
"""

from __future__ import annotations

import contextlib
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from splitgrad.backends import Backend, get_backend

aten = torch.ops.aten

_FLOAT_DTYPES = frozenset({torch.float32, torch.float16, torch.bfloat16})


@dataclass
class OffloadPolicy:
    """Decides which matrix multiplications are worth sending to the backend.

    Args:
        min_flops: smaller products stay on the backward device (moving tiny
            matrices to the NPU costs more than computing them).
        dtypes: only these input dtypes are offloaded.
        convolutions: offload convolutions (computed as im2col + matmul).
        elementwise: element-wise operations to offload too, any of
            ``"gelu"``, ``"softmax"``, ``"layer_norm"`` (default: none).
        min_elements: element-wise tensors smaller than this stay on the device.
    """

    min_flops: int = 0
    dtypes: frozenset[torch.dtype] = _FLOAT_DTYPES
    convolutions: bool = True
    elementwise: frozenset[str] = frozenset()
    min_elements: int = 0

    def __post_init__(self) -> None:
        self.elementwise = frozenset(self.elementwise)
        unknown = self.elementwise - {"gelu", "softmax", "layer_norm"}
        if unknown:
            raise ValueError(f"unknown element-wise ops: {sorted(unknown)}")


@dataclass
class OffloadStats:
    """What was offloaded and what fell back, per ATen operator."""

    offloaded: Counter[str] = field(default_factory=Counter)
    fallback: Counter[str] = field(default_factory=Counter)
    offloaded_flops: int = 0
    fallback_flops: int = 0

    def record(self, op: str, flops: int, offloaded: bool) -> None:
        if offloaded:
            self.offloaded[op] += 1
            self.offloaded_flops += flops
        else:
            self.fallback[op] += 1
            self.fallback_flops += flops

    @property
    def offloaded_fraction(self) -> float:
        """Share of the intercepted matmul FLOPs computed by the backend."""
        total = self.offloaded_flops + self.fallback_flops
        return self.offloaded_flops / total if total else 0.0

    def reset(self) -> None:
        self.offloaded.clear()
        self.fallback.clear()
        self.offloaded_flops = 0
        self.fallback_flops = 0

    def summary(self) -> str:
        return (
            f"offloaded {sum(self.offloaded.values())} ops "
            f"({self.offloaded_fraction:.1%} of matmul FLOPs), "
            f"fallback {sum(self.fallback.values())} ops; "
            f"by op: {dict(self.offloaded)}"
        )


Handler = Callable[["OffloadMode", Sequence, dict], torch.Tensor]
_HANDLERS: dict[object, Handler] = {}


def _handles(*ops: object) -> Callable[[Handler], Handler]:
    def register(fn: Handler) -> Handler:
        for op in ops:
            _HANDLERS[op] = fn
        return fn

    return register


class OffloadMode(TorchDispatchMode):
    """Context manager that sends forward matmuls to ``backend``.

    Use :func:`offload` instead of this class directly: it also forces the
    attention implementation that decomposes into plain matmuls.
    """

    def __init__(
        self,
        backend: str | Backend = "auto",
        policy: OffloadPolicy | None = None,
        stats: OffloadStats | None = None,
    ) -> None:
        super().__init__()
        self.backend = get_backend(backend)
        self.policy = policy or OffloadPolicy()
        self.stats = stats if stats is not None else OffloadStats()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        handler = _HANDLERS.get(func)
        if handler is None:
            return func(*args, **kwargs)
        # Inside __torch_dispatch__ this mode is disabled, so the PyTorch calls
        # made by the handlers (and by the sim backend) are not intercepted again.
        return handler(self, args, kwargs)

    # -- helpers used by the handlers ---------------------------------------

    def _eligible(self, a: torch.Tensor, b: torch.Tensor, flops: int) -> bool:
        p = self.policy
        return (
            a.dtype in p.dtypes
            and b.dtype == a.dtype
            and a.device == b.device
            and flops >= p.min_flops
            and self.backend.supports(a, b)
        )

    def _elementwise_eligible(self, op: str, x: torch.Tensor) -> bool:
        p = self.policy
        if op not in p.elementwise:
            return False
        eligible = (
            x.dtype in p.dtypes
            and x.numel() >= p.min_elements
            and self.backend.supports_elementwise(op, x)
        )
        self.stats.record(op, 0, eligible)
        return eligible

    def _matmul(self, op: str, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """``a @ b`` for 2-D or batched 3-D operands, on the backend if eligible."""
        flops = 2 * a.shape[-2] * a.shape[-1] * b.shape[-1]
        if a.dim() == 3:
            flops *= a.shape[0]
        offloaded = self._eligible(a, b, flops)
        self.stats.record(op, flops, offloaded)
        if offloaded:
            return self.backend.matmul(a, b)
        return torch.matmul(a, b)


@contextlib.contextmanager
def offload(
    backend: str | Backend = "auto",
    policy: OffloadPolicy | None = None,
    stats: OffloadStats | None = None,
) -> Iterator[OffloadMode]:
    """Run the enclosed forward pass with its matmuls on ``backend``.

    Example::

        with splitgrad.offload("sim") as mode:
            loss = loss_fn(model(x), y)
        loss.backward()          # outside: gradients on the model's device
        print(mode.stats.summary())
    """
    mode = OffloadMode(backend, policy, stats)
    with contextlib.ExitStack() as stack:
        # Fused attention kernels (flash / memory-efficient) bypass bmm; the
        # "math" implementation decomposes attention into bmm + softmax.
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            stack.enter_context(sdpa_kernel(SDPBackend.MATH))
        except ImportError:  # pragma: no cover - very old PyTorch
            pass
        # nn.TransformerEncoderLayer / MultiheadAttention have a fused "fast
        # path" in eval mode without grad (inference) that runs the whole layer
        # as one kernel; turn it off so its matmuls are offloaded too.
        mha = getattr(torch.backends, "mha", None)
        if mha is not None and mha.get_fastpath_enabled():
            mha.set_fastpath_enabled(False)
            stack.callback(mha.set_fastpath_enabled, True)
        stack.enter_context(mode)
        yield mode


# -- operator handlers ---------------------------------------------------------


@_handles(aten.mm.default)
def _mm(mode: OffloadMode, args: Sequence, kwargs: dict) -> torch.Tensor:
    a, b = args
    return mode._matmul("mm", a, b)


@_handles(aten.addmm.default)
def _addmm(mode: OffloadMode, args: Sequence, kwargs: dict) -> torch.Tensor:
    # beta * input + alpha * (m1 @ m2); used by nn.Linear with bias.
    bias, m1, m2 = args
    beta = kwargs.get("beta", 1)
    alpha = kwargs.get("alpha", 1)
    out = mode._matmul("addmm", m1, m2)
    if alpha != 1:
        out = out * alpha
    if beta != 0:
        out = out + (bias if beta == 1 else bias * beta)
    return out


@_handles(aten.bmm.default)
def _bmm(mode: OffloadMode, args: Sequence, kwargs: dict) -> torch.Tensor:
    a, b = args
    return mode._matmul("bmm", a, b)


@_handles(aten.baddbmm.default)
def _baddbmm(mode: OffloadMode, args: Sequence, kwargs: dict) -> torch.Tensor:
    bias, b1, b2 = args
    beta = kwargs.get("beta", 1)
    alpha = kwargs.get("alpha", 1)
    out = mode._matmul("baddbmm", b1, b2)
    if alpha != 1:
        out = out * alpha
    if beta != 0:
        out = out + (bias if beta == 1 else bias * beta)
    return out


@_handles(aten.convolution.default)
def _convolution(mode: OffloadMode, args: Sequence, kwargs: dict) -> torch.Tensor:
    x, weight, bias, stride, padding, dilation, transposed, _output_padding, groups = args
    if transposed or x.dim() not in (3, 4) or not mode.policy.convolutions:
        return aten.convolution.default(*args)

    # 1-D convolutions are 2-D convolutions with height 1.
    one_d = x.dim() == 3
    if one_d:
        x, weight = x.unsqueeze(2), weight.unsqueeze(2)
        stride, padding, dilation = (1, stride[0]), (0, padding[0]), (1, dilation[0])

    n, _, h, w = x.shape
    out_ch, in_ch_per_group, kh, kw = weight.shape
    out_h = (h + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    out_w = (w + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
    length = out_h * out_w
    patch = in_ch_per_group * kh * kw
    out_per_group = out_ch // groups

    # Decide before building im2col: a convolution the backend will not take
    # runs as PyTorch's native kernel (cuDNN / MIOpen / oneDNN), far faster
    # than im2col + matmul on the same device.
    flops = 2 * out_per_group * patch * n * length
    probe_a = torch.empty((out_per_group, patch), dtype=weight.dtype, device="meta")
    probe_b = torch.empty((patch, n * length), dtype=x.dtype, device="meta")
    if not mode._eligible(probe_a, probe_b, flops):
        mode.stats.record("convolution", flops * groups, offloaded=False)
        return aten.convolution.default(*args)

    if groups == 1:
        # The backend may have a dedicated data path (e.g. the NPU's streamed im2col).
        out = mode.backend.conv2d(x, weight, tuple(stride), tuple(padding), tuple(dilation))
        if out is not None:
            mode.stats.record("convolution", flops, offloaded=True)
            if bias is not None:
                out = out + bias.view(1, -1, 1, 1)
            return (out.squeeze(2) if one_d else out).contiguous()

    # im2col: every receptive field becomes a column -> (N, C*kh*kw, L).
    cols = F.unfold(x, (kh, kw), dilation=dilation, padding=padding, stride=stride)
    cols = cols.view(n, groups, patch, length)
    w_mat = weight.reshape(groups, out_per_group, patch)

    outs = []
    for g in range(groups):
        # (O_g, patch) @ (patch, N*L): one big matmul per group.
        cols_g = cols[:, g].permute(1, 0, 2).reshape(patch, n * length)
        out_g = mode._matmul("convolution", w_mat[g], cols_g)
        outs.append(out_g.view(out_per_group, n, length).permute(1, 0, 2))
    out = torch.cat(outs, dim=1) if groups > 1 else outs[0]
    out = out.reshape(n, out_ch, out_h, out_w)
    if bias is not None:
        out = out + bias.view(1, -1, 1, 1)
    if one_d:
        out = out.squeeze(2)
    return out.contiguous()


@_handles(aten.gelu.default)
def _gelu(mode: OffloadMode, args: Sequence, kwargs: dict) -> torch.Tensor:
    x = args[0]
    if mode._elementwise_eligible("gelu", x):
        # The NPU kernel is the tanh approximation; the backward keeps PyTorch's
        # formula for the requested variant (difference well below bf16 error).
        return mode.backend.elementwise("gelu", x)
    return aten.gelu.default(*args, **kwargs)


@_handles(aten._softmax.default)
def _softmax(mode: OffloadMode, args: Sequence, kwargs: dict) -> torch.Tensor:
    x, dim, half_to_float = args
    if (
        dim % x.dim() == x.dim() - 1
        and not half_to_float
        and mode._elementwise_eligible("softmax", x)
    ):
        return mode.backend.elementwise("softmax", x)  # backward uses this output
    return aten._softmax.default(*args, **kwargs)


@_handles(aten.native_layer_norm.default)
def _layer_norm(mode: OffloadMode, args: Sequence, kwargs: dict):
    x, normalized_shape, weight, bias, eps = args
    n = len(normalized_shape)
    cols = 1
    for size in normalized_shape:
        cols *= size
    if abs(eps - 1e-5) > 1e-12 or not mode._elementwise_eligible("layer_norm", x.reshape(-1, cols)):
        return aten.native_layer_norm.default(*args, **kwargs)
    normalized = mode.backend.elementwise("layer_norm", x.reshape(-1, cols)).reshape(x.shape)
    # The backward needs mean and 1/std: two cheap reductions on the device.
    dims = list(range(x.dim() - n, x.dim()))
    mean = x.mean(dim=dims, keepdim=True)
    rstd = torch.rsqrt(x.var(dim=dims, unbiased=False, keepdim=True) + eps)
    out = normalized
    if weight is not None:
        out = out * weight
    if bias is not None:
        out = out + bias
    return out, mean, rstd


if hasattr(aten, "_safe_softmax"):

    @_handles(aten._safe_softmax.default)
    def _safe_softmax(mode: OffloadMode, args: Sequence, kwargs: dict) -> torch.Tensor:
        # Used by attention: like softmax, but rows that are entirely -inf
        # (fully masked) give 0 instead of NaN.
        x, dim = args[0], args[1]
        dtype = args[2] if len(args) > 2 else kwargs.get("dtype")
        if (
            dim % x.dim() == x.dim() - 1
            and (dtype is None or dtype == x.dtype)
            and mode._elementwise_eligible("softmax", x)
        ):
            out = mode.backend.elementwise("softmax", x)
            fully_masked = torch.isneginf(x).all(dim=-1, keepdim=True)
            return out.masked_fill(fully_masked, 0.0)
        return aten._safe_softmax.default(*args, **kwargs)
