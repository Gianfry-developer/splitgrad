"""The training loop that implements the forward-on-NPU / backward-on-GPU cycle."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import nn

from splitgrad.backends import Backend, get_backend
from splitgrad.device import resolve_device
from splitgrad.nn import convert
from splitgrad.offload import OffloadPolicy, OffloadStats, offload
from splitgrad.profiling import PhaseTimer

Batch = torch.Tensor | Sequence[torch.Tensor] | Mapping[str, torch.Tensor]


def _to_device(batch: Any, device: torch.device) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, Mapping):
        return {k: _to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(_to_device(v, device) for v in batch)
    return batch


def _call(model: nn.Module, inputs: Batch) -> Any:
    if isinstance(inputs, Mapping):
        return model(**inputs)
    if isinstance(inputs, (list, tuple)):
        return model(*inputs)
    return model(inputs)


class SplitTrainer:
    """One training step = forward on the backend, backward + update on the device.

    The cycle (see docs/precision.md):

    1. master weights (fp32) live on ``device``; the backend gets a bf16 copy;
    2. forward: every matmul runs on the backend (the NPU);
    3. loss and backward run on ``device`` with PyTorch's autograd;
    4. ``optimizer.step()`` updates the fp32 master weights;
    5. the backend is told the weights changed, and the cycle restarts.

    Args:
        model: any ``nn.Module``; recurrent layers are converted automatically.
        optimizer: built on ``model.parameters()`` (before or after conversion).
        loss_fn: ``loss_fn(outputs, targets) -> scalar tensor``.
        backend: ``"auto"``, ``"npu"``, ``"sim"``, ``"reference"``, ``"cpu"`` or a
            :class:`Backend`. ``None`` = plain PyTorch, nothing intercepted and no
            layer converted: the native baseline to compare against.
        device: backward device (``"auto"``, ``"cpu"``, ``"cuda"``, ``"directml"``...).
        policy: which matmuls to offload.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: Callable[[Any, Any], torch.Tensor],
        *,
        backend: str | Backend | None = "auto",
        device: str | torch.device = "auto",
        policy: OffloadPolicy | None = None,
    ) -> None:
        self.device = resolve_device(device)
        self.model = (model if backend is None else convert(model)).to(self.device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.backend = None if backend is None else get_backend(backend)
        self.policy = policy or OffloadPolicy()
        self.stats = OffloadStats()
        self.timer = PhaseTimer(self.device)

    def _offload(self):
        """The forward-pass context: interception, or nothing for the native baseline."""
        if self.backend is None:
            return contextlib.nullcontext()
        return offload(self.backend, self.policy, self.stats)

    def _weights_updated(self) -> None:
        if self.backend is not None:
            self.backend.weights_updated()

    def step(self, inputs: Batch, targets: Any) -> float:
        """Run one training step and return the loss value."""
        self.model.train()
        inputs = _to_device(inputs, self.device)
        targets = _to_device(targets, self.device)
        self.optimizer.zero_grad(set_to_none=True)

        with self.timer.phase("forward"), self._offload():
            outputs = _call(self.model, inputs)
        with self.timer.phase("loss"):
            loss = self.loss_fn(outputs, targets)
        with self.timer.phase("backward"):
            loss.backward()
        with self.timer.phase("optimizer"):
            self.optimizer.step()
        with self.timer.phase("weight_sync"):
            self._weights_updated()
        return float(loss.detach())

    @torch.no_grad()
    def predict(self, inputs: Batch) -> Any:
        """Inference with the forward pass on the backend."""
        self.model.eval()
        with self._offload():
            return _call(self.model, _to_device(inputs, self.device))
