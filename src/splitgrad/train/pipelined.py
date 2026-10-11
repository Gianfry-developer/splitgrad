"""Pipelined training: the forward of batch k+1 overlaps the backward of batch k.

The NPU and the GPU are separate devices, so they can work at the same time:
while the backward device runs backward + optimizer for batch ``k``, a worker
thread runs the forward of batch ``k+1`` (its matmuls on the NPU).

Batch ``k+1`` therefore sees the weights *before* the update of step ``k``:
weights are one step stale. To keep the two threads from touching the same
tensors, each forward runs on a **snapshot** of the parameters
(``torch.func.functional_call``) taken by the main thread before it updates
them ("weight stashing", as in PipeDream). Gradients computed on the snapshot
are copied onto the real parameters before ``optimizer.step()``.

Measured on a Ryzen AI 7 350 (large MLP, NPU forward + Radeon 860M backward):
NPU work overlapped with GPU work hides ~27% of the combined time.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import torch
from torch.func import functional_call

from splitgrad.train.trainer import SplitTrainer, _to_device


class PipelinedSplitTrainer(SplitTrainer):
    """``SplitTrainer`` whose forward passes overlap the previous backward pass.

    Use :meth:`run` instead of :meth:`SplitTrainer.step`::

        trainer = PipelinedSplitTrainer(model, optimizer, loss_fn, backend="npu", device="cuda")
        for loss in trainer.run(loader):      # loader yields (inputs, targets)
            ...

    Trade-off: weights used by each forward are one optimizer step old. This
    is usually harmless for SGD-like training but can need a slightly lower
    learning rate; compare with ``SplitTrainer`` on your model.
    """

    def _capture_model_state(self) -> None:
        """Record the real parameters and buffers once, before any forward thread runs.

        ``functional_call`` temporarily swaps the snapshot tensors *into the
        module* while the forward thread runs; calling ``named_parameters()``
        from the main thread at that moment could return the worker's
        snapshot instead of the real parameter. These lists are taken while no
        forward is running and are the only view of the model the main thread uses.
        """
        self._params = list(self.model.named_parameters())
        self._buffers = list(self.model.named_buffers())

    def _snapshot(self) -> dict[str, torch.Tensor]:
        """Detached copies of the parameters (plus the live buffers)."""
        snap = {
            name: p.detach().clone().requires_grad_(p.requires_grad) for name, p in self._params
        }
        snap.update(self._buffers)
        return snap

    def _forward(self, batch: tuple[Any, Any], snap: dict[str, torch.Tensor]):
        inputs, targets = batch
        inputs = _to_device(inputs, self.device)
        targets = _to_device(targets, self.device)
        with self.timer.phase("forward"), self._offload():
            if isinstance(inputs, dict):
                outputs = functional_call(self.model, snap, args=(), kwargs=inputs)
            else:
                args = tuple(inputs) if isinstance(inputs, (list, tuple)) else (inputs,)
                outputs = functional_call(self.model, snap, args)
        with self.timer.phase("loss"):
            loss = self.loss_fn(outputs, targets)
        return loss, snap

    def _backward_and_step(self, loss: torch.Tensor, snap: dict[str, torch.Tensor]) -> float:
        with self.timer.phase("backward"):
            loss.backward()
        with self.timer.phase("optimizer"):
            for name, p in self._params:
                grad = snap[name].grad
                p.grad = None if grad is None else grad.to(p.dtype)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        with self.timer.phase("weight_sync"):
            self._weights_updated()
        return float(loss.detach())

    def run(self, batches: Iterable[tuple[Any, Any]]) -> Iterator[float]:
        """Train on ``batches`` (pairs ``(inputs, targets)``); yields each loss in order."""
        self.model.train()
        self._capture_model_state()
        iterator = iter(batches)
        first = next(iterator, None)
        if first is None:
            return
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="splitgrad-fwd") as pool:
            pending: Future = pool.submit(self._forward, first, self._snapshot())
            for batch in iterator:
                loss, snap = pending.result()
                # Snapshot now, before this step updates the weights: the next
                # forward runs on these (one-step-stale) values in parallel.
                pending = pool.submit(self._forward, batch, self._snapshot())
                yield self._backward_and_step(loss, snap)
            loss, snap = pending.result()
            yield self._backward_and_step(loss, snap)
