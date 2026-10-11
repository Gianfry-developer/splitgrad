# 0007 — Pipelined training with one-step-stale weights and weight stashing

**Status:** accepted (2026-10-08)

## Context
A sequential step costs forward + backward. NPU and GPU are independent
devices: a probe running NPU matmuls in one thread and a GPU forward+backward
in another hid ~27% of the combined time (the GIL is released while waiting on
the NPU and the GPU).

## Decision
`PipelinedSplitTrainer.run(batches)` runs the forward of batch k+1 in a worker
thread while the main thread runs backward + optimizer for batch k. The forward
uses the weights from before update k (one step stale). The main thread takes a
detached snapshot of the parameters before each update; the worker runs
`torch.func.functional_call` on the snapshot; gradients computed on the
snapshot are copied to the real parameters before `optimizer.step()`
("weight stashing", as in PipeDream).

## Consequences
- No tensor is shared mutably between threads; the update rule is exactly
  `w_{k+1} = w_k - lr * grad_k(w_{k-1})` (tested against a manual reference).
- `functional_call` swaps tensors into the module while it runs, so the main
  thread must never call `model.named_parameters()` during a run: the real
  parameters are captured once before the worker starts. (Doing otherwise
  caused a flaky race, found by repeated test runs.)
- Extra memory: one copy of the parameters. Extra time: one GPU copy of the
  parameters per step.
- Measured gain on the reference laptop: LSTM 18.3 -> 13.9 ms/step; no gain for
  the large MLP, because NPU and GPU slow each other down (see 0006).
