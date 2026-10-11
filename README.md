# splitgrad

*by Gianfranco Semeraro*

📘 **Full guide (Italian): [docs/it/README.md](docs/it/README.md)** — installation from
scratch, how to train any new network, how to extend splitgrad.

Heterogeneous training on top of PyTorch: **forward pass on the AMD Ryzen AI
NPU, backward pass and weight update on the GPU** (or CPU).

> **Status: early development / research.** The forward pass runs on a real
> Ryzen AI NPU (XDNA 2) through an IRON bf16 matmul kernel (`npu` backend), or on
> any machine with a software emulation of the NPU numerics (`sim` backend).
> Roadmap: [`docs/it/TIMELINE.md`](docs/it/TIMELINE.md).

## The idea

```
master weights (fp32, GPU) ──cast──► bf16 copy on the NPU
                                        │ forward: every matmul on the NPU
                                        ▼
loss + backward + optimizer (fp32, GPU) ◄── activations
```

The NPU computes in bf16; gradients and master weights stay in fp32, so small
weight updates are never lost. Details: [`docs/precision.md`](docs/precision.md).

## Works with any architecture

splitgrad intercepts the matrix multiplications below autograd
(`TorchDispatchMode`), so no layer has to be rewritten:

| Family | How | Status |
|---|---|---|
| MLP (`nn.Linear`) | `mm` / `addmm` | ✅ |
| CNN (`nn.Conv1d/2d`) | im2col + matmul | ✅ |
| Attention / Transformers | `bmm` / `baddbmm`, SDPA forced to the math path | ✅ |
| RNN / LSTM / GRU | fused kernels replaced by `DecomposedRNN` (same parameters) | ✅ |

## Quick start

```bash
pip install -e ".[dev,examples]"
python examples/train_mnist.py --model lstm --backend sim
```

```python
import splitgrad

trainer = splitgrad.SplitTrainer(model, optimizer, loss_fn, backend="sim", device="cpu")
for x, y in loader:
    loss = trainer.step(x, y)  # forward on the backend, backward on the device
print(trainer.stats.summary())  # which matmuls were offloaded
print(trainer.timer.mean_ms())  # time per phase
```

Overlap the forward of the next batch with the backward of the current one
(one-step-stale weights, PipeDream-style weight stashing):

```python
trainer = splitgrad.PipelinedSplitTrainer(model, optimizer, loss_fn, backend="npu", device="cuda")
for loss in trainer.run(loader):
    ...
```

Benchmark suite on public datasets (MNIST, Fashion-MNIST, CIFAR-10/100; full
training and test; CPU / GPU / NPU / mixed configurations), logged to MLflow:

```powershell
.venv\Scripts\python.exe -m splitgrad.bench.suite --suite standard
.venv\Scripts\python.exe -m splitgrad.bench.report --suite-id standard
```

To start a new network, copy [`examples/template.py`](examples/template.py)
and edit its three marked sections (model, data, loss).

Backends: `npu` (real NPU; needs the IRON environment, see
[`docs/it/setup-windows.md`](docs/it/setup-windows.md)), `sim` (bf16 emulation),
`reference` (exact fp32). `backend="auto"` picks `npu` when available.
Backward devices: anything PyTorch supports — `cuda` (NVIDIA, AMD ROCm; the
Radeon 860M works on Windows with AMD's `gfx1152` ROCm build of PyTorch),
`xpu`, `mps`, `cpu`.

Measured results (accuracy and speed of every backend/device combination):
[`docs/precision.md`](docs/precision.md). Short version: NPU training matches
fp32 accuracy; on the reference laptop the Radeon 860M is still the fastest
single device for training, while the NPU speeds up the forward pass over the
CPU and, for large matmuls, over the GPU.

## Development

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -e ".[dev,examples]"
scripts\check-local.ps1          # ruff + pytest, same as CI
```

Documentation: [architecture](docs/architecture.md) ·
[precision](docs/precision.md) · [decisions](docs/adr/) ·
[development plan (Italian)](docs/it/PIANO_SVILUPPO.md).

## Disclaimer and license

Independent project, not affiliated with or endorsed by AMD. AMD, Ryzen and
XDNA are trademarks of their respective owners.

Copyright 2026 Gianfranco Semeraro. Licensed under the
[Apache License 2.0](LICENSE): free to use, modify and redistribute, also
commercially, provided the [NOTICE](NOTICE) file is kept and the work is credited
as **"splitgrad by Gianfranco Semeraro"**. Citation metadata: [CITATION.cff](CITATION.cff).
