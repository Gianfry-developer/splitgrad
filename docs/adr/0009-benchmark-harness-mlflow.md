# 0009 — Benchmark harness on public datasets, logged to MLflow

**Status:** accepted (2026-10-08)

## Context
Synthetic or shortened benchmarks hide the questions that matter: does a
configuration reach the same accuracy on a real dataset over full training,
how long does an epoch take, where is the work done, what fails. Results and
errors must be kept and comparable over time.

## Decision
- `splitgrad.bench`: MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100 (full train and
  test splits every epoch), reference models plus torchvision's ResNet-18, and
  ten hardware configurations (CPU, GPU, CPU+GPU, NPU+CPU, NPU+GPU, pipelined,
  "all matmuls on the NPU", element-wise on the NPU, bf16 emulation).
- Each configuration runs in the Python environment with the best PyTorch
  build for it: the ROCm build has a generic CPU BLAS (~16x slower than MKL),
  so CPU-heavy configurations use MKL builds (`.venv`, `ironenv-cpu`) and the
  CPU-forward + GPU-backward configuration computes its matmuls with NumPy
  (OpenBLAS).
- Every run is a separate process (crash isolation, fresh device state),
  logged to MLflow (SQLite store `mlflow.db`, artifacts in `mlartifacts/`):
  params, per-epoch metrics, full console log, warnings with counts, offload
  statistics, failed NPU shapes, environment, traceback. Hard crashes and
  timeouts are recorded as FAILED by the suite runner. Suites are resumable.
- Device utilisation comes from Windows' `GPU Engine` counters (the NPU is
  the compute-only adapter) and WMI; system power only on battery (no power
  sensor is exposed for the NPU or on AC).
- The CPU and GPU baselines are **plain PyTorch** (`SplitTrainer(backend=None)`:
  nothing intercepted, no layer converted). A first version ran them through
  the interception (`reference` backend): convolutions became im2col
  matmuls and ResNet-18 on the GPU was far slower than native MIOpen. Those
  runs are kept, re-tagged `gpu-intercepted` / `cpu-intercepted`, and measure
  the framework's own overhead.

## Consequences
- Long: the standard suite takes many hours; it can be stopped and resumed.
- Power and energy need a battery run; utilisation is always available.
- Smoke runs (`--max-train-batches`) are tagged and excluded from reports.
