# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `OffloadMode` / `offload()`: route forward matmuls (`mm`, `addmm`, `bmm`,
  `baddbmm`, `convolution` via im2col) of any PyTorch model to a backend.
- Backends: `npu` (real XDNA 2 NPU: IRON whole-array bf16 matmul with fp32
  accumulation, per-shape compile cache, zero padding, block splitting for
  large matrices, CPU fallback on compile errors), `sim` (bf16 NPU emulation),
  `reference` (exact).
- NPU runtime launching kernels directly through `pyxrt` (~0.13 ms per call
  instead of ~0.7 ms through IRON's runtime), host-mapped buffers, LRU of at
  most 16 loaded kernels, ordered XRT teardown at exit, thread-safe.
- Weight cache: a right-hand matrix already on the NPU is not uploaded again
  (detected through PyTorch's version counter); `Backend.weights_updated()`.
- bf16 rounding on the tensor's own device before copying to the NPU.
- Default `min_flops` set to the measured NPU/CPU break-even (5e8 FLOPs).
- `PipelinedSplitTrainer`: forward of batch k+1 overlapped with backward of
  batch k, one-step-stale weights with weight stashing.
- Backward on AMD GPUs through the ROCm build of PyTorch (Radeon 860M tested).
- `splitgrad.models`: reference MLP, CNN, LSTM and Transformer.
- `examples/template.py`: starting point for new networks.
- Benchmarks: `benchmarks/train_speed.py`, `benchmarks/matmul_crossover.py`.
- NPU hardware test suite (`pytest -m npu`).
- Italian user guide `docs/it/README.md`; ADRs 0005-0009.
- `batched_matmul` NPU design (derived from mlir-aie `whole_array`): a batch of
  products in one launch; `bmm`/`baddbmm` (attention) use it.
- Element-wise NPU kernels (GELU, softmax, LayerNorm) behind
  `OffloadPolicy(elementwise=...)`, including attention's `_safe_softmax`.
- Generic XRT runtime (`kernels/runtime.py`) shared by every kernel wrapper.
- `CpuBackend` (`backend="cpu"`): forward matmuls on the CPU with NumPy.
- `splitgrad.monitor.ResourceMonitor`: CPU/GPU/NPU utilisation (Windows GPU
  Engine counters + WMI) and system power/energy on battery.
- `splitgrad.bench`: MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100 with full
  training and test, ten hardware configurations, each run in its own process
  and environment, everything logged to MLflow (errors, crashes and timeouts
  included), resumable suites, Markdown/CSV reports.
- `splitgrad.models`: any channel count / image size; torchvision ResNet-18
  with the CIFAR stem.
- `NOTICE` and `CITATION.cff`: attribution to Gianfranco Semeraro.
- `DecomposedRNN` and `convert()`: RNN/LSTM/GRU without fused kernels.
- `SplitTrainer`: forward on the backend, backward and optimizer on any
  PyTorch device, per-phase timing and offload statistics.
- MNIST example for MLP, CNN, LSTM and Transformer.

### Fixed
- Race between `functional_call` in the forward thread and `named_parameters()`
  in the main thread of the pipelined trainer.
- Concurrent use of the NPU kernel cache from two threads.
- `nn.TransformerEncoderLayer`'s fused inference fast path bypassed the
  offload; `offload()` now disables it while active.
- CPU utilisation read through WMI: performance-counter names are localised.
- A convolution not sent to the backend now runs as PyTorch's native kernel
  instead of im2col + matmul on the same device (much faster for CNNs).
- Benchmark baselines `cpu` / `gpu` are plain PyTorch (`SplitTrainer(backend=None)`);
  the previous intercepted measurements are kept as `cpu-intercepted` /
  `gpu-intercepted`. New suite option `--rerun-configs`.
- `bench.report`: epochs completed and seconds/epoch from the per-epoch history,
  so runs stopped by a timeout are reported too.
- Full benchmark report (Italian): `docs/it/REPORT_BENCHMARK.md`.
- Dedicated NPU convolution path (`Backend.conv2d`, `kernels/conv.py`, ADR 0010):
  bf16 before im2col, image-aligned column blocks, double buffering, tile sizes
  per channel count, and GPU zero-copy into the NPU buffers on PyTorch ROCm
  (`kernels/device_map.py`). ResNet-18 forward 1032 ms -> 274 ms.
- `XrtRuntime`: extra buffer sets per kernel, asynchronous `start` / `finish`.
