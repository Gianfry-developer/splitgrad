# Architecture

## Layers

```
user code (any PyTorch model)
   │  SplitTrainer / offload()
   ▼
src/splitgrad/
├── train/       SplitTrainer: the 5-phase step (forward, loss, backward, optimizer, weight_sync)
│                PipelinedSplitTrainer: forward k+1 in a worker thread during backward k
├── offload.py   OffloadMode (TorchDispatchMode): routes forward matmuls to a backend
├── nn/          convert(): replaces fused RNN/LSTM/GRU with DecomposedRNN
├── backends/    Backend interface: matmul(a, b) + weights_updated()
│   ├── npu        real NPU: kernels/matmul.py (IRON design + XRT buffers)
│   ├── sim        bf16-input / fp32-accumulate emulation
│   └── reference  exact PyTorch matmul
├── kernels/     NpuMatmul: IRON compiles the vendored whole-array matmul per padded
│   │            shape; pyxrt loads and launches it directly (LRU of 16 kernels,
│   │            mapped buffers, weight cache, block splitting, lock, atexit teardown)
│   └── _vendor/   unmodified IRON designs (Apache-2.0 WITH LLVM-exception)
├── precision.py bf16 helpers and error metrics
├── device.py    backward-device selection (cuda, xpu, mps, directml, cpu)
├── profiling.py per-phase timers
└── models.py    reference MLP / CNN / LSTM / Transformer
```

The C++ runtime planned at first was dropped: a direct `pyxrt` launch costs
~0.13 ms, which is driver latency a C++ layer could not remove (ADR 0005).

## Why intercept at the dispatch level

`OffloadMode` is a `TorchDispatchMode`, which runs **below autograd**:

1. autograd records the graph normally while the forward runs;
2. the ATen ops that carry the FLOPs (`mm`, `addmm`, `bmm`, `baddbmm`,
   `convolution`) are computed by the backend instead of the device;
3. `loss.backward()` runs **outside** the mode, so gradients are computed by
   PyTorch's standard derivative formulas on the backward device.

This gives "forward on NPU, backward on GPU" for every architecture without
writing a custom autograd function per layer. Two cases need help:

- **Fused attention** (flash / memory-efficient SDPA) hides its matmuls:
  `offload()` forces the *math* SDPA backend, which decomposes into `bmm`.
- **Fused recurrent kernels** (cuDNN / MIOpen / oneDNN LSTM) hide theirs:
  `convert()` swaps them for `DecomposedRNN`, which shares the same parameters.

Element-wise ops (activations, norms, softmax, loss) stay on the backward device.

## Data flow of one step

| Phase | Where | Precision |
|---|---|---|
| weight copy to the NPU | backend (`weights_updated`) | fp32 → bf16 |
| forward matmuls | backend | bf16 inputs, fp32 accumulation |
| forward element-wise ops | backward device | fp32 |
| loss, backward | backward device | fp32 |
| optimizer step | backward device | fp32 master weights |

## Pipelined step

```
main thread   : [backward k-1 + optimizer]      [backward k + optimizer]     ...
worker thread :        [forward k+1 on snapshot of w_{k-1}]  [forward k+2 ...]
NPU           :        ######                                ######
```

The worker runs `torch.func.functional_call` on a parameter snapshot taken by
the main thread before each update, so the threads never share a mutable
tensor; gradients are copied from the snapshot to the real parameters before
`optimizer.step()` (ADR 0007).

## Adding a backend

Subclass `Backend`, implement `matmul(a, b)` for `(M,K)@(K,N)` and
`(B,M,K)@(B,K,N)`, optionally `supports()` and `weights_updated()`, and
register it in `backends/__init__.py`. The test-suite pattern in
`tests/test_backends.py` compares a backend against `reference`.
