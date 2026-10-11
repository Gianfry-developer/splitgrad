# 0010 — Dedicated NPU convolution path with GPU zero-copy

**Status:** accepted (2026-10-11)

## Context
The full benchmark (ADR 0009) showed ResNet-18 training 3.5x slower with the
NPU forward than on the GPU alone. Profiling one forward (CIFAR, batch 128,
196 NPU launches) gave 1032 ms against 103 ms native, of which only 255 ms
were NPU compute: the rest was the data path — fp32 im2col built on the GPU,
converted to bf16 block by block, copied to pageable host memory, copied again
into the XRT buffer, results copied back through the CPU. The NPU was busy
12-15% of the time.

Measured alternatives for one 576x4096 bf16 block: the conversion itself runs
near memory bandwidth on the GPU (0.16 ms); the copy to pageable memory plus
numpy copy cost 0.42 ms; a copy into the XRT buffer registered as pinned
memory 0.17-0.38 ms; a GPU kernel writing straight into the XRT buffer mapped
into the GPU address space (`hipHostRegister(..., Mapped)`) 0.145 ms, with the
layout change done in the same kernel.

Native AIE convolution kernels in MLIR-AIE are int8 and shape-specific; a
general bf16 3x3 kernel is a larger project.

## Decision
- `Backend.conv2d` (optional; `None` = generic im2col + `matmul`). The NPU
  backend implements it with `splitgrad.kernels.conv.NpuConv2d`.
- bf16 before im2col; column blocks are whole images (or slices of one large
  image), so each block is a single strided copy and the output is written in
  NCHW order directly.
- Zero-copy on PyTorch ROCm (`splitgrad.kernels.device_map`): the XRT buffers
  are mapped into the GPU; elsewhere the same code copies through host memory.
- Double buffering: two buffer sets per kernel, asynchronous launches
  (`XrtRuntime.start/finish`).
- Tile sizes chosen from the output channels (16x64x64 up to 64, 32x32x64 up
  to 128, 64x32x64 above; measured 1.4-1.6x the default on ResNet shapes) and
  the reduction split into equal parts (fewer compiled shapes).
- After `hipHostRegister`, one throw-away launch per buffer set: the first
  launch after registration was measured to read part of the old buffer
  content (about 1% wrong outputs, whoever wrote the inputs); every later
  launch is correct.

## Consequences
- ResNet-18 forward (inference, batch 128): 1032 ms -> 274 ms.
- Grouped and transposed convolutions keep the generic path.
- The warm-up launch is an empirical workaround for a driver behaviour on
  Windows (XRT 2.21, HIP 7); tests cover fresh buffers on every shape.
