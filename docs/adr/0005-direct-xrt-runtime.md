# 0005 — Launch NPU kernels with pyxrt directly, not through IRON's runtime or C++

**Status:** accepted (2026-10-08); supersedes the C++/nanobind runtime planned in 0003

## Context
Profiling one NPU matmul call (128x800x256) showed: Python-side tensor
preparation ~0.03 ms, IRON's generic launch path ~0.7 ms (it re-validates
metadata and allocates a fresh instruction buffer on every call), a direct
`pyxrt` launch + wait ~0.13 ms. The ~0.13 ms is driver/firmware latency that a
C++ runtime could not remove.

## Decision
Use IRON only to compile designs (`design.compile()`, disk-cached). Load the
xclbin and instruction stream with `pyxrt` once per padded shape, keep the
instruction and data buffers (host-mapped with `bo.map()`), and launch with
`kernel(3, insts, n, a, b, c).wait()`. No C++ extension for now.

## Consequences
- 5x lower fixed cost per call; the package stays pure Python.
- splitgrad owns XRT object lifetimes: an `atexit` hook releases buffers,
  kernels and contexts in order (out-of-order teardown crashes the process),
  an LRU keeps at most 16 kernels loaded (the NPU accepts ~30 contexts per
  process), and a lock makes the runtime safe to use from several threads.
- If the IRON kernel ABI changes (argument order, opcode 3), `matmul.py` must
  follow; the hardware tests catch it.
