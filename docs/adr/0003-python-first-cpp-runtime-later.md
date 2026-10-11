# 0003 — Pure Python package first, C++ runtime later

**Status:** accepted (2026-10-07)

## Context
The NPU runtime needs C++ (XRT) and a compiler toolchain (Visual Studio,
CMake, IRON) that is not installed yet, and the NPU driver must be updated
(XRT 2.19 → ≥ 2.21). The framework logic (interception, trainer, precision)
does not depend on it.

## Decision
Ship `splitgrad` as a pure Python package (setuptools) with the `sim` and
`reference` backends. Add `csrc/` (C++ XRT runtime, nanobind) and switch the
build backend to scikit-build-core when the NPU backend is implemented, with a
CMake option to build without XRT so CI keeps working.

## Consequences
- Development and CI work today on any machine.
- The build-backend switch is a one-time change to `pyproject.toml`.
