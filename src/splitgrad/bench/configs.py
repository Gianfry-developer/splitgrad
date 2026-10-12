"""Hardware configurations compared by the benchmark, and where each one runs.

A configuration says who computes the forward matmuls (``backend``), who runs
loss + backward + optimizer (``device``), and with which options. Each one
runs in the Python environment that gives it the best PyTorch build:

- ``ironenv``     IRON + PyTorch ROCm (GPU). NPU and GPU, but slow CPU BLAS.
- ``ironenv-cpu`` IRON + PyTorch CPU (MKL). NPU and a fast CPU, no GPU.
- ``venv``        project ``.venv``, PyTorch CPU (MKL). CPU only.

Paths are this machine's defaults; override them with a JSON file named by
the ``SPLITGRAD_BENCH_ENVS`` environment variable, e.g.
``{"ironenv": {"activate": "D:/iron/iron_env.ps1"}, "venv": {"python": "..."}}``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

ENVIRONMENTS: dict[str, dict[str, str]] = {
    "ironenv": {"activate": r"C:\dev\mlir-aie\iron_env.ps1"},
    "ironenv-cpu": {"activate": r"C:\dev\mlir-aie\iron_env_cpu.ps1"},
    "venv": {"python": str(REPO / ".venv" / "Scripts" / "python.exe")},
}


def environments() -> dict[str, dict[str, str]]:
    envs = {k: dict(v) for k, v in ENVIRONMENTS.items()}
    override = os.environ.get("SPLITGRAD_BENCH_ENVS")
    if override:
        for name, values in json.loads(Path(override).read_text(encoding="utf-8")).items():
            envs.setdefault(name, {}).update(values)
    return envs


@dataclass(frozen=True)
class HardwareConfig:
    name: str
    description: str
    backend: str  # "none" (plain PyTorch), "reference", "npu", "cpu", "sim"
    device: str  # "cpu" or "cuda"
    environment: str
    min_flops: int | None = None  # npu only; None = backend default (break-even)
    pipelined: bool = False
    elementwise: frozenset[str] = field(default_factory=frozenset)
    zero_copy: bool = True  # npu + GPU: NPU buffers mapped into the GPU (convolutions)

    @property
    def needs_npu(self) -> bool:
        return self.backend == "npu"

    @property
    def needs_gpu(self) -> bool:
        return self.device == "cuda"

    def as_params(self) -> dict[str, str]:
        return {
            "config": self.name,
            "backend": self.backend,
            "device": self.device,
            "environment": self.environment,
            "min_flops": "default" if self.min_flops is None else str(self.min_flops),
            "pipelined": str(self.pipelined),
            "elementwise": ",".join(sorted(self.elementwise)) or "none",
            "zero_copy": str(self.zero_copy),
        }


_ELTWISE = frozenset({"gelu", "softmax", "layer_norm"})

CONFIGS: dict[str, HardwareConfig] = {
    c.name: c
    for c in (
        HardwareConfig(
            "cpu", "plain PyTorch on the CPU (MKL), nothing intercepted", "none", "cpu", "venv"
        ),
        HardwareConfig(
            "gpu", "plain PyTorch on the GPU, nothing intercepted", "none", "cuda", "ironenv"
        ),
        HardwareConfig(
            "cpu-intercepted", "CPU, with splitgrad's interception (im2col convolutions, "
            "math attention, decomposed RNNs): measures the framework's own overhead",
            "reference", "cpu", "venv",
        ),
        HardwareConfig(
            "gpu-intercepted", "GPU, with splitgrad's interception: framework overhead",
            "reference", "cuda", "ironenv",
        ),
        HardwareConfig(
            "cpu+gpu", "forward matmuls on the CPU (NumPy/OpenBLAS), backward on the GPU",
            "cpu", "cuda", "ironenv",
        ),
        HardwareConfig(
            "npu+cpu", "forward matmuls above break-even on the NPU, backward on the CPU",
            "npu", "cpu", "ironenv-cpu",
        ),
        HardwareConfig(
            "npu-all+cpu", "every forward matmul on the NPU, backward on the CPU",
            "npu", "cpu", "ironenv-cpu", min_flops=0,
        ),
        HardwareConfig(
            "npu+gpu", "forward matmuls above break-even on the NPU, backward on the GPU",
            "npu", "cuda", "ironenv",
        ),
        HardwareConfig(
            "npu-all+gpu", "every forward matmul on the NPU, backward on the GPU",
            "npu", "cuda", "ironenv", min_flops=0,
        ),
        HardwareConfig(
            "npu-all+gpu+eltwise", "every forward matmul plus GELU/softmax/LayerNorm on the NPU",
            "npu", "cuda", "ironenv", min_flops=0, elementwise=_ELTWISE,
        ),
        HardwareConfig(
            "npu+gpu-pipelined", "npu+gpu with forward k+1 overlapped with backward k",
            "npu", "cuda", "ironenv", pipelined=True,
        ),
        HardwareConfig(
            "npu+gpu-nozc", "npu+gpu with NPU buffers copied through host memory instead "
            "of mapped into the GPU (ablation of the zero-copy convolution path)",
            "npu", "cuda", "ironenv", zero_copy=False,
        ),
        HardwareConfig(
            "sim+gpu", "NPU numerics emulated on the GPU (bf16 inputs), to separate "
            "precision effects from hardware effects",
            "sim", "cuda", "ironenv",
        ),
    )
}  # fmt: skip
