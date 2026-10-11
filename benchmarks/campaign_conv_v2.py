"""Re-run every experiment affected by the NPU convolution path (ADR 0010).

    python benchmarks/campaign_conv_v2.py F1            # one phase
    python benchmarks/campaign_conv_v2.py F2 F3 F4 F5   # several, in order

Each phase is a call to ``splitgrad.bench.suite`` (resumable: an interrupted
phase continues where it stopped). Results go to MLflow under separate suite
ids, so the runs of the original ``standard`` suite stay as the measurement
of the generic data path.

Phases
------
F1  check: ResNet-18 / CIFAR-10, one full epoch, npu+gpu and npu+cpu
F2  core: ResNet-18 x {CIFAR-10, CIFAR-100} x {npu+gpu, npu+cpu}, plus the
    gpu and cpu baselines on CIFAR-10 in the same campaign
F3  completion: ResNet-18 x 2 datasets x {npu+gpu-pipelined, npu-all+gpu,
    npu-all+cpu}, and the small CNNs in npu-all+gpu / npu-all+cpu
F4  seeds 1 and 2: ResNet-18 / CIFAR-10, gpu and npu+gpu
F5  ablation: npu+gpu vs npu+gpu-nozc, 2 epochs x 100 batches (second epoch
    is the steady state)
F6  energy (on battery!): gpu, npu+gpu, cpu, npu+cpu, 2 epochs x 100 batches
"""

from __future__ import annotations

import subprocess
import sys
import time

SUITE = [sys.executable, "-m", "splitgrad.bench.suite", "--suite", "standard"]
LONG = ["--timeout-hours", "5"]
SHORT_RUN = ["--epochs", "2", "--timeout-hours", "1", "--", "--max-train-batches", "100"]

PHASES: dict[str, list[list[str]]] = {
    "F1": [
        ["--suite-id", "conv-v2-check", "--datasets", "cifar10", "--models", "resnet18",
         "--configs", "npu+gpu", "npu+cpu", "--epochs", "1", *LONG],
    ],
    "F2": [
        ["--suite-id", "conv-v2", "--datasets", "cifar10", "cifar100", "--models", "resnet18",
         "--configs", "npu+gpu", "npu+cpu", *LONG],
        ["--suite-id", "conv-v2", "--datasets", "cifar10", "--models", "resnet18",
         "--configs", "gpu", "cpu", *LONG],
    ],
    "F3": [
        ["--suite-id", "conv-v2", "--datasets", "cifar10", "cifar100", "--models", "resnet18",
         "--configs", "npu+gpu-pipelined", "npu-all+gpu", "npu-all+cpu", *LONG],
        ["--suite-id", "conv-v2", "--models", "cnn",
         "--configs", "npu-all+gpu", "npu-all+cpu", *LONG],
    ],
    "F4": [
        ["--suite-id", f"conv-v2-seed{seed}", "--datasets", "cifar10", "--models", "resnet18",
         "--configs", "gpu", "npu+gpu", *LONG, "--", "--seed", str(seed)]
        for seed in (1, 2)
    ],
    "F5": [
        ["--suite-id", "conv-v2-ablation", "--datasets", "cifar10", "--models", "resnet18",
         "--configs", "npu+gpu", "npu+gpu-nozc", *SHORT_RUN],
    ],
    "F6": [
        ["--suite-id", "conv-v2-energy", "--datasets", "cifar10", "--models", "resnet18",
         "--configs", "gpu", "npu+gpu", "cpu", "npu+cpu", *SHORT_RUN],
    ],
}  # fmt: skip


def main(argv: list[str]) -> int:
    phases = argv or ["F1"]
    unknown = [p for p in phases if p not in PHASES]
    if unknown:
        print(f"unknown phases {unknown}; choose from {list(PHASES)}")
        return 2
    for phase in phases:
        for args in PHASES[phase]:
            start = time.time()
            print(f"[campaign] {phase} start: {' '.join(args)}", flush=True)
            code = subprocess.call([*SUITE, *args])
            print(f"[campaign] {phase} exit {code} after {(time.time() - start) / 3600:.2f} h",
                  flush=True)  # fmt: skip
    print("[campaign] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
