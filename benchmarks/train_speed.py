"""Training speed of every backend/device combination, on synthetic data.

Run inside the IRON environment (with the ROCm build of PyTorch for the GPU):
    python benchmarks/train_speed.py
    python benchmarks/train_speed.py --models mlp_large --steps 30

Results go to benchmarks/results/train_speed.csv. Each row: model, configuration,
milliseconds per training step (median), time per phase, and the share of
matmul FLOPs that ran on the NPU.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from splitgrad import PipelinedSplitTrainer, SplitTrainer
from splitgrad.backends import NpuBackend
from splitgrad.models import MODELS, mlp

#: name -> (model constructor, batch size). ``mlp_large`` has matmuls well
#: above the NPU break-even point; the others are the MNIST-sized references.
WORKLOADS = {
    "mlp": (MODELS["mlp"], 64),
    "cnn": (MODELS["cnn"], 64),
    "lstm": (MODELS["lstm"], 64),
    "transformer": (MODELS["transformer"], 64),
    "mlp_large": (lambda: mlp(hidden=4096, depth=3), 1024),
}


def configurations() -> list[tuple[str, str, str, int | None, bool]]:
    """(label, backend, device, min_flops, pipelined) for what this machine supports."""
    configs = [("cpu only", "reference", "cpu", None, False)]
    gpu = torch.cuda.is_available()
    if gpu:
        configs.append(("gpu only", "reference", "cuda", None, False))
    if NpuBackend.is_available():
        configs += [
            ("npu fwd (break-even) + cpu", "npu", "cpu", None, False),
            ("npu fwd (all matmuls) + cpu", "npu", "cpu", 0, False),
        ]
        if gpu:
            configs += [
                ("npu fwd (break-even) + gpu", "npu", "cuda", None, False),
                ("npu fwd (all matmuls) + gpu", "npu", "cuda", 0, False),
                ("npu fwd (break-even) + gpu, pipelined", "npu", "cuda", None, True),
            ]
    return configs


def measure(name: str, backend, device: str, steps: int, pipelined: bool = False) -> dict:
    build, batch = WORKLOADS[name]
    torch.manual_seed(0)
    model = build()
    trainer_cls = PipelinedSplitTrainer if pipelined else SplitTrainer
    trainer = trainer_cls(
        model,
        torch.optim.Adam(model.parameters(), lr=1e-3),
        nn.CrossEntropyLoss(),
        backend=backend,
        device=device,
    )
    x, y = torch.randn(batch, 1, 28, 28), torch.randint(0, 10, (batch,))
    if pipelined:
        # A pipeline has no per-step boundary: time a whole run and divide.
        list(trainer.run([(x, y)] * 3))  # warm-up (compilation, kernel loading)
        trainer.timer.reset()
        trainer.stats.reset()
        start = time.perf_counter()
        list(trainer.run([(x, y)] * steps))
        ms_per_step = (time.perf_counter() - start) * 1e3 / steps
    else:
        for _ in range(3):  # warm-up: NPU compilation and kernel loading happen here
            trainer.step(x, y)
        trainer.timer.reset()
        trainer.stats.reset()
        times = []
        for _ in range(steps):
            start = time.perf_counter()
            trainer.step(x, y)
            times.append((time.perf_counter() - start) * 1e3)
        ms_per_step = statistics.median(times)
    phases = trainer.timer.mean_ms()
    return {
        "ms_per_step": round(ms_per_step, 2),
        **{f"{k}_ms": round(v, 2) for k, v in phases.items()},
        "npu_flops_share": round(trainer.stats.offloaded_fraction, 3)
        if isinstance(trainer.backend, NpuBackend)
        else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument(
        "--only", nargs="*", help="run only configurations whose label contains one of these"
    )
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/train_speed.csv"))
    args = parser.parse_args()

    rows = []
    for name in args.models:
        for label, backend_name, device, min_flops, pipelined in configurations():
            if args.only and not any(o in label for o in args.only):
                continue
            backend = (
                NpuBackend(min_flops=min_flops)
                if backend_name == "npu" and min_flops is not None
                else backend_name
            )
            result = measure(name, backend, device, args.steps, pipelined)
            rows.append({"model": name, "config": label, **result})
            print(
                f"{name:12s} {label:38s} {result['ms_per_step']:9.2f} ms/step  "
                f"(npu share {result['npu_flops_share']:.0%})",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("model", "config"), k))
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
