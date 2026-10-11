"""Where does the NPU beat the CPU? Times one matmul on both over a grid of shapes.

Run inside the IRON environment:
    python benchmarks/matmul_crossover.py

Results go to benchmarks/results/matmul_crossover.csv.

Columns: M, K, N, FLOPs, CPU time, NPU time with the weights already on the NPU
(inference, recurrent steps), NPU time uploading the weights too (first call
after an optimizer step), and the speed-ups.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch

from splitgrad.backends import NpuBackend


def median_ms(fn, repeats: int) -> float:
    fn()  # warm-up (compilation, kernel load)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/matmul_crossover.csv"))
    args = parser.parse_args()

    npu = NpuBackend(min_flops=0)
    rows = []
    for M in (64, 256, 1024, 2048):
        for K in (64, 256, 1024):
            for N in (64, 256, 1024):
                a, w = torch.randn(M, K), torch.randn(K, N)
                cpu = median_ms(lambda a=a, w=w: a @ w, args.repeats)
                cached = median_ms(lambda a=a, w=w: npu.matmul(a, w), args.repeats)

                def uncached(a=a, w=w):
                    npu.weights_updated()
                    npu.matmul(a, w)

                fresh = median_ms(uncached, args.repeats)
                flops = 2 * M * K * N
                rows.append(
                    {
                        "M": M, "K": K, "N": N, "flops": flops,
                        "cpu_ms": round(cpu, 4),
                        "npu_cached_ms": round(cached, 4),
                        "npu_upload_ms": round(fresh, 4),
                        "speedup_cached": round(cpu / cached, 3),
                        "speedup_upload": round(cpu / fresh, 3),
                    }
                )  # fmt: skip
                print(
                    f"{M:5d}x{K:5d}x{N:5d}  {flops / 1e6:9.1f} MFLOP  cpu {cpu:7.3f} ms  "
                    f"npu {cached:7.3f} ms (upload {fresh:7.3f})  x{cpu / cached:5.2f}",
                    flush=True,
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    winners = sorted(r["flops"] for r in rows if r["speedup_cached"] > 1)
    losers = sorted(r["flops"] for r in rows if r["speedup_cached"] <= 1)
    print(f"\nwrote {args.out}")
    print(f"smallest product where the NPU wins: {winners[0] / 1e6 if winners else None} MFLOP")
    print(f"largest product where the CPU wins:  {losers[-1] / 1e6 if losers else None} MFLOP")


if __name__ == "__main__":
    main()
