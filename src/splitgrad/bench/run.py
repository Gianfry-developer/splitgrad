"""One benchmark run: full training and test of a model on a dataset with one
hardware configuration, logged to MLflow.

    python -m splitgrad.bench.run --dataset cifar10 --model resnet18 --config npu+gpu --epochs 10

Logged to MLflow
----------------
- params: dataset, model, configuration, hyper-parameters, library versions,
  device names;
- metrics per epoch: train/test loss and accuracy, epoch and test time,
  samples/s, time per phase, share of matmul FLOPs on the NPU, NPU launches,
  weight-cache hits, compiled shapes, warnings, CPU/GPU/NPU utilisation,
  system power and energy (on battery);
- artifacts: the complete console log, every distinct warning with its
  count, offload statistics, shapes that failed on the NPU, environment
  details, and the traceback when the run fails.

A run that raises is ended with status FAILED and tags ``error_type`` /
``error_message``; a NaN loss stops the run as FAILED ("diverged").
"""

from __future__ import annotations

import argparse
import contextlib
import io
import math
import os
import platform
import sys
import tempfile
import threading
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from splitgrad.bench.configs import CONFIGS, REPO
from splitgrad.bench.datasets import DATASETS, MODEL_NAMES, build_model

DEFAULT_TRACKING_URI = "sqlite:///" + (REPO / "mlflow.db").as_posix()
DEFAULT_ARTIFACTS = (REPO / "mlartifacts").as_uri()
EXPERIMENT = "splitgrad-bench"


class _Tee(io.TextIOBase):
    """Writes to the original stream and to the run log."""

    def __init__(self, stream, log) -> None:
        self.stream, self.log = stream, log

    def write(self, text: str) -> int:
        self.stream.write(text)
        self.log.write(text)
        return len(text)

    def flush(self) -> None:
        self.stream.flush()
        self.log.flush()


class _WarningRecorder:
    """Counts every distinct warning (category + message) and keeps printing them."""

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self._original = warnings.showwarning

    def __enter__(self):
        warnings.simplefilter("default")

        def show(message, category, filename, lineno, file=None, line=None):
            key = f"{category.__name__}: {message}"
            if self.counts[key] == 0:
                self._original(message, category, filename, lineno, file, line)
            self.counts[key] += 1

        warnings.showwarning = show
        return self

    def __exit__(self, *exc) -> None:
        warnings.showwarning = self._original


def get_experiment_id(mlflow, name: str = EXPERIMENT) -> str:
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is not None:
        return experiment.experiment_id
    return mlflow.create_experiment(name, artifact_location=DEFAULT_ARTIFACTS)


def _environment_info(torch) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "torch_hip": getattr(torch.version, "hip", None),
        "torch_blas": next(
            (
                p.split("=")[1]
                for p in torch.__config__.show().replace(",", " ").split()
                if p.startswith("BLAS_INFO=")
            ),
            None,
        ),
        "cpu_threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    try:
        import splitgrad

        info["splitgrad"] = splitgrad.__version__
    except Exception:  # pragma: no cover
        pass
    try:
        from splitgrad.backends import NpuBackend

        info["npu_available"] = NpuBackend.is_available()
        if info["npu_available"]:
            from splitgrad.kernels.runtime import runtime

            info["npu"] = runtime().name
    except Exception as exc:  # pragma: no cover
        info["npu_error"] = repr(exc)
    info.update(_git_info())
    for module in ("torchvision", "numpy", "mlflow", "aie"):
        with contextlib.suppress(Exception):
            info[module] = __import__(module).__version__
    return info


def _make_loaders(spec, args, torch):
    from torch.utils.data import DataLoader, Subset

    train = spec.load(args.data_root, train=True)
    test = spec.load(args.data_root, train=False)
    if args.max_train_batches:  # smoke tests only: never used for real measurements
        train = Subset(train, range(min(len(train), args.max_train_batches * args.batch_size)))
        test = Subset(test, range(min(len(test), args.max_train_batches * args.batch_size)))
    common = dict(num_workers=args.workers, persistent_workers=args.workers > 0)
    generator = torch.Generator().manual_seed(args.seed)
    return (
        DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator, **common),
        DataLoader(test, batch_size=args.eval_batch_size, shuffle=False, **common),
    )


def _git_info() -> dict:
    """Commit of the code that produced a run, and whether it had local changes."""
    import subprocess

    def git(*cmd: str) -> str:
        return subprocess.run(
            ["git", *cmd], cwd=REPO, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()

    try:
        return {
            "git_commit": git("rev-parse", "HEAD"),
            "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except Exception:  # no git, or not a checkout
        return {}


def train_and_log(args, mlflow) -> None:
    import torch
    from torch import nn

    from splitgrad import OffloadPolicy, PipelinedSplitTrainer, SplitTrainer
    from splitgrad.backends import NpuBackend
    from splitgrad.monitor import ResourceMonitor

    cfg = CONFIGS[args.config]
    spec = DATASETS[args.dataset]
    torch.manual_seed(args.seed)

    env = _environment_info(torch)
    mlflow.log_dict(env, "environment.json")
    mlflow.log_params({f"env_{k}": str(v)[:250] for k, v in env.items()})

    if cfg.needs_npu and not env.get("npu_available"):
        raise RuntimeError(
            f"configuration {cfg.name!r} needs the NPU, not available in {sys.executable}"
        )
    if cfg.needs_gpu and not torch.cuda.is_available():
        raise RuntimeError(
            f"configuration {cfg.name!r} needs a GPU, not available in {sys.executable}"
        )

    train_loader, test_loader = _make_loaders(spec, args, torch)
    model = build_model(args.model, spec)
    n_params = sum(p.numel() for p in model.parameters())
    mlflow.log_param("num_parameters", n_params)

    if cfg.backend == "npu":
        npu_kwargs = {"conv_zero_copy": cfg.zero_copy}
        if cfg.min_flops is not None:
            npu_kwargs["min_flops"] = cfg.min_flops
        backend = NpuBackend(**npu_kwargs)
    elif cfg.backend == "none":
        backend = None  # native PyTorch baseline: nothing intercepted
    else:
        backend = cfg.backend
    policy = OffloadPolicy(elementwise=cfg.elementwise)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    correct = {"n": 0, "seen": 0}
    lock = threading.Lock()
    criterion = nn.CrossEntropyLoss()

    def loss_fn(outputs, targets):
        # Train accuracy is counted here, so it works for both trainers
        # (the pipelined one computes the loss in its forward thread).
        with lock:
            correct["n"] += (outputs.detach().argmax(1) == targets).sum().item()
            correct["seen"] += targets.numel()
        return criterion(outputs, targets)

    trainer_cls = PipelinedSplitTrainer if cfg.pipelined else SplitTrainer
    trainer = trainer_cls(
        model, optimizer, loss_fn, backend=backend, device=cfg.device, policy=policy
    )
    is_npu = isinstance(trainer.backend, NpuBackend)
    print(f"[run] {args.dataset}/{args.model} config={cfg.name} backend={trainer.backend} "
          f"device={trainer.device} params={n_params:,}", flush=True)  # fmt: skip

    monitor = ResourceMonitor().start()
    best_acc = 0.0
    run_start = time.time()
    train_time_total = 0.0
    cumulative = {"offloaded": Counter(), "fallback": Counter()}
    try:
        for epoch in range(args.epochs):
            trainer.timer.reset()
            trainer.stats.reset()
            correct.update(n=0, seen=0)
            launches0 = trainer.backend.launches if is_npu else 0
            hits0 = trainer.backend.weight_cache_hits if is_npu else 0

            # ---- train -----------------------------------------------------------
            t0 = time.time()
            losses = []
            if cfg.pipelined:
                losses = list(trainer.run(train_loader))
            else:
                for x, y in train_loader:
                    losses.append(trainer.step(x, y))
            if trainer.device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.time()
            train_time = t1 - t0
            train_time_total += train_time
            train_loss = sum(losses) / max(len(losses), 1)
            train_metrics = trainer.stats.summary()
            cumulative["offloaded"].update(trainer.stats.offloaded)
            cumulative["fallback"].update(trainer.stats.fallback)
            phases = trainer.timer.mean_ms()
            share = trainer.stats.offloaded_fraction

            # ---- test (forward with the same configuration) -------------------------
            test_loss_sum, test_correct, test_seen = 0.0, 0, 0
            for x, y in test_loader:
                out = trainer.predict(x)
                y = y.to(out.device)
                test_loss_sum += nn.functional.cross_entropy(out, y, reduction="sum").item()
                test_correct += (out.argmax(1) == y).sum().item()
                test_seen += y.numel()
            t2 = time.time()
            test_acc = test_correct / max(test_seen, 1)
            best_acc = max(best_acc, test_acc)
            scheduler.step()

            metrics = {
                "train_loss": train_loss,
                "train_acc": correct["n"] / max(correct["seen"], 1),
                "test_loss": test_loss_sum / max(test_seen, 1),
                "test_acc": test_acc,
                "best_test_acc": best_acc,
                "epoch_train_time_s": train_time,
                "epoch_test_time_s": t2 - t1,
                "train_samples_per_s": correct["seen"] / train_time if train_time else 0.0,
                # Share of intercepted forward matmul FLOPs computed by the backend;
                # only an NPU backend makes that "work done on the NPU".
                "backend_flops_share": share,
                "npu_flops_share": share if is_npu else 0.0,
                "lr": scheduler.get_last_lr()[0],
                **{f"phase_{k}_ms": v for k, v in phases.items()},
                **monitor.summary(t0, t1).as_metrics("train_"),
                **monitor.summary(t1, t2).as_metrics("test_"),
            }
            if is_npu:
                metrics.update(
                    npu_launches=trainer.backend.launches - launches0,
                    npu_weight_cache_hits=trainer.backend.weight_cache_hits - hits0,
                    npu_compiled_shapes=len(trainer.backend.compiled_shapes)
                    + len(trainer.backend.compiled_batched_shapes)
                    + len(trainer.backend.compiled_conv_shapes),
                    npu_failed_shapes=len(trainer.backend._failed),
                )
            metrics["warnings_total"] = sum(args._warnings.counts.values())
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=epoch)
            print(
                f"[run] epoch {epoch + 1}/{args.epochs} loss {train_loss:.4f} "
                f"train_acc {metrics['train_acc']:.4f} test_acc {test_acc:.4f} "
                f"time {train_time:.1f}s+{t2 - t1:.1f}s | {train_metrics}",
                flush=True,
            )
            if not math.isfinite(train_loss):
                raise FloatingPointError(
                    f"training diverged: loss {train_loss} at epoch {epoch + 1}"
                )
    finally:
        monitor.stop()
        mlflow.log_dict(
            {k: dict(v) for k, v in cumulative.items()} | {"monitor_errors": monitor.errors},
            "offload_stats.json",
        )
        if is_npu:
            mlflow.log_dict(
                {"failed_shapes": [list(s) for s in trainer.backend._failed]},
                "npu_failed_shapes.json",
            )
        mlflow.log_metrics(
            {
                "total_train_time_s": train_time_total,
                "total_time_s": time.time() - run_start,
                "final_best_test_acc": best_acc,
            }
        )

    if args.save_model:
        path = Path(tempfile.mkdtemp()) / "model_state_dict.pt"
        torch.save(trainer.model.state_dict(), path)
        mlflow.log_artifact(str(path))


def run_name(args) -> str:
    return f"{args.dataset}/{args.model}/{args.config}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--config", choices=CONFIGS, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--data-root", default=str(REPO / "data"))
    parser.add_argument(
        "--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    )
    parser.add_argument("--experiment", default=EXPERIMENT)
    parser.add_argument("--suite-id", default="manual")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument(
        "--max-train-batches", type=int, default=0, help="smoke tests only (tagged)"
    )
    args = parser.parse_args(argv)

    import mlflow

    mlflow.set_tracking_uri(args.tracking_uri)
    experiment_id = get_experiment_id(mlflow, args.experiment)
    cfg = CONFIGS[args.config]
    tags = {
        "suite_id": args.suite_id,
        "dataset": args.dataset,
        "model": args.model,
        "config": args.config,
        "smoke": str(bool(args.max_train_batches)),
    }
    log_dir = Path(tempfile.mkdtemp(prefix="splitgrad-run-"))
    log_path = log_dir / "run.log"
    status, exit_code = "FINISHED", 0
    active = mlflow.start_run(experiment_id=experiment_id, run_name=run_name(args), tags=tags)
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        print(f"[run] mlflow run id {active.info.run_id}", flush=True)
        mlflow.log_params(
            {
                "dataset": args.dataset,
                "model": args.model,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "optimizer": "AdamW+cosine",
                "seed": args.seed,
                "max_train_batches": args.max_train_batches,
                **cfg.as_params(),
            }
        )
        out, err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(out, log), _Tee(err, log)
        try:
            with _WarningRecorder() as recorder:
                args._warnings = recorder
                try:
                    train_and_log(args, mlflow)
                finally:
                    mlflow.log_dict(dict(recorder.counts.most_common()), "warnings.json")
                    mlflow.set_tag("warnings_distinct", len(recorder.counts))
        except BaseException as exc:
            status, exit_code = (
                ("KILLED", 130) if isinstance(exc, KeyboardInterrupt) else ("FAILED", 1)
            )
            text = traceback.format_exc()
            print(text, file=sys.stderr, flush=True)
            mlflow.set_tags(
                {
                    "error_type": type(exc).__name__,
                    "error_message": (str(exc).splitlines() or [""])[0][:500],
                }
            )
            mlflow.log_text(text, "error_traceback.txt")
        finally:
            sys.stdout, sys.stderr = out, err
            log.flush()
            mlflow.log_artifact(str(log_path))
            mlflow.end_run(status=status)
    print(f"[run] {run_name(args)} -> {status}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
