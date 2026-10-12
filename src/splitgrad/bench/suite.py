"""Run many benchmark runs, each in its own process and Python environment.

    python -m splitgrad.bench.suite --suite standard            # everything (hours)
    python -m splitgrad.bench.suite --suite quick               # 1 epoch, MNIST, every config
    python -m splitgrad.bench.suite --suite standard --configs gpu npu+gpu --datasets cifar10

- Every run is a separate process started in the environment its
  configuration needs (``configs.ENVIRONMENTS``): a crash cannot take the
  suite down, and each run gets a fresh NPU/GPU state.
- Resumable: runs already FINISHED for the same ``--suite-id`` are skipped.
- A run killed by a hard crash (no chance to log to MLflow) or by
  ``--timeout`` is still recorded as FAILED, with the tail of its console
  output as an artifact.
- Console output of every run also goes to ``benchmarks/results/suite-<id>.log``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from splitgrad.bench.configs import CONFIGS, REPO, environments
from splitgrad.bench.run import DEFAULT_TRACKING_URI, EXPERIMENT, get_experiment_id


@dataclass(frozen=True)
class Job:
    dataset: str
    model: str
    config: str
    epochs: int
    batch_size: int = 128

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.model}/{self.config}"


_STANDARD_WORKLOADS = [
    # (dataset, model, epochs) - full train and test sets every epoch
    ("mnist", "mlp", 5),
    ("mnist", "cnn", 5),
    ("mnist", "lstm", 5),
    ("mnist", "transformer", 5),
    ("fashion_mnist", "cnn", 10),
    ("fashion_mnist", "transformer_gelu", 10),
    ("cifar10", "cnn", 15),
    ("cifar10", "transformer_gelu", 15),
    ("cifar10", "resnet18", 15),
    ("cifar100", "resnet18", 15),
]
# The element-wise configuration only differs from npu-all+gpu on models that
# have GELU / softmax / LayerNorm, i.e. the transformers.
_ELTWISE_MODELS = {"transformer", "transformer_gelu"}
# Slowest last: the "all matmuls on the NPU" configurations.
_CONFIG_ORDER = [
    "gpu", "sim+gpu", "npu+gpu", "npu+gpu-pipelined", "cpu+gpu", "cpu", "npu+cpu",
    "npu-all+gpu", "npu-all+gpu+eltwise", "npu-all+cpu",
]  # fmt: skip
# Opt-in (--configs ...): measure splitgrad's interception overhead without the NPU.
_OPTIONAL_CONFIGS = ("gpu-intercepted", "cpu-intercepted", "npu+gpu-nozc")


def build_jobs(suite: str, datasets=None, models=None, configs=None, epochs=None) -> list[Job]:
    if suite == "quick":
        workloads = [("mnist", "mlp", 1), ("mnist", "cnn", 1), ("mnist", "transformer", 1)]
    elif suite == "standard":
        workloads = _STANDARD_WORKLOADS
    else:
        raise ValueError(f"unknown suite {suite!r}")
    jobs = []
    for config in configs or _CONFIG_ORDER:
        for dataset, model, n_epochs in workloads:
            if (datasets and dataset not in datasets) or (models and model not in models):
                continue
            if config == "npu-all+gpu+eltwise" and model not in _ELTWISE_MODELS:
                continue
            jobs.append(Job(dataset, model, config, epochs or n_epochs))
    # configurations in order (slowest last), cheap workloads first within each
    config_rank = {c: i for i, c in enumerate(_CONFIG_ORDER)}
    workload_rank = {(d, m): i for i, (d, m, _) in enumerate(workloads)}
    return sorted(
        jobs, key=lambda j: (config_rank.get(j.config, 99), workload_rank[(j.dataset, j.model)])
    )


def command(job: Job, suite_id: str, tracking_uri: str, extra: list[str]) -> list[str]:
    cfg = CONFIGS[job.config]
    env = environments()[cfg.environment]
    run_args = [
        "-m", "splitgrad.bench.run",
        "--dataset", job.dataset, "--model", job.model, "--config", job.config,
        "--epochs", str(job.epochs), "--batch-size", str(job.batch_size),
        "--suite-id", suite_id, "--tracking-uri", tracking_uri, *extra,
    ]  # fmt: skip
    if "python" in env:
        return [env["python"], *run_args]
    quoted = " ".join(f"'{a}'" for a in run_args)
    script = (
        f"$ErrorActionPreference='Stop'; . '{env['activate']}'; python {quoted}; exit $LASTEXITCODE"
    )
    return ["powershell", "-NoProfile", "-NonInteractive", "-Command", script]


def _finished(client, experiment_id: str, suite_id: str, job: Job) -> bool:
    runs = client.search_runs(
        [experiment_id],
        filter_string=(
            f"tags.suite_id = '{suite_id}' and tags.dataset = '{job.dataset}' and "
            f"tags.model = '{job.model}' and tags.config = '{job.config}' and "
            f"params.epochs = '{job.epochs}' and attributes.status = 'FINISHED'"
        ),
        max_results=1,
    )
    return bool(runs)


def _record_crash(client, experiment_id, suite_id, job, started_ms, reason, code, tail) -> None:
    """Make sure a crashed / timed-out run is visible in MLflow as FAILED."""
    runs = client.search_runs(
        [experiment_id],
        filter_string=(
            f"tags.suite_id = '{suite_id}' and tags.dataset = '{job.dataset}' and "
            f"tags.model = '{job.model}' and tags.config = '{job.config}' and "
            f"attributes.start_time >= {started_ms}"
        ),
        max_results=1,
    )
    if runs and runs[0].info.status in ("FAILED", "KILLED") and reason != "Timeout":
        return  # the run logged its own failure
    if runs:
        run_id = runs[0].info.run_id
    else:
        run = client.create_run(
            experiment_id,
            run_name=job.key,
            tags={
                "suite_id": suite_id,
                "dataset": job.dataset,
                "model": job.model,
                "config": job.config,
                "smoke": "False",
            },
        )
        run_id = run.info.run_id
        client.log_param(run_id, "epochs", job.epochs)
        client.log_param(run_id, "config", job.config)
    client.set_tag(run_id, "error_type", reason)
    client.set_tag(run_id, "error_message", f"process ended with exit code {code}")
    client.log_text(run_id, "".join(tail), "process_output_tail.txt")
    client.set_terminated(run_id, status="FAILED")


def _close_stale_runs(client, experiment_id: str, suite_id: str) -> int:
    """Mark runs left RUNNING by an interrupted suite as KILLED (with the reason)."""
    stale = client.search_runs(
        [experiment_id],
        filter_string=f"tags.suite_id = '{suite_id}' and attributes.status = 'RUNNING'",
        max_results=1000,
    )
    for run in stale:
        client.set_tag(run.info.run_id, "error_type", "Interrupted")
        client.set_tag(
            run.info.run_id, "error_message", "suite runner stopped before this run ended"
        )
        client.set_terminated(run.info.run_id, status="KILLED")
    return len(stale)


def _kill_tree(proc: subprocess.Popen) -> None:
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()


def run_job(job, suite_id, tracking_uri, extra, timeout_s, log_file) -> tuple[int, str, list[str]]:
    """Run one job in a subprocess; returns (exit code, failure reason or "", output tail)."""
    cmd = command(job, suite_id, tracking_uri, extra)
    tail: deque[str] = deque(maxlen=400)
    proc = subprocess.Popen(
        cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONUNBUFFERED": "1", "MLFLOW_DISABLE_AGENT_HINT": "1"},
    )  # fmt: skip
    timed_out = threading.Event()
    timer = threading.Timer(timeout_s, lambda: (timed_out.set(), _kill_tree(proc)))
    timer.start()
    assert proc.stdout is not None
    for line in proc.stdout:
        tail.append(line)
        sys.stdout.write(f"  | {line}")
        sys.stdout.flush()
        log_file.write(line)
    code = proc.wait()
    timer.cancel()
    log_file.flush()
    reason = (
        "Timeout" if timed_out.is_set() else ("ProcessCrash" if code not in (0, 1, 130) else "")
    )
    return code, reason, list(tail)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", choices=("quick", "standard"), default="standard")
    parser.add_argument("--suite-id", default=None, help="default: the suite name")
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--configs", nargs="*", choices=CONFIGS)
    parser.add_argument("--epochs", type=int, default=None, help="override every workload")
    parser.add_argument("--timeout-hours", type=float, default=4.0)
    parser.add_argument(
        "--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    )
    parser.add_argument(
        "--rerun-configs",
        nargs="*",
        default=[],
        choices=CONFIGS,
        help="run these configurations again even if already finished (after a code change)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("extra", nargs=argparse.REMAINDER, help="after '--': passed to every run")
    args = parser.parse_args(argv)
    suite_id = args.suite_id or args.suite
    extra = [a for a in args.extra if a != "--"]

    jobs = build_jobs(args.suite, args.datasets, args.models, args.configs, args.epochs)
    print(f"[suite] {suite_id}: {len(jobs)} runs", flush=True)
    if args.dry_run:
        for job in jobs:
            print(
                " ",
                job.key,
                f"epochs={job.epochs}",
                " ".join(command(job, suite_id, args.tracking_uri, extra)),
            )
        return 0

    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(args.tracking_uri)
    experiment_id = get_experiment_id(mlflow, EXPERIMENT)
    client = MlflowClient(args.tracking_uri)
    # One suite per suite id runs at a time: anything still RUNNING was interrupted.
    closed = _close_stale_runs(client, experiment_id, suite_id)
    if closed:
        print(f"[suite] marked {closed} interrupted run(s) as KILLED", flush=True)
    results_dir = REPO / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    with (results_dir / f"suite-{suite_id}.log").open("a", encoding="utf-8") as log_file:
        for i, job in enumerate(jobs, 1):
            if job.config not in args.rerun_configs and _finished(
                client, experiment_id, suite_id, job
            ):
                print(f"[suite] ({i}/{len(jobs)}) {job.key}: already finished, skipped", flush=True)
                summary.append((job.key, "skipped"))
                continue
            print(f"[suite] ({i}/{len(jobs)}) {job.key} epochs={job.epochs} ...", flush=True)
            log_file.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {job.key} =====\n")
            started_ms = int(time.time() * 1000) - 1000
            t0 = time.time()
            code, reason, tail = run_job(
                job, suite_id, args.tracking_uri, extra, args.timeout_hours * 3600, log_file
            )
            if code != 0:
                _record_crash(
                    client,
                    experiment_id,
                    suite_id,
                    job,
                    started_ms,
                    reason or "RunFailed",
                    code,
                    tail,
                )
            status = "ok" if code == 0 else f"FAILED ({reason or 'error'}, exit {code})"
            print(f"[suite] {job.key}: {status} in {time.time() - t0:.0f}s", flush=True)
            summary.append((job.key, status))

    print("\n[suite] summary:")
    for key, status in summary:
        print(f"  {status:40s} {key}")
    from splitgrad.bench.report import main as report_main

    report_main(["--suite-id", suite_id, "--tracking-uri", args.tracking_uri])
    return 0


if __name__ == "__main__":
    sys.exit(main())
