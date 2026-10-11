"""Tables from the MLflow store: accuracy, speed, device usage, errors, warnings.

    python -m splitgrad.bench.report --suite-id standard

Writes ``benchmarks/results/report-<suite>.md`` and ``.csv``. The same data can
be explored interactively with the MLflow UI:

    mlflow ui --backend-store-uri sqlite:///<repo>/mlflow.db
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from splitgrad.bench.configs import REPO
from splitgrad.bench.run import DEFAULT_TRACKING_URI, EXPERIMENT

COLUMNS = [
    ("dataset", "dataset"),
    ("model", "model"),
    ("config", "config"),
    ("status", "status"),
    ("epochs", "epochs"),
    ("epochs_done", "epochs done"),
    ("test_acc", "final test acc"),
    ("best_test_acc", "best test acc"),
    ("s_per_epoch", "train s/epoch"),
    ("train_samples_per_s", "samples/s"),
    ("npu_flops_share", "NPU FLOP share"),
    ("train_npu_mean", "NPU util %"),
    ("train_gpu_mean", "GPU util %"),
    ("train_cpu_mean", "CPU util %"),
    ("train_energy_j", "energy J/epoch"),
    ("warnings", "warnings"),
    ("error", "error"),
]


def _fmt(value) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        if 0 < abs(value) < 1.0001 and value != int(value):
            return f"{value:.4f}"
        return f"{value:,.1f}"
    return str(value)


def collect(client, experiment_id: str, suite_id: str | None) -> list[dict]:
    filter_string = "tags.smoke = 'False'"
    if suite_id:
        filter_string += f" and tags.suite_id = '{suite_id}'"
    runs = client.search_runs([experiment_id], filter_string=filter_string, max_results=5000)
    latest: dict[tuple, object] = {}
    for run in sorted(runs, key=lambda r: r.info.start_time):
        t = run.data.tags
        latest[(t.get("dataset"), t.get("model"), t.get("config"))] = run  # newest wins
    rows = []
    for (dataset, model, config), run in latest.items():
        m, p, t = run.data.metrics, run.data.params, run.data.tags
        epochs = int(p.get("epochs", 0) or 0)
        # Per-epoch history: also covers runs killed by a timeout, which never
        # logged their totals.
        history = client.get_metric_history(run.info.run_id, "epoch_train_time_s")
        epoch_times = [x.value for x in history]
        rows.append(
            {
                "run_id": run.info.run_id,
                "dataset": dataset,
                "model": model,
                "config": config,
                "status": run.info.status,
                "epochs": epochs,
                "epochs_done": len(epoch_times),
                "test_acc": m.get("test_acc"),
                "best_test_acc": m.get("best_test_acc"),
                "s_per_epoch": sum(epoch_times) / len(epoch_times) if epoch_times else None,
                "train_samples_per_s": m.get("train_samples_per_s"),
                "npu_flops_share": m.get("npu_flops_share"),
                "train_npu_mean": m.get("train_npu_mean"),
                "train_gpu_mean": m.get("train_gpu_mean"),
                "train_cpu_mean": m.get("train_cpu_mean"),
                "train_energy_j": m.get("train_energy_j"),
                "warnings": int(m["warnings_total"]) if "warnings_total" in m else None,
                "error": f"{t.get('error_type', '')}: {t.get('error_message', '')}"
                if "error_type" in t
                else "",
            }
        )
    return sorted(rows, key=lambda r: (r["dataset"], r["model"], r["config"]))


def _warnings(client, rows) -> Counter:
    total: Counter = Counter()
    with tempfile.TemporaryDirectory() as tmp:
        for row in rows:
            try:
                path = client.download_artifacts(row["run_id"], "warnings.json", tmp)
                counts = json.loads(Path(path).read_text(encoding="utf-8"))
            except Exception:
                continue
            for message, count in counts.items():
                total[(message[:300], row["config"])] += count
    return total


def render(rows, warnings_counter, suite_id) -> str:
    out = [f"# splitgrad benchmark report — suite `{suite_id or 'all'}`", ""]
    out.append(
        "Full train and test sets every epoch. Columns: final and best test accuracy, "
        "training seconds per epoch, training throughput, share of forward matmul FLOPs "
        "computed on the NPU, mean utilisation during training, energy per epoch (only "
        "when running on battery)."
    )
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["model"])].append(row)
    for (dataset, model), group in groups.items():
        out += ["", f"## {dataset} / {model}", ""]
        header = [title for key, title in COLUMNS[2:]]
        out.append("| " + " | ".join(header) + " |")
        out.append("|" + "---|" * len(header))
        for row in group:
            out.append("| " + " | ".join(_fmt(row[key]) for key, _ in COLUMNS[2:]) + " |")
    failures = [r for r in rows if r["status"] != "FINISHED"]
    out += ["", "## Failures", ""]
    if not failures:
        out.append("None.")
    errors = Counter(r["error"] or "(no error recorded)" for r in failures)
    for error, count in errors.most_common():
        configs = sorted(
            {
                f"{r['dataset']}/{r['model']}/{r['config']}"
                for r in failures
                if (r["error"] or "(no error recorded)") == error
            }
        )
        out.append(f"- **{count}x** `{error}` — {', '.join(configs)}")
    out += ["", "## Most frequent warnings", ""]
    if not warnings_counter:
        out.append("None.")
    for (message, config), count in warnings_counter.most_common(20):
        out.append(f"- {count}x [{config}] `{message}`")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite-id", default=None)
    parser.add_argument(
        "--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    )
    parser.add_argument("--out-dir", default=str(REPO / "benchmarks" / "results"))
    args = parser.parse_args(argv)

    from mlflow.tracking import MlflowClient

    client = MlflowClient(args.tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        print("[report] no benchmark runs yet")
        return 0
    rows = collect(client, experiment.experiment_id, args.suite_id)
    text = render(rows, _warnings(client, rows), args.suite_id)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"report-{args.suite_id or 'all'}"
    (out_dir / f"{stem}.md").write_text(text, encoding="utf-8")
    with (out_dir / f"{stem}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["run_id"])
        writer.writeheader()
        writer.writerows(rows)
    print(text)
    print(f"[report] wrote {out_dir / stem}.md and .csv ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
