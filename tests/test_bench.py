"""Benchmark harness: MLflow logging, failures, suites, report (synthetic data, CPU)."""

import pytest

mlflow = pytest.importorskip("mlflow")
pytest.importorskip("torchvision")

from mlflow.tracking import MlflowClient  # noqa: E402

from splitgrad.bench import report, run, suite  # noqa: E402
from splitgrad.bench.configs import CONFIGS  # noqa: E402


@pytest.fixture
def store(tmp_path, monkeypatch):
    uri = "sqlite:///" + (tmp_path / "mlflow.db").as_posix()
    monkeypatch.setattr(run, "DEFAULT_ARTIFACTS", (tmp_path / "artifacts").as_uri())
    return uri


def _runs(uri):
    client = MlflowClient(uri)
    exp = client.get_experiment_by_name(run.EXPERIMENT)
    return client, client.search_runs([exp.experiment_id])


def _args(uri, config="cpu-intercepted", model="mlp"):
    return [
        "--dataset", "fake", "--model", model, "--config", config, "--epochs", "2",
        "--batch-size", "64", "--workers", "0", "--tracking-uri", uri, "--suite-id", "t",
    ]  # fmt: skip


def test_successful_run_is_fully_logged(store):
    assert run.main(_args(store)) == 0
    client, runs = _runs(store)
    (r,) = runs
    assert r.info.status == "FINISHED"
    expected = (
        "train_loss", "train_acc", "test_loss", "test_acc", "epoch_train_time_s",
        "train_samples_per_s", "phase_forward_ms", "npu_flops_share", "total_time_s",
    )  # fmt: skip
    for metric in expected:
        assert metric in r.data.metrics, metric
    assert len(client.get_metric_history(r.info.run_id, "test_acc")) == 2  # one per epoch
    assert r.data.params["config"] == "cpu-intercepted" and r.data.params["dataset"] == "fake"
    artifacts = {a.path for a in client.list_artifacts(r.info.run_id)}
    assert {"run.log", "warnings.json", "offload_stats.json", "environment.json"} <= artifacts


@pytest.mark.parametrize("model", ["cnn", "lstm", "transformer_gelu"])
def test_other_models(store, model):
    assert run.main(_args(store, model=model)) == 0


def test_failure_is_recorded(store):
    """A configuration the machine cannot run ends as FAILED with its traceback."""
    import torch

    if torch.cuda.is_available():
        pytest.skip("GPU present: the 'gpu' config would succeed")
    assert run.main(_args(store, config="gpu")) == 1
    client, (r,) = _runs(store)
    assert r.info.status == "FAILED"
    assert r.data.tags["error_type"] == "RuntimeError"
    assert "needs a GPU" in r.data.tags["error_message"]
    artifacts = {a.path for a in client.list_artifacts(r.info.run_id)}
    assert {"error_traceback.txt", "run.log"} <= artifacts


def test_crash_without_run_is_recorded(store):
    client = MlflowClient(store)
    exp_id = run.get_experiment_id(mlflow.set_tracking_uri(store) or mlflow)
    job = suite.Job("fake", "mlp", "cpu", 1)
    suite._record_crash(client, exp_id, "t", job, 0, "ProcessCrash", -1073741819, ["boom\n"])
    (r,) = client.search_runs([exp_id])
    assert r.info.status == "FAILED" and r.data.tags["error_type"] == "ProcessCrash"


def test_suite_jobs_and_filters():
    jobs = suite.build_jobs("standard")
    assert {j.config for j in jobs} == set(CONFIGS) - set(suite._OPTIONAL_CONFIGS)
    assert all(
        j.model in ("transformer", "transformer_gelu")
        for j in jobs
        if j.config == "npu-all+gpu+eltwise"
    )
    assert jobs[0].config == "gpu"  # fastest configuration first
    only = suite.build_jobs("standard", datasets=["cifar10"], configs=["gpu"], epochs=2)
    assert only and all(
        j.dataset == "cifar10" and j.config == "gpu" and j.epochs == 2 for j in only
    )
    assert "splitgrad.bench.run" in " ".join(suite.command(jobs[0], "s", "sqlite:///x", []))


def test_report(store, tmp_path):
    run.main(_args(store))
    out = tmp_path / "out"
    # smoke=False is required in reports: this run is a real (tiny) dataset run
    assert report.main(["--suite-id", "t", "--tracking-uri", store, "--out-dir", str(out)]) == 0
    text = (out / "report-t.md").read_text(encoding="utf-8")
    assert "fake / mlp" in text and "| cpu-intercepted |" in text
    assert (out / "report-t.csv").exists()


def test_stale_running_runs_are_closed(store):
    mlflow.set_tracking_uri(store)
    exp_id = run.get_experiment_id(mlflow)
    client = MlflowClient(store)
    r = client.create_run(exp_id, tags={"suite_id": "t"})
    assert suite._close_stale_runs(client, exp_id, "t") == 1
    closed = client.get_run(r.info.run_id)
    assert closed.info.status == "KILLED" and closed.data.tags["error_type"] == "Interrupted"


def test_native_cpu_config(store):
    assert run.main(_args(store, config="cpu")) == 0
    _, (r,) = _runs(store)
    assert r.info.status == "FINISHED" and r.data.params["backend"] == "none"
    assert r.data.metrics["npu_flops_share"] == 0.0
