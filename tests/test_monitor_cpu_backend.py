import sys
import time

import pytest
import torch
from torch import nn

from splitgrad import SplitTrainer, get_backend
from splitgrad.backends import CpuBackend
from splitgrad.monitor import ResourceMonitor, Sample, _classify


def test_cpu_backend_is_exact_and_keeps_device():
    a, b = torch.randn(30, 40), torch.randn(40, 20)
    torch.testing.assert_close(CpuBackend().matmul(a, b), a @ b, rtol=1e-5, atol=1e-5)
    a3, b3 = torch.randn(3, 5, 7), torch.randn(3, 7, 2)
    torch.testing.assert_close(CpuBackend().matmul(a3, b3), a3 @ b3, rtol=1e-5, atol=1e-5)
    assert isinstance(get_backend("cpu"), CpuBackend)


def test_cpu_backend_trains():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
    x = torch.randn(64, 10)
    y = (x[:, 0] > 0).long()
    trainer = SplitTrainer(
        model,
        torch.optim.Adam(model.parameters(), 1e-2),
        nn.CrossEntropyLoss(),
        backend="cpu",
        device="cpu",
    )
    losses = [trainer.step(x, y) for _ in range(30)]
    assert losses[-1] < 0.5 * losses[0]


def test_engine_classification():
    engines = {
        "0x0_0x1|0|compute": 55.0,  # NPU: compute engines only
        "0x0_0x2|0|3d": 3.0,  # GPU: has a 3d engine
        "0x0_0x2|2|compute 0": 99.0,
    }
    gpu, npu = _classify(engines)
    assert gpu == 99.0 and npu == 55.0
    assert _classify({}) == (None, None)


def test_summary_statistics_and_energy():
    m = ResourceMonitor()
    m.samples = [
        Sample(t=0, cpu=10, gpu=50, npu=0, power_w=20),
        Sample(t=2, cpu=30, gpu=70, npu=40, power_w=30),
    ]
    s = m.summary()
    assert s.cpu_mean == 20 and s.gpu_mean == 60 and s.npu_max == 40
    assert s.energy_j == pytest.approx(50.0)  # trapezoid: 2 s * 25 W
    assert s.on_battery
    assert m.summary(5, 6).samples == 0
    assert "energy_j" in s.as_metrics() and "monitor_samples" in s.as_metrics()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows performance counters")
def test_live_sampling_on_windows():
    with ResourceMonitor() as m:
        t0 = time.time()
        deadline = time.time() + 20
        while len(m.samples) < 2 and time.time() < deadline:
            time.sleep(0.5)
    assert len(m.samples) >= 2, m.errors
    s = m.summary(t0 - 5)
    assert s.cpu_mean is not None
    assert s.gpu_mean is not None  # every Windows machine with a GPU adapter reports it
