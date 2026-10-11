"""The backward device can be any PyTorch device: every available one is tested."""

import pytest
import torch
from torch import nn

from splitgrad import SplitTrainer, offload, resolve_device


def _available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():  # NVIDIA CUDA or AMD ROCm (HIP)
        devices.append("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        devices.append("xpu")
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


DEVICES = _available_devices()


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(4, 32)
        layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.out = nn.Linear(32, 2)

    def forward(self, x):
        return self.out(self.enc(self.inp(x)).mean(1))


class LSTMHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(4, 16, batch_first=True)
        self.out = nn.Linear(16, 2)

    def forward(self, x):
        return self.out(self.rnn(x)[0][:, -1])


MODELS = {
    "mlp": (lambda: nn.Sequential(nn.Flatten(), nn.Linear(24, 32), nn.ReLU(), nn.Linear(32, 2))),
    "cnn": (
        lambda: nn.Sequential(
            nn.Conv1d(6, 8, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(32, 2)
        )
    ),
    "lstm": LSTMHead,
    "transformer": TinyTransformer,
}


def _data(name):
    x = torch.randn(64, 6, 4)
    y = (x.sum(dim=(1, 2)) > 0).long()
    return x, y


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", MODELS)
def test_training_on_every_backward_device(device, name):
    torch.manual_seed(0)
    model = MODELS[name]()
    trainer = SplitTrainer(
        model,
        torch.optim.Adam(model.parameters(), lr=1e-2),
        nn.CrossEntropyLoss(),
        backend="sim",
        device=device,
    )
    x, y = _data(name)
    losses = [trainer.step(x, y) for _ in range(30)]
    assert losses[-1] < 0.7 * losses[0], losses
    assert all(p.device.type == torch.device(device).type for p in model.parameters())
    assert trainer.predict(x).device.type == torch.device(device).type
    assert trainer.stats.offloaded_fraction == 1.0


@pytest.mark.parametrize("device", DEVICES)
def test_offload_keeps_tensors_on_their_device(device):
    lin = nn.Linear(16, 8).to(device)
    x = torch.randn(4, 16, device=device, requires_grad=True)
    with offload("sim"):
        y = lin(x)
    assert y.device.type == torch.device(device).type
    y.sum().backward()
    assert x.grad.device.type == torch.device(device).type
    assert lin.weight.grad.device.type == torch.device(device).type


def test_resolve_device():
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")
    assert resolve_device("auto").type in {"cpu", "cuda", "xpu", "mps", "privateuseone"}
