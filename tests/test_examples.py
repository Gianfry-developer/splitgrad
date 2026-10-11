"""The template users copy for new networks must keep working."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

from splitgrad import SplitTrainer, convert

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("pipelined", [False, True])
def test_template_trains(pipelined, tmp_path):
    template = _load("template")
    argv = ["--backend", "sim", "--device", "cpu", "--epochs", "3"]
    if pipelined:
        argv.append("--pipelined")
    save = tmp_path / "model.pt"
    accuracy = template.main([*argv, "--save", str(save)])
    assert accuracy > 0.9
    restored = template.MyNetwork()
    restored.load_state_dict(torch.load(save))  # plain PyTorch, no splitgrad needed


def test_converted_rnn_state_dict_loads_into_plain_pytorch(tmp_path):
    model = nn.Sequential(nn.LSTM(4, 8))
    trainer = SplitTrainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        lambda out, y: out[0].pow(2).mean(),
        backend="sim",
        device="cpu",
    )
    trainer.step(torch.randn(5, 2, 4), None)
    plain = nn.Sequential(nn.LSTM(4, 8))
    plain.load_state_dict(trainer.model.state_dict())
    x = torch.randn(5, 2, 4)
    torch.testing.assert_close(plain(x)[0], convert(trainer.model)(x)[0])
