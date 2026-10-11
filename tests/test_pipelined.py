"""PipelinedSplitTrainer: overlap forward k+1 with backward k, one-step-stale weights."""

import pytest
import torch
from torch import nn

from splitgrad import PipelinedSplitTrainer
from splitgrad.models import MODELS

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _batches(n, batch=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        x = torch.randn(batch, 1, 28, 28, generator=g)
        y = (x.mean(dim=(1, 2, 3)) > 0).long()
        out.append((x, y))
    return out


def test_one_step_stale_semantics_exactly():
    """Batch k is evaluated at w_{k-1}: w_{k+1} = w_k - lr * grad_k(w_{k-1})."""
    torch.manual_seed(0)
    lin = nn.Linear(4, 1, bias=False)
    w0 = lin.weight.detach().clone()
    lr = 0.1
    data = [(torch.randn(8, 4), torch.randn(8, 1)) for _ in range(5)]
    trainer = PipelinedSplitTrainer(
        lin,
        torch.optim.SGD(lin.parameters(), lr=lr),
        nn.MSELoss(),
        backend="reference",
        device="cpu",
    )
    losses = list(trainer.run(data))

    def grad(w, x, y):
        w = w.clone().requires_grad_()
        nn.functional.mse_loss(x @ w.t(), y).backward()
        return w.grad

    weights = [w0]  # w_0
    eval_at = [w0]  # batch 0 at w_0, batch 1 at w_0, batch k at w_{k-1}
    for k, (x, y) in enumerate(data):
        if k >= 1:
            eval_at.append(weights[k - 1])
        weights.append(weights[k] - lr * grad(eval_at[k], x, y))
    torch.testing.assert_close(lin.weight.detach(), weights[-1])
    expected_losses = [
        nn.functional.mse_loss(x @ eval_at[k].t(), y).item() for k, (x, y) in enumerate(data)
    ]
    assert losses == pytest.approx(expected_losses, rel=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", MODELS)
def test_every_architecture_converges(device, name):
    torch.manual_seed(0)
    model = MODELS[name]()
    trainer = PipelinedSplitTrainer(
        model,
        torch.optim.Adam(model.parameters(), lr=3e-3),
        nn.CrossEntropyLoss(),
        backend="sim",
        device=device,
    )
    data = _batches(8)
    losses = []
    for _ in range(4):
        losses += list(trainer.run(data))
    assert len(losses) == 32
    assert sum(losses[-4:]) / 4 < 0.6 * sum(losses[:4]) / 4, losses
    assert all(p.device.type == torch.device(device).type for p in model.parameters())
    assert all(p.grad is None for p in model.parameters())  # zeroed after each step
    assert trainer.stats.offloaded_fraction == 1.0


def test_empty_and_single_batch():
    lin = nn.Linear(3, 2)
    trainer = PipelinedSplitTrainer(
        lin, torch.optim.SGD(lin.parameters(), lr=0.1), nn.MSELoss(), backend="sim", device="cpu"
    )
    assert list(trainer.run([])) == []
    before = lin.weight.detach().clone()
    assert len(list(trainer.run([(torch.randn(4, 3), torch.randn(4, 2))]))) == 1
    assert not torch.equal(before, lin.weight)


def test_worker_errors_propagate():
    lin = nn.Linear(3, 2)

    def bad_loss(out, target):
        raise ValueError("boom")

    trainer = PipelinedSplitTrainer(
        lin, torch.optim.SGD(lin.parameters(), lr=0.1), bad_loss, backend="sim", device="cpu"
    )
    with pytest.raises(ValueError, match="boom"):
        list(trainer.run([(torch.randn(4, 3), torch.randn(4, 2))] * 3))


def test_mapping_inputs():
    class Named(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(3, 2)

        def forward(self, features):
            return self.lin(features)

    model = Named()
    trainer = PipelinedSplitTrainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        nn.MSELoss(),
        backend="sim",
        device="cpu",
    )
    data = [({"features": torch.randn(4, 3)}, torch.zeros(4, 2))] * 3
    assert len(list(trainer.run(data))) == 3
