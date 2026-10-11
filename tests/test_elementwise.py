"""Element-wise offload (GELU, softmax, LayerNorm): results and gradients stay right."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from splitgrad import OffloadPolicy, SplitTrainer, offload
from splitgrad.precision import relative_error

ALL = OffloadPolicy(elementwise={"gelu", "softmax", "layer_norm"})


def _run(fn, *inputs, backend="reference", policy=ALL):
    ref_inputs = [t.detach().clone().requires_grad_() for t in inputs]
    expected = fn(*ref_inputs)
    (expected * torch.linspace(-1, 1, expected.numel()).reshape(expected.shape)).sum().backward()
    with offload(backend, policy) as mode:
        actual = fn(*inputs)
    (actual * torch.linspace(-1, 1, actual.numel()).reshape(actual.shape)).sum().backward()
    return expected, actual, ref_inputs, mode.stats


@pytest.mark.parametrize("backend,tol", [("reference", 1e-6), ("sim", 2e-2)])
def test_gelu(backend, tol):
    x = torch.randn(64, 300, requires_grad=True)
    expected, actual, ref, stats = _run(F.gelu, x, backend=backend)
    assert relative_error(actual, expected) < tol
    assert relative_error(x.grad, ref[0].grad) < tol
    assert stats.offloaded["gelu"] == 1


@pytest.mark.parametrize("backend,tol", [("reference", 1e-6), ("sim", 2e-2)])
def test_softmax_last_dim(backend, tol):
    x = torch.randn(8, 4, 49, requires_grad=True)
    expected, actual, ref, stats = _run(lambda t: torch.softmax(t, dim=-1), x, backend=backend)
    assert relative_error(actual, expected) < tol
    assert relative_error(x.grad, ref[0].grad) < 5 * tol
    assert stats.offloaded["softmax"] == 1


def test_softmax_other_dim_falls_back():
    x = torch.randn(8, 49, 4, requires_grad=True)
    expected, actual, _, stats = _run(lambda t: torch.softmax(t, dim=1), x)
    torch.testing.assert_close(actual, expected)
    assert stats.offloaded["softmax"] == 0


@pytest.mark.parametrize("backend,tol", [("reference", 1e-5), ("sim", 1e-5)])
@pytest.mark.parametrize("affine", [True, False])
def test_layer_norm(backend, tol, affine):
    ln = nn.LayerNorm(64, elementwise_affine=affine)
    if affine:
        with torch.no_grad():
            ln.weight.uniform_(0.5, 1.5)
            ln.bias.uniform_(-0.5, 0.5)
    x = torch.randn(4, 49, 64, requires_grad=True) * 3 + 1
    x.retain_grad()
    expected, actual, ref, stats = _run(ln, x, backend=backend)
    assert relative_error(actual, expected) < tol
    assert relative_error(x.grad, ref[0].grad) < 1e-4
    assert stats.offloaded["layer_norm"] == 1


def test_layer_norm_unsupported_cases_fall_back():
    x = torch.randn(4, 10, requires_grad=True)
    _, _, _, stats = _run(lambda t: F.layer_norm(t, (10,), eps=1e-5), x, backend="sim")
    assert stats.offloaded["layer_norm"] == 0  # 10 columns: not a multiple of 16
    x = torch.randn(4, 64, requires_grad=True)
    expected, actual, _, _ = _run(lambda t: F.layer_norm(t, (64,), eps=1e-3), x, backend="sim")
    torch.testing.assert_close(actual, expected)  # other eps: PyTorch computes it


def test_layer_norm_over_two_dims():
    x = torch.randn(3, 4, 8, requires_grad=True)
    expected, actual, ref, stats = _run(lambda t: F.layer_norm(t, (4, 8)), x)
    assert relative_error(actual, expected) < 1e-5
    assert relative_error(x.grad, ref[0].grad) < 1e-4
    assert stats.offloaded["layer_norm"] == 1


def test_disabled_by_default():
    x = torch.randn(4, 64)
    with offload("sim") as mode:
        F.gelu(x)
        torch.softmax(x, -1)
        F.layer_norm(x, (64,))
    assert not mode.stats.offloaded and not mode.stats.fallback


def test_policy_rejects_unknown_ops():
    with pytest.raises(ValueError, match="unknown"):
        OffloadPolicy(elementwise={"relu6"})


def test_transformer_trains_with_everything_offloaded():
    torch.manual_seed(0)
    layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, activation="gelu", batch_first=True)
    model = nn.Sequential(nn.Linear(8, 64), layer, nn.Flatten(), nn.Linear(64 * 6, 2))
    x = torch.randn(64, 6, 8)
    y = (x[:, :, 0].sum(1) > 0).long()
    trainer = SplitTrainer(
        model,
        torch.optim.Adam(model.parameters(), lr=3e-3),
        nn.CrossEntropyLoss(),
        backend="sim",
        device="cpu",
        policy=ALL,
    )
    losses = [trainer.step(x, y) for _ in range(40)]
    assert losses[-1] < 0.6 * losses[0], losses
    for op in ("gelu", "softmax", "layer_norm"):
        assert trainer.stats.offloaded[op] > 0, op


@pytest.mark.parametrize("backend", ["reference", "sim"])
def test_attention_softmax_with_fully_masked_rows(backend):
    q, k, v = (torch.randn(2, 2, 6, 8, requires_grad=True) for _ in range(3))
    mask = torch.ones(6, 6, dtype=torch.bool).tril()
    expected, actual, _, stats = _run(
        lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=mask),
        q,
        k,
        v,
        backend=backend,
    )
    assert torch.isfinite(actual).all()
    assert relative_error(actual, expected) < 3e-2
    assert stats.offloaded["softmax"] == 1
