"""Offloading must not change results (reference backend) and must catch every matmul."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from splitgrad import OffloadPolicy, offload
from splitgrad.precision import relative_error


def _compare(fn, *inputs, backend="reference", atol=1e-5):
    """Run ``fn`` with and without offloading; compare outputs and input gradients."""
    ref_inputs = [t.detach().clone().requires_grad_(t.requires_grad) for t in inputs]
    expected = fn(*ref_inputs)
    expected.sum().backward()

    with offload(backend) as mode:
        actual = fn(*inputs)
    actual.sum().backward()  # backward outside the mode, as in training

    torch.testing.assert_close(actual, expected, atol=atol, rtol=1e-4)
    for got, want in zip(inputs, ref_inputs, strict=True):
        if want.grad is not None:
            torch.testing.assert_close(got.grad, want.grad, atol=atol, rtol=1e-4)
    return mode.stats


def _params(*shapes):
    return [torch.randn(s, requires_grad=True) for s in shapes]


def test_mm_and_matmul_operator():
    stats = _compare(lambda a, b: a @ b, *_params((5, 7), (7, 3)))
    assert stats.offloaded["mm"] == 1


@pytest.mark.parametrize("x_shape", [(4, 8), (2, 5, 8)])
def test_linear_2d_and_3d_input(x_shape):
    stats = _compare(F.linear, *_params(x_shape, (6, 8), (6,)))
    assert sum(stats.offloaded.values()) == 1


def test_bmm():
    assert _compare(torch.bmm, *_params((3, 4, 5), (3, 5, 2))).offloaded["bmm"] == 1


def test_baddbmm_with_scalars():
    c, a, b = _params((3, 4, 2), (3, 4, 5), (3, 5, 2))
    stats = _compare(lambda c, a, b: torch.baddbmm(c, a, b, beta=0.5, alpha=2.0), c, a, b)
    assert stats.offloaded["baddbmm"] == 1


def test_addmm_with_scalars():
    c, a, b = _params((4, 2), (4, 5), (5, 2))
    stats = _compare(lambda c, a, b: torch.addmm(c, a, b, beta=0.3, alpha=1.7), c, a, b)
    assert stats.offloaded["addmm"] == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"stride": 2, "padding": 1},
        {"dilation": 2, "padding": 2},
        {"groups": 2},
        {"stride": (2, 1), "padding": (0, 2), "groups": 4},
    ],
)
def test_conv2d(kwargs):
    groups = kwargs.get("groups", 1)
    x, w, b = _params(
        (2, 4, 9, 11), (6 if groups != 4 else 8, 4 // groups, 3, 3), (6 if groups != 4 else 8,)
    )
    stats = _compare(lambda x, w, b: F.conv2d(x, w, b, **kwargs), x, w, b)
    assert stats.offloaded["convolution"] == groups


def test_conv2d_without_bias_and_conv1d():
    x, w = _params((1, 3, 8, 8), (5, 3, 2, 2))
    _compare(lambda x, w: F.conv2d(x, w), x, w)
    x1, w1, b1 = _params((2, 3, 20), (4, 3, 5), (4,))
    stats = _compare(lambda x, w, b: F.conv1d(x, w, b, stride=2, padding=1), x1, w1, b1)
    assert stats.offloaded["convolution"] == 1


def test_conv_transpose_falls_back_but_stays_correct():
    x, w = _params((1, 3, 5, 5), (3, 2, 3, 3))
    stats = _compare(lambda x, w: F.conv_transpose2d(x, w), x, w)
    assert sum(stats.offloaded.values()) == 0


@pytest.mark.parametrize("is_causal", [False, True])
def test_scaled_dot_product_attention(is_causal):
    q, k, v = _params((2, 3, 6, 8), (2, 3, 6, 8), (2, 3, 6, 8))
    stats = _compare(
        lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=is_causal), q, k, v
    )
    assert sum(stats.offloaded.values()) >= 2  # Q@K^T and P@V


def test_multihead_attention_module():
    mha = nn.MultiheadAttention(16, 4, batch_first=True)
    (x,) = _params((2, 5, 16))
    stats = _compare(lambda x: mha(x, x, x)[0], x)
    assert sum(stats.offloaded.values()) >= 4  # in-proj, scores, values, out-proj


def test_policy_min_flops_keeps_small_matmuls_on_device():
    a, b = torch.randn(2, 2), torch.randn(2, 2)
    with offload("reference", OffloadPolicy(min_flops=10_000)) as mode:
        a @ b
    assert sum(mode.stats.offloaded.values()) == 0
    assert mode.stats.fallback["mm"] == 1


def test_sim_backend_introduces_only_bf16_sized_error():
    lin = nn.Linear(256, 64)
    x = torch.randn(32, 256)
    with offload("sim"):
        y = lin(x)
    assert relative_error(y, lin(x)) < 1e-2


def test_float64_stays_on_device_but_is_correct():
    a, b = _params((5, 7), (7, 3))
    a64, b64 = (t.detach().double().requires_grad_() for t in (a, b))
    with offload("sim") as mode:
        out = a64 @ b64
    torch.testing.assert_close(out, a64.detach() @ b64.detach())
    assert sum(mode.stats.offloaded.values()) == 0
    assert mode.stats.fallback["mm"] == 1


def test_conv3d_falls_back_but_stays_correct():
    x, w = _params((1, 2, 5, 6, 6), (3, 2, 2, 2, 2))
    stats = _compare(lambda x, w: F.conv3d(x, w), x, w)
    assert sum(stats.offloaded.values()) == 0


def test_attention_with_explicit_mask():
    q, k, v = _params((2, 2, 5, 8), (2, 2, 5, 8), (2, 2, 5, 8))
    mask = torch.rand(5, 5) > 0.3
    mask.fill_diagonal_(True)
    stats = _compare(
        lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=mask), q, k, v
    )
    assert sum(stats.offloaded.values()) >= 2


def test_transformer_fast_path_is_disabled_during_inference():
    """In eval mode without grad, nn.TransformerEncoderLayer would run one fused kernel."""
    layer = nn.TransformerEncoderLayer(32, 4, 64, batch_first=True).eval()
    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        expected = layer(x)
        with offload("reference") as mode:
            actual = layer(x)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    assert mode.stats.offloaded["bmm"] >= 2 and mode.stats.offloaded["addmm"] >= 2
    assert torch.backends.mha.get_fastpath_enabled()  # restored afterwards


def test_convolution_below_threshold_uses_native_kernel(monkeypatch):
    """A convolution the backend won't take must not pay for im2col on the device."""
    x, w, b = _params((2, 3, 16, 16), (8, 3, 3, 3), (8,))
    unfold_calls = []
    original = F.unfold
    monkeypatch.setattr(F, "unfold", lambda *a, **k: unfold_calls.append(1) or original(*a, **k))
    with offload("reference", OffloadPolicy(min_flops=10**12)) as mode:
        out = F.conv2d(x, w, b, padding=1)
    torch.testing.assert_close(out, F.conv2d(x.detach(), w.detach(), b.detach(), padding=1))
    assert unfold_calls == []
    assert mode.stats.fallback["convolution"] == 1 and not mode.stats.offloaded
    out.sum().backward()
    assert x.grad is not None and w.grad is not None
