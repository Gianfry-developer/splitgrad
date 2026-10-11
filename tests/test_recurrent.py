"""DecomposedRNN must compute exactly what nn.RNN / nn.LSTM / nn.GRU compute."""

import pytest
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from splitgrad import convert, offload
from splitgrad.nn import DecomposedRNN

KINDS = {
    "lstm": lambda **kw: nn.LSTM(**kw),
    "gru": lambda **kw: nn.GRU(**kw),
    "rnn_tanh": lambda **kw: nn.RNN(nonlinearity="tanh", **kw),
    "rnn_relu": lambda **kw: nn.RNN(nonlinearity="relu", **kw),
}


def _flatten(out):
    if isinstance(out, tuple):
        return torch.cat([_flatten(o).flatten() for o in out])
    return out


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "config",
    [
        {"num_layers": 1},
        {"num_layers": 2, "bidirectional": True},
        {"num_layers": 2, "batch_first": True, "bias": False},
    ],
)
def test_matches_pytorch(kind, config):
    original = KINDS[kind](input_size=5, hidden_size=7, **config)
    decomposed = DecomposedRNN(original)
    x = torch.randn(4, 3, 5) if not config.get("batch_first") else torch.randn(3, 4, 5)

    expected = _flatten(original(x))
    actual = _flatten(decomposed(x))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    # Same parameters, so gradients land on the same tensors and must match.
    grads_expected = torch.autograd.grad(expected.sum(), list(original.parameters()))
    grads_actual = torch.autograd.grad(actual.sum(), list(decomposed.parameters()))
    for g_a, g_e in zip(grads_actual, grads_expected, strict=True):
        torch.testing.assert_close(g_a, g_e, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("kind", ["lstm", "gru"])
def test_initial_state_and_unbatched_input(kind):
    original = KINDS[kind](input_size=3, hidden_size=4, num_layers=2)
    decomposed = DecomposedRNN(original)
    h0 = torch.randn(2, 2, 4)
    hx = (h0, torch.randn(2, 2, 4)) if kind == "lstm" else h0
    x = torch.randn(6, 2, 3)
    torch.testing.assert_close(_flatten(decomposed(x, hx)), _flatten(original(x, hx)))
    x_unbatched = torch.randn(6, 3)
    torch.testing.assert_close(_flatten(decomposed(x_unbatched)), _flatten(original(x_unbatched)))


def test_parameters_are_shared_not_copied():
    lstm = nn.LSTM(3, 4)
    decomposed = DecomposedRNN(lstm)
    assert decomposed.weight_ih_l0 is lstm.weight_ih_l0
    assert decomposed.state_dict().keys() == lstm.state_dict().keys()


def test_convert_replaces_nested_rnns_and_offloads_them():
    model = nn.Sequential(nn.Linear(3, 3), nn.LSTM(3, 4))
    convert(model)
    assert isinstance(model[1], DecomposedRNN)
    with offload("reference") as mode:
        model(torch.randn(5, 2, 3))
    # 1 input projection + 5 recurrent steps, plus the leading Linear
    assert sum(mode.stats.offloaded.values()) == 7


def test_packed_sequence_is_rejected():
    decomposed = DecomposedRNN(nn.GRU(3, 4))
    packed = pack_padded_sequence(torch.randn(5, 2, 3), torch.tensor([5, 3]))
    with pytest.raises(NotImplementedError, match="PackedSequence"):
        decomposed(packed)
