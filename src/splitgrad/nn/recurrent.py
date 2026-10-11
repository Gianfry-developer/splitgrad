"""Recurrent layers decomposed into plain matmuls.

``nn.LSTM`` / ``nn.GRU`` / ``nn.RNN`` call fused kernels (cuDNN, MIOpen,
oneDNN) that do all the matrix multiplications internally, so
:class:`splitgrad.OffloadMode` cannot see them. :class:`DecomposedRNN`
computes exactly the same function with ``F.linear`` calls, which are offloaded.

The input projection of all time steps is a single large matmul (good for
the NPU); the recurrent projection is one small matmul per time step.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import PackedSequence


def _lstm_cell(gi: torch.Tensor, gh: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
    _, c = state
    i, f, g, o = (gi + gh).chunk(4, dim=-1)
    c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
    h = torch.sigmoid(o) * torch.tanh(c)
    return h, (h, c)


def _gru_cell(gi: torch.Tensor, gh: torch.Tensor, h: torch.Tensor):
    i_r, i_z, i_n = gi.chunk(3, dim=-1)
    h_r, h_z, h_n = gh.chunk(3, dim=-1)
    r = torch.sigmoid(i_r + h_r)
    z = torch.sigmoid(i_z + h_z)
    n = torch.tanh(i_n + r * h_n)
    h = (1 - z) * n + z * h
    return h, h


class DecomposedRNN(nn.Module):
    """Drop-in replacement for ``nn.RNN``, ``nn.LSTM`` and ``nn.GRU``.

    It shares the *same* ``nn.Parameter`` objects as the original module, so
    an optimizer created before the conversion keeps working, and
    ``state_dict()`` keys are unchanged.

    Not supported (raises ``NotImplementedError``): ``PackedSequence`` inputs
    and LSTM ``proj_size > 0``.
    """

    def __init__(self, original: nn.RNNBase) -> None:
        super().__init__()
        if getattr(original, "proj_size", 0):
            raise NotImplementedError("LSTM with proj_size > 0 is not supported yet")
        self.mode = original.mode  # "LSTM", "GRU", "RNN_TANH" or "RNN_RELU"
        self.input_size = original.input_size
        self.hidden_size = original.hidden_size
        self.num_layers = original.num_layers
        self.bias = original.bias
        self.batch_first = original.batch_first
        self.dropout = float(original.dropout)
        self.bidirectional = original.bidirectional
        self._weight_names = list(original._flat_weights_names)
        for name in self._weight_names:
            setattr(self, name, getattr(original, name))

    @property
    def num_directions(self) -> int:
        return 2 if self.bidirectional else 1

    def extra_repr(self) -> str:
        return (
            f"mode={self.mode}, {self.input_size}, {self.hidden_size}, "
            f"num_layers={self.num_layers}, bidirectional={self.bidirectional}, "
            f"batch_first={self.batch_first}"
        )

    def _params(self, layer: int, direction: int):
        suffix = f"_l{layer}" + ("_reverse" if direction == 1 else "")
        w_ih = getattr(self, "weight_ih" + suffix)
        w_hh = getattr(self, "weight_hh" + suffix)
        b_ih = getattr(self, "bias_ih" + suffix) if self.bias else None
        b_hh = getattr(self, "bias_hh" + suffix) if self.bias else None
        return w_ih, w_hh, b_ih, b_hh

    def _run_direction(self, x, layer, direction, h0, c0):
        w_ih, w_hh, b_ih, b_hh = self._params(layer, direction)
        gi_all = F.linear(x, w_ih, b_ih)  # (T, B, G*H): one big matmul
        steps = range(x.shape[0] - 1, -1, -1) if direction == 1 else range(x.shape[0])
        state = (h0, c0) if self.mode == "LSTM" else h0
        outputs: list[torch.Tensor] = [None] * x.shape[0]  # type: ignore[list-item]
        for t in steps:
            h_prev = state[0] if self.mode == "LSTM" else state
            gh = F.linear(h_prev, w_hh, b_hh)
            if self.mode == "LSTM":
                out, state = _lstm_cell(gi_all[t], gh, state)
            elif self.mode == "GRU":
                out, state = _gru_cell(gi_all[t], gh, state)
            else:
                pre = gi_all[t] + gh
                out = torch.tanh(pre) if self.mode == "RNN_TANH" else torch.relu(pre)
                state = out
            outputs[t] = out
        if self.mode == "LSTM":
            return torch.stack(outputs), state[0], state[1]
        return torch.stack(outputs), state, None

    def forward(self, input, hx=None):
        if isinstance(input, PackedSequence):
            raise NotImplementedError("PackedSequence is not supported yet; pass padded tensors")

        unbatched = input.dim() == 2
        x = input.unsqueeze(1) if unbatched else input
        if self.batch_first and not unbatched:
            x = x.transpose(0, 1)  # -> (T, B, F)

        n_states = self.num_layers * self.num_directions
        batch = x.shape[1]
        if hx is None:
            zeros = x.new_zeros(n_states, batch, self.hidden_size)
            h0, c0 = zeros, zeros
        elif self.mode == "LSTM":
            h0, c0 = hx
            if unbatched:
                h0, c0 = h0.unsqueeze(1), c0.unsqueeze(1)
        else:
            h0, c0 = (hx.unsqueeze(1) if unbatched else hx), None

        h_n, c_n = [], []
        layer_input = x
        for layer in range(self.num_layers):
            dir_outputs = []
            for direction in range(self.num_directions):
                idx = layer * self.num_directions + direction
                out, h, c = self._run_direction(
                    layer_input, layer, direction, h0[idx], c0[idx] if c0 is not None else None
                )
                dir_outputs.append(out)
                h_n.append(h)
                c_n.append(c)
            layer_input = torch.cat(dir_outputs, dim=-1) if len(dir_outputs) > 1 else dir_outputs[0]
            if self.dropout and self.training and layer < self.num_layers - 1:
                layer_input = F.dropout(layer_input, self.dropout, training=True)

        output = layer_input
        h_n_t = torch.stack(h_n)
        if self.batch_first and not unbatched:
            output = output.transpose(0, 1)
        if unbatched:
            output, h_n_t = output.squeeze(1), h_n_t.squeeze(1)
        if self.mode == "LSTM":
            c_n_t = torch.stack(c_n)
            if unbatched:
                c_n_t = c_n_t.squeeze(1)
            return output, (h_n_t, c_n_t)
        return output, h_n_t
