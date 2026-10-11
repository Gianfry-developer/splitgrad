"""Prepare an existing PyTorch model for offloading."""

from __future__ import annotations

from torch import nn

from splitgrad.nn.recurrent import DecomposedRNN


def convert(model: nn.Module) -> nn.Module:
    """Replace layers whose fused kernels hide their matmuls from the offloader.

    Today this means ``nn.RNN`` / ``nn.LSTM`` / ``nn.GRU`` -> :class:`DecomposedRNN`.
    Linear, convolutional and attention layers need no conversion.

    Parameters are shared, not copied: an optimizer built on the original
    model keeps working. The model is modified in place; the return value
    must be used when ``model`` itself is a recurrent layer.
    """
    if isinstance(model, nn.RNNBase) and not isinstance(model, DecomposedRNN):
        return DecomposedRNN(model)
    for name, child in model.named_children():
        new_child = convert(child)
        if new_child is not child:
            setattr(model, name, new_child)
    return model
