"""Reference models, one per architecture family, for square images.

Used by the examples, the benchmarks and the tests, and meant as templates for
new networks: any ``nn.Module`` works with splitgrad, these are only starting
points. Defaults fit MNIST (1 x 28 x 28, 10 classes); pass ``in_channels``,
``image_size`` and ``num_classes`` for other datasets (e.g. CIFAR: 3, 32, 10).
All take ``(batch, channels, size, size)`` and return ``(batch, num_classes)``.
"""

from __future__ import annotations

import torch
from torch import nn


def mlp(
    hidden: int = 256,
    num_classes: int = 10,
    depth: int = 1,
    in_channels: int = 1,
    image_size: int = 28,
) -> nn.Module:
    """Multi-layer perceptron: ``depth`` hidden layers of ``hidden`` units."""
    layers: list[nn.Module] = [nn.Flatten()]
    width = in_channels * image_size * image_size
    for _ in range(depth):
        layers += [nn.Linear(width, hidden), nn.ReLU()]
        width = hidden
    layers.append(nn.Linear(width, num_classes))
    return nn.Sequential(*layers)


def cnn(
    channels: int = 16,
    num_classes: int = 10,
    in_channels: int = 1,
    image_size: int = 28,
) -> nn.Module:
    """Two conv + pool blocks and a linear classifier."""
    side = image_size // 4
    return nn.Sequential(
        nn.Conv2d(in_channels, channels, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(channels, 2 * channels, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(2 * channels * side * side, num_classes),
    )


class RowLSTM(nn.Module):
    """Reads the image row by row: ``image_size`` time steps of ``channels * image_size`` values."""

    def __init__(
        self,
        hidden: int = 128,
        num_classes: int = 10,
        num_layers: int = 1,
        in_channels: int = 1,
        image_size: int = 28,
    ) -> None:
        super().__init__()
        self.rnn = nn.LSTM(
            in_channels * image_size, hidden, num_layers=num_layers, batch_first=True
        )
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.permute(0, 2, 1, 3).flatten(2)  # (batch, rows, channels * width)
        out, _ = self.rnn(rows)
        return self.head(out[:, -1])


class PatchTransformer(nn.Module):
    """A tiny Vision Transformer: ``patch x patch`` patches, ``depth`` encoder layers."""

    def __init__(
        self,
        dim: int = 64,
        depth: int = 2,
        heads: int = 4,
        num_classes: int = 10,
        in_channels: int = 1,
        image_size: int = 28,
        patch: int = 4,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        tokens = (image_size // patch) ** 2
        self.patch = nn.Conv2d(in_channels, dim, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, tokens, dim))
        layer = nn.TransformerEncoderLayer(
            dim, heads, 2 * dim, dropout=0.0, activation=activation, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        return self.head(self.encoder(tokens).mean(dim=1))


def resnet18(num_classes: int = 10, in_channels: int = 3, image_size: int = 32) -> nn.Module:
    """torchvision's ResNet-18 with the usual small-image stem.

    For 32x32 inputs (CIFAR) the first convolution becomes 3x3 / stride 1 and
    the max-pool is removed, the standard adaptation of ResNet to CIFAR.
    Requires ``torchvision``.
    """
    from torchvision.models import resnet18 as tv_resnet18

    model = tv_resnet18(num_classes=num_classes)
    if image_size <= 64:
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    elif in_channels != 3:
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    return model


#: Name -> constructor with default sizes (MNIST-shaped except ``resnet18``).
MODELS = {
    "mlp": mlp,
    "cnn": cnn,
    "lstm": RowLSTM,
    "transformer": PatchTransformer,
}
