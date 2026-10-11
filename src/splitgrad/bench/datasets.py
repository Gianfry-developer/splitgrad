"""Public image-classification datasets, full train and test splits.

Downloaded once by torchvision into ``data/`` (git-ignored). Preprocessing is
the standard one for each dataset: per-channel normalisation, plus random
crop and horizontal flip for CIFAR training (the usual augmentation; without
it ResNet-18 overfits CIFAR within a few epochs).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from torch.utils.data import Dataset


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    in_channels: int
    image_size: int
    num_classes: int
    train_size: int
    test_size: int
    _build: Callable[[str, bool, bool], Dataset]

    def load(self, root: str | Path, train: bool, download: bool = True) -> Dataset:
        return self._build(str(root), train, download)


def _mnist_like(cls_name: str, mean: float, std: float):
    def build(root: str, train: bool, download: bool) -> Dataset:
        from torchvision import datasets, transforms

        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((mean,), (std,))])
        return getattr(datasets, cls_name)(root, train=train, download=download, transform=tf)

    return build


def _cifar(cls_name: str, mean: tuple, std: tuple):
    def build(root: str, train: bool, download: bool) -> Dataset:
        from torchvision import datasets, transforms

        steps = [transforms.ToTensor(), transforms.Normalize(mean, std)]
        if train:
            steps = [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                *steps,
            ]
        return getattr(datasets, cls_name)(
            root, train=train, download=download, transform=transforms.Compose(steps)
        )

    return build


def _fake(root: str, train: bool, download: bool) -> Dataset:
    """Random images, for tests of the harness only (no download)."""
    from torchvision import datasets, transforms

    return datasets.FakeData(
        size=512 if train else 256, image_size=(1, 28, 28), num_classes=10,
        transform=transforms.ToTensor(), random_offset=0 if train else 10_000,
    )  # fmt: skip


DATASETS: dict[str, DatasetSpec] = {
    spec.name: spec
    for spec in (
        DatasetSpec("mnist", 1, 28, 10, 60_000, 10_000, _mnist_like("MNIST", 0.1307, 0.3081)),
        DatasetSpec(
            "fashion_mnist", 1, 28, 10, 60_000, 10_000, _mnist_like("FashionMNIST", 0.2860, 0.3530)
        ),
        DatasetSpec(
            "cifar10", 3, 32, 10, 50_000, 10_000,
            _cifar("CIFAR10", (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ),
        DatasetSpec(
            "cifar100", 3, 32, 100, 50_000, 10_000,
            _cifar("CIFAR100", (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
        ),
        DatasetSpec("fake", 1, 28, 10, 512, 256, _fake),
    )
}  # fmt: skip


def build_model(model: str, spec: DatasetSpec):
    """A reference model sized for ``spec`` (see :mod:`splitgrad.models`)."""
    from splitgrad import models

    kwargs = dict(
        num_classes=spec.num_classes, in_channels=spec.in_channels, image_size=spec.image_size
    )
    if model == "resnet18":
        return models.resnet18(**kwargs)
    if model == "transformer_gelu":
        return models.PatchTransformer(activation="gelu", **kwargs)
    if model == "mlp_large":
        return models.mlp(hidden=2048, depth=3, **kwargs)
    if model in models.MODELS:
        return models.MODELS[model](**kwargs)
    raise ValueError(f"unknown model {model!r}; choose from {sorted(MODEL_NAMES)}")


MODEL_NAMES = ("mlp", "mlp_large", "cnn", "lstm", "transformer", "transformer_gelu", "resnet18")
