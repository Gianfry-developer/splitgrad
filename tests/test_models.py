import pytest
import torch

from splitgrad import convert, offload
from splitgrad.models import MODELS, PatchTransformer, RowLSTM, cnn, mlp


@pytest.mark.parametrize("name", MODELS)
def test_reference_models_shape_and_full_offload(name):
    model = convert(MODELS[name]())
    x = torch.randn(3, 1, 28, 28)
    with offload("reference") as mode:
        out = model(x)
    assert out.shape == (3, 10)
    assert mode.stats.offloaded_fraction == 1.0


def test_model_size_options():
    assert mlp(hidden=32, depth=3)(torch.randn(2, 1, 28, 28)).shape == (2, 10)
    assert cnn(channels=4, num_classes=5)(torch.randn(2, 1, 28, 28)).shape == (2, 5)
    assert RowLSTM(hidden=8, num_layers=2)(torch.randn(2, 1, 28, 28)).shape == (2, 10)
    assert PatchTransformer(dim=16, depth=1, heads=2)(torch.randn(2, 1, 28, 28)).shape == (2, 10)


@pytest.mark.parametrize("name", MODELS)
def test_reference_models_on_cifar_shapes(name):
    model = convert(MODELS[name](in_channels=3, image_size=32, num_classes=100))
    with offload("reference") as mode:
        out = model(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 100)
    assert mode.stats.offloaded_fraction == 1.0


def test_resnet18_cifar():
    pytest.importorskip("torchvision")
    from splitgrad.models import resnet18

    model = resnet18(num_classes=10).eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        expected = model(x)
        with offload("reference") as mode:
            actual = model(x)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    assert mode.stats.offloaded["convolution"] == 20  # every conv, shortcuts included
    assert resnet18(num_classes=10, in_channels=1, image_size=28)(
        torch.randn(2, 1, 28, 28)
    ).shape == (2, 10)
