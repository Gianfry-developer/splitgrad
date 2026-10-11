"""Dedicated NPU convolution path (splitgrad.kernels.conv). Run in the IRON env: pytest -m npu"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from splitgrad import OffloadPolicy, SplitTrainer, offload
from splitgrad.backends import NpuBackend

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not NpuBackend.is_available(), reason="no NPU runtime (IRON env)"),
]

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module")
def conv():
    from splitgrad.kernels.conv import NpuConv2d

    return NpuConv2d()


def _reference(x, w, stride, padding, dilation):
    """fp32 convolution of the bf16-rounded inputs (what the NPU computes)."""
    xb, wb = x.bfloat16().float(), w.bfloat16().float()
    return F.conv2d(xb.cpu(), wb.cpu(), None, stride, padding, dilation)


CASES = [
    # (N, C, H, W), (O, kh, kw), stride, padding, dilation
    ((2, 3, 16, 16), (16, 3, 3), (1, 1), (1, 1), (1, 1)),  # tiny stem
    ((4, 64, 32, 32), (64, 3, 3), (1, 1), (1, 1), (1, 1)),  # ResNet layer 1
    ((4, 64, 32, 32), (128, 3, 3), (2, 2), (1, 1), (1, 1)),  # stride 2
    ((4, 64, 32, 32), (128, 1, 1), (2, 2), (0, 0), (1, 1)),  # 1x1 downsample
    ((4, 96, 8, 8), (256, 1, 1), (1, 1), (0, 0), (1, 1)),  # 1x1 stride 1 (reshape path)
    ((2, 256, 8, 8), (512, 3, 3), (1, 1), (1, 1), (1, 1)),  # reduction 2304 -> 2 parts
    ((2, 5, 20, 23), (7, 3, 5), (2, 1), (1, 2), (2, 1)),  # odd sizes, dilation
    ((1, 4, 80, 80), (20, 3, 3), (1, 1), (1, 1), (1, 1)),  # one image > a column block
    ((3, 520, 6, 6), (200, 3, 3), (1, 1), (0, 0), (1, 1)),  # reduction 4680 -> 3 parts
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", CASES, ids=lambda c: "x".join(map(str, c[0] + c[1])))
def test_conv_matches_bf16_reference(conv, device, case):
    shape, (out_ch, kh, kw), stride, padding, dilation = case
    x = torch.randn(*shape, device=device)
    w = torch.randn(out_ch, shape[1], kh, kw, device=device) * 0.1
    out = conv(x, w, stride, padding, dilation)
    ref = _reference(x, w, stride, padding, dilation)
    assert out.shape == ref.shape and out.device == x.device and out.dtype == x.dtype
    # Same bf16 inputs, fp32 accumulation: only the summation order differs.
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-4, atol=1e-3 * ref.abs().max().item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_zero_copy_and_host_paths_agree():
    from splitgrad.kernels.conv import NpuConv2d

    x = torch.randn(4, 32, 16, 16, device="cuda")
    w = torch.randn(64, 32, 3, 3, device="cuda")
    args = ((1, 1), (1, 1), (1, 1))
    mapped = NpuConv2d()(x, w, *args)
    host = NpuConv2d(zero_copy=False)(x, w, *args)
    torch.testing.assert_close(mapped, host)


def test_back_to_back_calls_do_not_mix_buffers(conv):
    """Different convolutions reusing the same compiled shape and buffers."""
    args = ((1, 1), (1, 1), (1, 1))
    xs = [torch.randn(2, 16, 12, 12) for _ in range(3)]
    ws = [torch.randn(32, 16, 3, 3) for _ in range(3)]
    outs = [conv(x, w, *args) for x, w in zip(xs, ws, strict=True)]
    for x, w, out in zip(xs, ws, outs, strict=True):
        torch.testing.assert_close(out, _reference(x, w, *args), rtol=1e-4, atol=1e-3)


def test_offload_uses_the_dedicated_path_with_bias_and_conv1d():
    npu = NpuBackend(min_flops=0)
    conv2, img = nn.Conv2d(8, 24, 3, padding=1), torch.randn(2, 8, 10, 10)
    conv1, seq = nn.Conv1d(8, 24, 5, stride=2, padding=2), torch.randn(2, 8, 40)
    with offload(npu, OffloadPolicy(min_flops=0)) as mode:
        y2, y1 = conv2(img), conv1(seq)
    torch.testing.assert_close(y2, conv2(img), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(y1, conv1(seq), rtol=2e-2, atol=2e-2)
    assert mode.stats.offloaded["convolution"] == 2
    assert npu.compiled_conv_shapes  # went through NpuConv2d, not the generic matmul


def test_grouped_convolution_keeps_the_generic_path():
    npu = NpuBackend(min_flops=0)
    conv = nn.Conv2d(8, 16, 3, padding=1, groups=2)
    img = torch.randn(2, 8, 10, 10)
    with offload(npu, OffloadPolicy(min_flops=0)) as mode:
        y = conv(img)
    torch.testing.assert_close(y, conv(img), rtol=2e-2, atol=2e-2)
    assert mode.stats.offloaded["convolution"] == 2  # one matmul per group
    assert not npu.compiled_conv_shapes


@pytest.mark.parametrize("device", DEVICES)
def test_cnn_training_follows_the_native_trajectory(device):
    """Same model, same data: NPU convolutions (bf16 forward) track plain PyTorch."""
    import copy

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10),
    )  # fmt: skip
    x, y = torch.randn(32, 3, 16, 16), torch.randint(0, 10, (32,))
    losses = {}
    for name, backend in (("npu", NpuBackend(min_flops=0)), ("native", None)):
        m = copy.deepcopy(model)
        trainer = SplitTrainer(
            m,
            torch.optim.SGD(m.parameters(), lr=0.05),
            nn.CrossEntropyLoss(),
            backend=backend,
            device=device,
        )
        losses[name] = [trainer.step(x, y) for _ in range(20)]
        if backend is not None:
            assert trainer.stats.offloaded["convolution"] == 40
    assert losses["npu"][-1] < losses["npu"][0]
    for a, b in zip(losses["npu"], losses["native"], strict=True):
        assert abs(a - b) < 0.02 * b
