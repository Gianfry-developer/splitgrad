import torch

from splitgrad.precision import BF16_MAX_REL_ERROR, bf16_roundtrip, relative_error, to_bf16


def test_bf16_roundtrip_error_is_bounded():
    x = torch.randn(100_000) * 1e3
    rel = ((bf16_roundtrip(x) - x).abs() / x.abs()).max()
    assert rel <= BF16_MAX_REL_ERROR


def test_bf16_to_fp32_is_exact():
    x = to_bf16(torch.randn(1000))
    assert torch.equal(x.float().to(torch.bfloat16), x)


def test_swamping_is_why_master_weights_are_fp32():
    w = torch.tensor(1.0)
    update = torch.tensor(1e-4)
    assert (to_bf16(w) + to_bf16(update)).item() == 1.0  # the update is lost in bf16
    assert (w + update).item() != 1.0  # but survives in fp32


def test_relative_error():
    assert relative_error(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0])) == 0.0
    assert abs(relative_error(torch.tensor([1.0, 2.2]), torch.tensor([1.0, 2.0])) - 0.1) < 1e-6
