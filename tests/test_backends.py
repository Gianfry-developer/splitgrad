import pytest
import torch

from splitgrad import available_backends, get_backend
from splitgrad.backends import NpuBackend, ReferenceBackend, SimNpuBackend
from splitgrad.precision import bf16_roundtrip, relative_error


def test_auto_falls_back_to_sim_with_warning():
    if NpuBackend.is_available():
        pytest.skip("real NPU runtime present")
    with pytest.warns(RuntimeWarning, match="sim"):
        assert isinstance(get_backend("auto"), SimNpuBackend)


def test_named_and_instance_backends():
    assert isinstance(get_backend("reference"), ReferenceBackend)
    sim = SimNpuBackend()
    assert get_backend(sim) is sim
    assert "sim" in available_backends()


def test_unknown_backend():
    with pytest.raises(ValueError, match="unknown backend"):
        get_backend("tpu")


def test_npu_backend_without_runtime_explains_itself():
    if NpuBackend.is_available():
        pytest.skip("real NPU runtime present")
    with pytest.raises(RuntimeError, match="sim"):
        NpuBackend()


@pytest.mark.parametrize("shape_a,shape_b", [((7, 33), (33, 5)), ((3, 7, 33), (3, 33, 5))])
def test_sim_matmul_matches_bf16_inputs_fp32_accumulation(shape_a, shape_b):
    a, b = torch.randn(shape_a), torch.randn(shape_b)
    expected = bf16_roundtrip(a) @ bf16_roundtrip(b)
    torch.testing.assert_close(SimNpuBackend("fp32").matmul(a, b), expected)
    torch.testing.assert_close(SimNpuBackend("bf16").matmul(a, b), bf16_roundtrip(expected))


def test_sim_is_close_to_exact_within_bf16_tolerance():
    # Element-wise checks are meaningless for sums that cancel out; bf16 error is
    # bounded relative to the scale of the output.
    a, b = torch.randn(64, 256), torch.randn(256, 32)
    assert relative_error(SimNpuBackend().matmul(a, b), a @ b) < 1e-2


def test_sim_rejects_bad_output():
    with pytest.raises(ValueError):
        SimNpuBackend("fp8")  # type: ignore[arg-type]
