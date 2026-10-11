"""Real-hardware tests. Run inside the IRON environment with: pytest -m npu"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from splitgrad import OffloadPolicy, SplitTrainer, offload
from splitgrad.backends import NpuBackend, SimNpuBackend
from splitgrad.precision import relative_error

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not NpuBackend.is_available(), reason="no NPU runtime (IRON env)"),
]


@pytest.fixture(scope="module")
def npu():
    # min_flops=0: send every matmul to the NPU, even tiny ones, to test them all.
    return NpuBackend(min_flops=0)


@pytest.mark.parametrize(
    "shape",
    [(128, 800, 256), (64, 784, 256), (63, 785, 257), (1, 32, 10), (300, 96, 520)],
)
def test_matmul_equals_bf16_emulation(npu, shape):
    """Same inputs rounded to bf16, fp32 accumulation: NPU == sim up to summation order."""
    M, K, N = shape
    a, b = torch.randn(M, K), torch.randn(K, N)
    out = npu.matmul(a, b)
    assert out.shape == (M, N) and out.dtype == torch.float32
    assert relative_error(out, SimNpuBackend("fp32").matmul(a, b)) < 1e-5


@pytest.mark.parametrize("shape", [(16, 9, 50176), (64, 5000, 300)])
def test_large_matmul_is_split_into_blocks(npu, shape):
    """N=50176 (CNN im2col) does not compile as one design; K=5000 needs fp32 block sums."""
    M, K, N = shape
    a, b = torch.randn(M, K), torch.randn(K, N)
    assert relative_error(npu.matmul(a, b), SimNpuBackend("fp32").matmul(a, b)) < 1e-5


def test_batched_matmul(npu):
    a, b = torch.randn(3, 40, 64), torch.randn(3, 64, 50)
    assert relative_error(npu.matmul(a, b), torch.bmm(a, b)) < 1e-2


def test_shapes_sharing_padding_compile_once(npu):
    before = set(npu.compiled_shapes)
    npu.matmul(torch.randn(70, 100, dtype=torch.float32), torch.randn(100, 40))
    npu.matmul(torch.randn(120, 110, dtype=torch.float32), torch.randn(110, 200))
    new = set(npu.compiled_shapes) - before
    assert len(new) <= 1  # M -> 128 (x of 4*32), K -> 128 (x of 32), N -> 256 (x of 8*32)


def test_min_flops_policy():
    backend = NpuBackend(min_flops=10**9)
    assert not backend.supports(torch.randn(8, 8), torch.randn(8, 8))


def test_min_flops_counts_the_whole_batch():
    """A batched product is one NPU launch per chunk: the whole batch counts."""
    backend = NpuBackend(min_flops=2_000_000)
    assert backend.supports(torch.randn(256, 49, 16), torch.randn(256, 16, 49))  # 19.7 MFLOP
    assert not backend.supports(torch.randn(2, 16, 16), torch.randn(2, 16, 16))


def test_linear_and_conv_offloaded(npu):
    lin, x = nn.Linear(256, 128), torch.randn(32, 256)
    conv, img = nn.Conv2d(3, 16, 3, padding=1), torch.randn(2, 3, 16, 16)
    with offload(npu, OffloadPolicy()) as mode:
        y_lin, y_conv = lin(x), conv(img)
    assert relative_error(y_lin, lin(x)) < 1e-2
    assert relative_error(y_conv, conv(img)) < 1e-2
    assert mode.stats.offloaded["addmm"] == 1
    assert mode.stats.offloaded["convolution"] == 1


def test_training_step_on_npu(npu):
    torch.manual_seed(0)
    x = torch.randn(128, 20)
    y = (x[:, :10].sum(dim=1) > 0).long()
    model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 2))
    trainer = SplitTrainer(
        model,
        torch.optim.Adam(model.parameters(), lr=1e-2),
        nn.CrossEntropyLoss(),
        backend=npu,
        device="cpu",
    )
    losses = [trainer.step(x, y) for _ in range(30)]
    assert losses[-1] < 0.6 * losses[0], losses
    assert trainer.stats.offloaded_fraction == 1.0


def test_npu_and_sim_train_the_same_way(npu):
    """Same seed, same data: NPU and its emulation must give nearly identical losses."""
    x = torch.randn(256, 20)
    y = (x[:, :10].sum(dim=1) > 0).long()
    final = {}
    for name, backend in {"npu": npu, "sim": SimNpuBackend("fp32")}.items():
        torch.manual_seed(3)
        model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 2))
        trainer = SplitTrainer(
            model,
            torch.optim.SGD(model.parameters(), lr=0.1),
            F.cross_entropy,
            backend=backend,
            device="cpu",
        )
        for _ in range(20):
            final[name] = trainer.step(x, y)
    assert abs(final["npu"] - final["sim"]) < 1e-3, final


# -- weight cache, kernel cache and process lifetime --------------------------


def test_weight_cache_skips_upload_but_stays_correct(npu):
    a1, a2, w = torch.randn(64, 256), torch.randn(64, 256), torch.randn(256, 512)
    hits = npu.weight_cache_hits
    out1, out2 = npu.matmul(a1, w), npu.matmul(a2, w)
    assert npu.weight_cache_hits == hits + 1
    sim = SimNpuBackend("fp32")
    assert relative_error(out1, sim.matmul(a1, w)) < 1e-5
    assert relative_error(out2, sim.matmul(a2, w)) < 1e-5


def test_in_place_weight_update_is_seen(npu):
    a, w = torch.randn(64, 256), torch.randn(256, 512)
    npu.matmul(a, w)
    w.mul_(-2.0)  # bumps the version counter, like optimizer.step()
    assert relative_error(npu.matmul(a, w), SimNpuBackend("fp32").matmul(a, w)) < 1e-5


def test_weights_updated_covers_changes_through_dot_data(npu):
    """``.data`` edits bypass the version counter: weights_updated() must be called."""
    a, w = torch.randn(64, 256), torch.randn(256, 512)
    npu.matmul(a, w)
    w.data.copy_(torch.randn(256, 512))
    npu.weights_updated()
    assert relative_error(npu.matmul(a, w), SimNpuBackend("fp32").matmul(a, w)) < 1e-5


def test_new_tensor_at_reused_address_is_not_mistaken_for_cached_weights(npu):
    a = torch.randn(64, 256)
    for _ in range(5):
        b = torch.randn(256, 512)  # freed each iteration; allocator may reuse the address
        assert relative_error(npu.matmul(a, b), SimNpuBackend("fp32").matmul(a, b)) < 1e-5


def test_transposed_weight_view_is_cached(npu):
    """nn.Linear reaches the backend as W.t(): a view sharing W's version counter."""
    lin, x = nn.Linear(256, 512), torch.randn(64, 256)
    hits = npu.weight_cache_hits
    with offload(npu):
        lin(x)
        lin(x)
    assert npu.weight_cache_hits == hits + 1


def test_kernel_eviction_and_reload(npu):
    from splitgrad.kernels.matmul import runtime

    rt = runtime()
    old = rt.max_loaded
    rt.max_loaded = 2
    try:
        shapes = [(128, 32 * i, 256) for i in (3, 5, 7, 9)]
        mats = [(torch.randn(M, K), torch.randn(K, N)) for M, K, N in shapes]
        for a, b in [*mats, mats[0]]:  # the first shape is evicted, then reloaded
            assert relative_error(npu.matmul(a, b), SimNpuBackend("fp32").matmul(a, b)) < 1e-5
        assert len(rt.loaded) <= 2
    finally:
        rt.max_loaded = old


def test_lstm_reuses_recurrent_weights(npu):
    from splitgrad import convert

    lstm = convert(nn.LSTM(64, 256))
    hits = npu.weight_cache_hits
    with offload(npu):
        lstm(torch.randn(10, 32, 64))
    assert npu.weight_cache_hits - hits >= 9  # W_hh uploaded once for 10 time steps


def test_process_exits_cleanly_after_npu_use(tmp_path):
    """XRT objects must be released in order at exit, or Windows reports a crash."""
    import subprocess
    import sys

    script = tmp_path / "use_npu.py"
    script.write_text(
        "import torch\n"
        "from splitgrad.backends import NpuBackend\n"
        "b = NpuBackend(min_flops=0)\n"
        "print(b.matmul(torch.randn(8, 8), torch.randn(8, 8)).shape)\n"
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "torch.Size([8, 8])" in result.stdout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU (CUDA/ROCm)")
def test_forward_on_npu_backward_on_gpu(npu):
    """The full idea: forward matmuls on the NPU, loss/backward/optimizer on the GPU."""
    torch.manual_seed(0)
    x = torch.randn(256, 64)
    y = (x[:, :32].sum(dim=1) > 0).long()
    model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 2))
    trainer = SplitTrainer(
        model,
        torch.optim.Adam(model.parameters(), lr=1e-2),
        nn.CrossEntropyLoss(),
        backend=npu,
        device="cuda",
    )
    losses = [trainer.step(x, y) for _ in range(30)]
    assert losses[-1] < 0.6 * losses[0], losses
    assert all(p.device.type == "cuda" and p.grad.device.type == "cuda" for p in model.parameters())
    assert trainer.stats.offloaded_fraction == 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU (CUDA/ROCm)")
def test_gpu_resident_tensors(npu):
    """Inputs on the GPU: rounded to bf16 there, result returned on the GPU."""
    a, w = torch.randn(300, 700, device="cuda"), torch.randn(700, 600, device="cuda")
    hits = npu.weight_cache_hits
    out1 = npu.matmul(a, w)
    out2 = npu.matmul(a * 2, w)  # same weights: no second upload
    assert out1.device.type == "cuda" and out1.dtype == torch.float32
    assert npu.weight_cache_hits == hits + 1
    expected = SimNpuBackend("fp32").matmul(a.cpu(), w.cpu())
    assert relative_error(out1.cpu(), expected) < 1e-5
    assert relative_error(out2.cpu(), 2 * expected) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU (CUDA/ROCm)")
def test_pipelined_npu_forward_gpu_backward(npu):
    from splitgrad import PipelinedSplitTrainer

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 2))
    data = []
    for _ in range(10):
        x = torch.randn(128, 64)
        data.append((x, (x[:, :32].sum(dim=1) > 0).long()))
    trainer = PipelinedSplitTrainer(
        model,
        torch.optim.Adam(model.parameters(), lr=1e-2),
        nn.CrossEntropyLoss(),
        backend=npu,
        device="cuda",
    )
    losses = []
    for _ in range(3):
        losses += list(trainer.run(data))
    assert sum(losses[-5:]) / 5 < 0.6 * sum(losses[:5]) / 5, losses
    assert trainer.stats.offloaded_fraction == 1.0


def test_concurrent_use_from_two_threads(npu):
    """The pipelined trainer uses the NPU from a worker while the main thread invalidates."""
    import threading

    errors = []
    sim = SimNpuBackend("fp32")
    stop = threading.Event()

    def invalidate():
        while not stop.is_set():
            npu.weights_updated()

    def compute(seed):
        g = torch.Generator().manual_seed(seed)
        try:
            for i in range(20):
                k = 32 * (1 + (i % 4))  # several shapes: kernel loads during invalidation
                a, b = torch.randn(64, k, generator=g), torch.randn(k, 256, generator=g)
                if relative_error(npu.matmul(a, b), sim.matmul(a, b)) > 1e-5:
                    errors.append("wrong result")
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(repr(exc))

    side = threading.Thread(target=invalidate)
    workers = [threading.Thread(target=compute, args=(s,)) for s in range(2)]
    side.start()
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    stop.set()
    side.join()
    assert errors == []


# -- batched matmul in one launch ------------------------------------------------


@pytest.mark.parametrize(
    "shape",
    [(3, 64, 64, 200), (256, 49, 16, 49), (8, 128, 256, 512), (70, 100, 40, 90), (2, 3000, 64, 64)],
)
def test_bmm_matches_emulation(npu, shape):
    """Attention-like batches, a batch larger than one chunk, and matrices too big to stack."""
    B, M, K, N = shape
    a, b = torch.randn(B, M, K), torch.randn(B, K, N)
    assert relative_error(npu.matmul(a, b), SimNpuBackend("fp32").matmul(a, b)) < 1e-5


def test_bmm_uses_one_launch_per_chunk(npu):
    a, b = torch.randn(64, 49, 16), torch.randn(64, 16, 49)
    npu.matmul(a, b)  # compile and load
    before = npu.launches
    npu.matmul(a, b)
    assert npu.launches - before == 1
    assert npu.compiled_batched_shapes


def test_attention_on_npu_matches_pytorch(npu):
    q, k, v = (torch.randn(4, 4, 49, 16) for _ in range(3))
    with offload(npu) as mode:
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    assert relative_error(out, torch.nn.functional.scaled_dot_product_attention(q, k, v)) < 2e-2
    assert mode.stats.offloaded["bmm"] >= 2


# -- element-wise kernels -----------------------------------------------------------

ELTWISE = OffloadPolicy(elementwise={"gelu", "softmax", "layer_norm"})


@pytest.mark.parametrize("shape", [(64, 300), (5000,), (3, 7, 130)])
def test_gelu_kernel(npu, shape):
    x = torch.randn(*shape) * 3
    out = npu.elementwise("gelu", x)
    assert out.shape == x.shape and out.dtype == x.dtype
    assert (out - torch.nn.functional.gelu(x, approximate="tanh")).abs().max() < 5e-2


@pytest.mark.parametrize("shape", [(64, 49), (3, 5, 128), (10, 1024), (7, 1)])
def test_softmax_kernel(npu, shape):
    x = torch.randn(*shape) * 3
    out = npu.elementwise("softmax", x)
    assert (out - torch.softmax(x, -1)).abs().max() < 2e-2
    torch.testing.assert_close(out.sum(-1), torch.ones(shape[:-1]), atol=1e-2, rtol=0)


@pytest.mark.parametrize("shape", [(3136, 64), (10, 256), (5, 7, 1024)])
def test_layer_norm_kernel(npu, shape):
    x = torch.randn(*shape) * 2 + 1
    out = npu.elementwise("layer_norm", x)
    assert (out - torch.nn.functional.layer_norm(x, shape[-1:])).abs().max() < 1e-4


def test_unsupported_elementwise_shapes(npu):
    assert not npu.supports_elementwise("softmax", torch.randn(2, 2048))
    assert not npu.supports_elementwise("layer_norm", torch.randn(2, 10))
    assert not npu.supports_elementwise("layer_norm", torch.randn(2, 4096))


def test_transformer_with_everything_on_npu(npu):
    torch.manual_seed(0)
    layer = nn.TransformerEncoderLayer(
        64, 4, 128, dropout=0.0, activation="gelu", batch_first=True
    ).eval()
    x = torch.randn(8, 49, 64)
    with torch.no_grad():
        expected = layer(x)
        with offload(npu, ELTWISE) as mode:
            actual = layer(x)
    assert relative_error(actual, expected) < 5e-2
    for op in ("gelu", "softmax", "layer_norm", "bmm"):
        assert mode.stats.offloaded[op] > 0, op


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU (CUDA/ROCm)")
def test_transformer_trains_npu_elementwise_gpu_backward(npu):
    torch.manual_seed(0)
    layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, activation="gelu", batch_first=True)
    model = nn.Sequential(nn.Linear(8, 64), layer, nn.Flatten(), nn.Linear(64 * 6, 2))
    x = torch.randn(64, 6, 8)
    y = (x[:, :, 0].sum(1) > 0).long()
    trainer = SplitTrainer(
        model,
        torch.optim.Adam(model.parameters(), lr=3e-3),
        nn.CrossEntropyLoss(),
        backend=npu,
        device="cuda",
        policy=ELTWISE,
    )
    losses = [trainer.step(x, y) for _ in range(30)]
    assert losses[-1] < 0.6 * losses[0], losses
