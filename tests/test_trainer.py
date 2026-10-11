"""End-to-end: every architecture family trains with the sim (bf16) backend."""

import pytest
import torch
from torch import nn

from splitgrad import SplitTrainer


class LSTMClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(4, 16, batch_first=True)
        self.head = nn.Linear(16, 2)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(4, 32)
        layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Linear(32, 2)

    def forward(self, x):
        return self.head(self.encoder(self.embed(x)).mean(dim=1))


def _sequence_data(n=64):
    x = torch.randn(n, 6, 4)
    y = (x[:, :, 0].sum(dim=1) > 0).long()
    return x, y


def _image_data(n=64):
    x = torch.randn(n, 1, 8, 8)
    y = (x[:, :, :4].mean(dim=(1, 2, 3)) > x[:, :, 4:].mean(dim=(1, 2, 3))).long()
    return x, y


def _flat_data(n=64):
    x = torch.randn(n, 10)
    y = (x[:, :5].sum(dim=1) > 0).long()
    return x, y


MODELS = {
    "mlp": (lambda: nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2)), _flat_data),
    "cnn": (
        lambda: nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(8 * 4 * 4, 2),
        ),
        _image_data,
    ),
    "lstm": (LSTMClassifier, _sequence_data),
    "transformer": (TinyTransformer, _sequence_data),
}


@pytest.mark.parametrize("name", MODELS)
def test_architecture_trains_with_forward_offloaded(name):
    build, data = MODELS[name]
    model = build()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    trainer = SplitTrainer(model, optimizer, nn.CrossEntropyLoss(), backend="sim", device="cpu")
    x, y = data()

    losses = [trainer.step(x, y) for _ in range(40)]

    assert losses[-1] < 0.6 * losses[0], losses
    assert trainer.stats.offloaded_fraction == 1.0  # every matmul FLOP went to the backend
    assert set(trainer.timer.mean_ms()) == {
        "forward",
        "loss",
        "backward",
        "optimizer",
        "weight_sync",
    }


def test_sim_training_tracks_exact_training():
    """The core claim: bf16 forward + fp32 backward/master weights ~ fp32 training."""
    x, y = _flat_data(256)
    final = {}
    for backend in ("reference", "sim"):
        torch.manual_seed(1)
        model = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 2))
        trainer = SplitTrainer(
            model,
            torch.optim.SGD(model.parameters(), lr=0.1),
            nn.CrossEntropyLoss(),
            backend=backend,
            device="cpu",
        )
        for _ in range(100):
            loss = trainer.step(x, y)
        final[backend] = loss
    assert abs(final["sim"] - final["reference"]) < 0.02, final


def test_predict_and_mapping_inputs():
    class Named(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(3, 2)

        def forward(self, features):
            return self.lin(features)

    model = Named()
    trainer = SplitTrainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        nn.MSELoss(),
        backend="sim",
        device="cpu",
    )
    x = torch.randn(4, 3)
    trainer.step({"features": x}, torch.zeros(4, 2))
    assert trainer.predict({"features": x}).shape == (4, 2)


def test_dropout_embedding_batchnorm_model_trains():
    """Layers that stay on the device (dropout, embedding, batchnorm) mix with offloaded ones."""

    class Mixed(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(50, 16)
            self.net = nn.Sequential(
                nn.Linear(16 * 6, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(64, 2),
            )

        def forward(self, tokens):
            return self.net(self.emb(tokens).flatten(1))

    torch.manual_seed(0)
    tokens = torch.randint(0, 50, (128, 6))
    y = (tokens[:, 0] > 25).long()
    model = Mixed()
    trainer = SplitTrainer(
        model,
        torch.optim.Adam(model.parameters(), lr=1e-2),
        nn.CrossEntropyLoss(),
        backend="sim",
        device="cpu",
    )
    losses = [trainer.step(tokens, y) for _ in range(40)]
    assert losses[-1] < 0.5 * losses[0], losses
    assert trainer.stats.offloaded_fraction == 1.0
    assert trainer.predict(tokens).shape == (128, 2)


def test_native_baseline_intercepts_nothing():
    """backend=None: plain PyTorch, layers not converted, same training."""
    torch.manual_seed(0)
    model = LSTMClassifier()
    trainer = SplitTrainer(
        model,
        torch.optim.Adam(model.parameters(), lr=1e-2),
        nn.CrossEntropyLoss(),
        backend=None,
        device="cpu",
    )
    assert isinstance(trainer.model.rnn, nn.LSTM)  # not converted
    x, y = _sequence_data()
    losses = [trainer.step(x, y) for _ in range(40)]
    assert losses[-1] < 0.6 * losses[0]
    assert not trainer.stats.offloaded and not trainer.stats.fallback
    assert trainer.predict(x).shape == (64, 2)


def test_native_baseline_pipelined():
    from splitgrad import PipelinedSplitTrainer

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
    trainer = PipelinedSplitTrainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        nn.CrossEntropyLoss(),
        backend=None,
        device="cpu",
    )
    x, y = _flat_data()
    assert len(list(trainer.run([(x, y)] * 5))) == 5
