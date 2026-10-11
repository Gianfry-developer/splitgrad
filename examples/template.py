"""Template: train your own network with splitgrad.

Copy this file and edit the three sections marked ``EDIT``: model, data, loss.
Everything else (backend/device selection, training loop, pipelining,
evaluation, statistics, saving) already works.

Runs as-is on synthetic data:
    python examples/template.py                                  # auto backend/device
    python examples/template.py --backend sim --device cpu       # no NPU needed
    python examples/template.py --backend npu --device cuda --pipelined
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import splitgrad
from splitgrad.backends import NpuBackend

# --- EDIT 1: the model ------------------------------------------------------
# Any nn.Module works. Layers whose matmuls reach the NPU without changes:
# nn.Linear, nn.Conv1d/2d, nn.MultiheadAttention / Transformer layers,
# F.scaled_dot_product_attention; nn.RNN/LSTM/GRU are converted automatically.


class MyNetwork(nn.Module):
    def __init__(self, in_features: int = 32, hidden: int = 128, num_classes: int = 4) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


# --- EDIT 2: the data ---------------------------------------------------------
# Return two DataLoaders yielding (inputs, targets). Inputs can also be a tuple
# (passed as model(*inputs)) or a dict (passed as model(**inputs)).


def make_loaders(batch_size: int) -> tuple[DataLoader, DataLoader]:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4096, 32, generator=g)
    centers = torch.randn(4, 32, generator=g) * 2
    y = torch.cdist(x, centers).argmin(dim=1)  # 4 separable classes
    train = TensorDataset(x[:3584], y[:3584])
    test = TensorDataset(x[3584:], y[3584:])
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=g),
        DataLoader(test, batch_size=512),
    )


# --- EDIT 3: loss and metric ----------------------------------------------------

loss_fn = nn.CrossEntropyLoss()


def metric(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    """Number of correct predictions in the batch."""
    return (outputs.argmax(dim=1).cpu() == targets.cpu()).sum().item()


# --- no changes needed below ----------------------------------------------------


def main(argv: Sequence[str] | None = None) -> float:
    parser = argparse.ArgumentParser(description="Train a network with splitgrad")
    parser.add_argument("--backend", default="auto", help="npu | sim | reference | auto")
    parser.add_argument("--device", default="auto", help="backward device: cpu, cuda, auto...")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pipelined", action="store_true", help="overlap forward k+1 / backward k")
    parser.add_argument(
        "--min-flops", type=int, default=None, help="npu: smallest offloaded matmul"
    )
    parser.add_argument("--save", default=None, help="path for the trained state_dict")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    train_loader, test_loader = make_loaders(args.batch_size)
    model = MyNetwork()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    backend = args.backend
    if backend == "npu" and args.min_flops is not None:
        backend = NpuBackend(min_flops=args.min_flops)
    trainer_cls = splitgrad.PipelinedSplitTrainer if args.pipelined else splitgrad.SplitTrainer
    trainer = trainer_cls(model, optimizer, loss_fn, backend=backend, device=args.device)
    print(f"backend={trainer.backend} device={trainer.device} pipelined={args.pipelined}")

    for epoch in range(args.epochs):
        if args.pipelined:
            losses = list(trainer.run(train_loader))
        else:
            losses = [trainer.step(x, y) for x, y in train_loader]
        print(f"epoch {epoch}: mean loss {sum(losses) / len(losses):.4f}")

    correct = total = 0
    for x, y in test_loader:
        correct += metric(trainer.predict(x), y)
        total += len(y)
    accuracy = correct / total
    print(f"test accuracy: {accuracy:.4f}")
    print("ms per phase:", {k: round(v, 2) for k, v in trainer.timer.mean_ms().items()})
    print(trainer.stats.summary())

    if args.save:
        # Same keys as the original model (converted layers share names), so the
        # file loads into MyNetwork() with plain PyTorch, with or without splitgrad.
        torch.save(trainer.model.state_dict(), args.save)
        print(f"saved {args.save}")
    return accuracy


if __name__ == "__main__":
    main()
