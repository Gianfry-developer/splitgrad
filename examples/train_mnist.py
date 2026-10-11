"""Train MLP / CNN / LSTM / Transformer on MNIST with the forward pass offloaded.

Examples:
    python examples/train_mnist.py --model mlp --backend sim
    python examples/train_mnist.py --model lstm --backend reference --epochs 2
    python examples/train_mnist.py --model cnn --backend npu --device cuda --min-flops 0

``--backend``: ``npu`` (real NPU, IRON environment), ``sim`` (bf16 emulation),
``reference`` (exact fp32 baseline), ``auto``.
``--device``: where backward and optimizer run (``cpu``, ``cuda`` = NVIDIA or
AMD ROCm GPU, ``auto``...). Requires ``pip install torchvision``.
"""

from __future__ import annotations

import argparse
import time

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import splitgrad
from splitgrad.models import MODELS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=MODELS, default="mlp")
    parser.add_argument("--backend", default="sim", help="npu | sim | reference | auto")
    parser.add_argument("--device", default="cpu", help="backward device: cpu, cuda, auto...")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--min-flops",
        type=int,
        default=None,
        help="npu backend only: smallest matmul sent to the NPU (0 = all; default: break-even)",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train = datasets.MNIST("data", train=True, download=True, transform=tf)
    test = datasets.MNIST("data", train=False, download=True, transform=tf)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test, batch_size=512)

    model = MODELS[args.model]()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    backend = args.backend
    if backend == "npu" and args.min_flops is not None:
        from splitgrad.backends import NpuBackend

        backend = NpuBackend(min_flops=args.min_flops)
    trainer = splitgrad.SplitTrainer(
        model, optimizer, nn.CrossEntropyLoss(), backend=backend, device=args.device
    )
    print(f"model={args.model} backend={trainer.backend} device={trainer.device}")

    start = time.perf_counter()
    for epoch in range(args.epochs):
        for i, (x, y) in enumerate(train_loader):
            loss = trainer.step(x, y)
            if i % 200 == 0:
                print(f"epoch {epoch} step {i:4d} loss {loss:.4f}")

    correct = 0
    for x, y in test_loader:
        correct += (trainer.predict(x).argmax(dim=1).cpu() == y).sum().item()
    accuracy = correct / len(test)

    print(f"test accuracy: {accuracy:.4f}  time: {time.perf_counter() - start:.1f}s")
    print("ms per phase:", {k: round(v, 2) for k, v in trainer.timer.mean_ms().items()})
    print(trainer.stats.summary())


if __name__ == "__main__":
    main()
