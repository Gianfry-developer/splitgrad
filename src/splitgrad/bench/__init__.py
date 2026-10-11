"""Benchmark harness: real public datasets, full training and test, every
hardware configuration, everything logged to MLflow (errors included).

- :mod:`splitgrad.bench.datasets` — MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100
- :mod:`splitgrad.bench.configs`  — hardware configurations and their environments
- :mod:`splitgrad.bench.run`      — one training run (``python -m splitgrad.bench.run``)
- :mod:`splitgrad.bench.suite`    — many runs, each in its own process (``... .suite``)
- :mod:`splitgrad.bench.report`   — tables from the MLflow store (``... .report``)

Requires ``torchvision`` and ``mlflow``.
"""
