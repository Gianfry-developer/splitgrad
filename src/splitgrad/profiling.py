"""Wall-clock timing of the phases of a training step."""

from __future__ import annotations

import contextlib
import time
from collections import defaultdict
from collections.abc import Iterator

import torch

from splitgrad.device import synchronize


class PhaseTimer:
    """Accumulates the time spent in each named phase.

    The device is synchronised at the end of each phase, otherwise
    asynchronous GPUs would make timings meaningless.
    """

    def __init__(self, device: torch.device | None = None) -> None:
        self.device = device
        self.totals: dict[str, float] = defaultdict(float)
        self.counts: dict[str, int] = defaultdict(int)

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            if self.device is not None:
                synchronize(self.device)
            self.totals[name] += time.perf_counter() - start
            self.counts[name] += 1

    def mean_ms(self) -> dict[str, float]:
        """Average milliseconds per call, by phase."""
        return {k: 1000 * self.totals[k] / self.counts[k] for k in self.totals}

    def reset(self) -> None:
        self.totals.clear()
        self.counts.clear()
