"""splitgrad: forward pass on the AMD NPU, backward pass on GPU/CPU, on top of PyTorch."""

from splitgrad.backends import Backend, available_backends, get_backend
from splitgrad.device import resolve_device
from splitgrad.nn import convert
from splitgrad.offload import OffloadMode, OffloadPolicy, OffloadStats, offload
from splitgrad.profiling import PhaseTimer
from splitgrad.train import PipelinedSplitTrainer, SplitTrainer

__version__ = "0.1.0.dev0"

__all__ = [
    "Backend",
    "OffloadMode",
    "OffloadPolicy",
    "OffloadStats",
    "PhaseTimer",
    "PipelinedSplitTrainer",
    "SplitTrainer",
    "__version__",
    "available_backends",
    "convert",
    "get_backend",
    "offload",
    "resolve_device",
]
