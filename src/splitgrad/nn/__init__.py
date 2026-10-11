"""Model conversion and NPU-friendly layer implementations."""

from splitgrad.nn.convert import convert
from splitgrad.nn.recurrent import DecomposedRNN

__all__ = ["DecomposedRNN", "convert"]
