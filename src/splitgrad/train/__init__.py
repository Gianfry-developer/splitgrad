"""Training loops."""

from splitgrad.train.pipelined import PipelinedSplitTrainer
from splitgrad.train.trainer import SplitTrainer

__all__ = ["PipelinedSplitTrainer", "SplitTrainer"]
