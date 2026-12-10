"""Local training and evaluation."""

from feddiff.training.evaluate import EvalResult, evaluate, probe_vector
from feddiff.training.local import LocalResult, TrainingError, build_optimizer, train_local

__all__ = [
    "EvalResult",
    "LocalResult",
    "TrainingError",
    "build_optimizer",
    "evaluate",
    "probe_vector",
    "train_local",
]
