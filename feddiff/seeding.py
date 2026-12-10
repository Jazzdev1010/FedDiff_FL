"""Reproducibility.

Federated results are only credible across multiple seeds (plan.md §7), so seeding has to
be exhaustive and it has to be recorded. Every RNG that can affect a run is set here, and
the values land in the run manifest.

Note on determinism: `deterministic=True` disables cuDNN autotuning and forces
deterministic kernels. It costs speed but makes a run bit-reproducible. Keep it on for
anything whose numbers go in the paper.
"""

from __future__ import annotations

import os
import random

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - laptop without torch
    # The laptop is edit-and-validate only (WORKFLOW.md), so `--dry-run` must work
    # without a deep learning stack. Anything that actually trains imports torch
    # directly and will fail loudly there instead.
    torch = None  # type: ignore[assignment]


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (CPU + all CUDA devices).

    Torch seeding is skipped when torch is not installed, so config validation
    still works on a machine without it.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if torch is None:
        return

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Required for deterministic matmul on CUDA >= 10.2.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except (AttributeError, RuntimeError):
            # Older torch, or an op with no deterministic implementation.
            pass
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    """DataLoader worker seeding.

    Pass as ``DataLoader(..., worker_init_fn=seed_worker)``. Without this, each worker
    process gets its own unseeded NumPy state and augmentation becomes irreproducible.
    """
    if torch is None:
        raise RuntimeError("seed_worker requires torch")
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def client_seed(base_seed: int, round_idx: int, client_id: int) -> int:
    """Deterministic per-client, per-round seed.

    Client sampling, local shuffling and augmentation must be reproducible *per client*,
    not just globally — otherwise re-running a single client for debugging gives different
    numbers than it did inside the full run.
    """
    return (base_seed * 1_000_003 + round_idx * 10_007 + client_id) % (2**31 - 1)
