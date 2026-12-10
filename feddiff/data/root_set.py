"""Server-side clean root set.

DECISIONS.md D-006 (permitted) and D-018 (100 samples, class-balanced).
Reference: Cao et al., FLTrust, NDSS 2021, arXiv:2012.13995.

The root set is carved out of the *training* split before any client partition happens,
and the carved indices are then removed from the pool. This ordering matters: if the root
set were sampled from the full training set without removal, the same images would appear
both in a client's local data and in the server's trusted reference, which is data leakage
and would inflate every Tier 2 signal.

`carve_root_set` therefore returns both halves and asserts they are disjoint.
"""

from __future__ import annotations

import numpy as np


class RootSetError(Exception):
    """Raised when a valid root set cannot be constructed."""


def carve_root_set(
    labels: np.ndarray,
    size: int,
    num_classes: int,
    rng: np.random.Generator,
    class_balanced: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Split training indices into (root_set, remaining).

    The root set always uses **clean** labels — that is the whole point of it. Callers must
    pass the clean label array here, never a CIFAR-N noisy one.
    """
    labels = np.asarray(labels)
    n = len(labels)
    if size <= 0:
        raise ValueError(f"root set size must be > 0, got {size}")
    if size >= n:
        raise RootSetError(f"root set of {size} leaves nothing for {n} training samples")

    if class_balanced:
        per_class, remainder = divmod(size, num_classes)
        if per_class == 0:
            raise RootSetError(
                f"class_balanced root set of {size} cannot cover {num_classes} classes"
            )
        chosen: list[np.ndarray] = []
        for c in range(num_classes):
            pool = np.where(labels == c)[0]
            take = per_class + (1 if c < remainder else 0)
            if len(pool) < take:
                raise RootSetError(
                    f"class {c} has {len(pool)} samples, need {take} for the root set"
                )
            chosen.append(rng.choice(pool, size=take, replace=False))
        root_idx = np.concatenate(chosen)
    else:
        root_idx = rng.choice(n, size=size, replace=False)

    rng.shuffle(root_idx)
    mask = np.ones(n, dtype=bool)
    mask[root_idx] = False
    remaining_idx = np.where(mask)[0]

    assert_disjoint(root_idx, remaining_idx, "root set", "client pool")
    if len(root_idx) + len(remaining_idx) != n:
        raise RootSetError("root set carve did not preserve the total sample count")

    return root_idx, remaining_idx


def assert_disjoint(a: np.ndarray, b: np.ndarray, name_a: str, name_b: str) -> None:
    """Fail loudly on any overlap. Silent leakage is the failure mode AGENT.md warns about."""
    overlap = np.intersect1d(a, b)
    if len(overlap):
        raise RootSetError(
            f"{name_a} and {name_b} overlap in {len(overlap)} indices "
            f"(first few: {overlap[:5].tolist()}) — this is data leakage"
        )


def assert_root_set_isolated(
    root_idx: np.ndarray,
    client_partitions: list[np.ndarray],
) -> None:
    """Check the root set against every client partition.

    Called after partitioning as a belt-and-braces check: `carve_root_set` already
    guarantees this, but the partition step is where an indexing mistake would show up.
    """
    for client_id, part in enumerate(client_partitions):
        assert_disjoint(root_idx, part, "root set", f"client {client_id}")
