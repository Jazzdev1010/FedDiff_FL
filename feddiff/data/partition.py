"""Dirichlet non-IID partitioning.

See DECISIONS.md D-004 (scheme) and D-014 (alpha = 0.5 main).
Reference: Hsu, Qi & Brown, arXiv:1909.06335.

Pure NumPy on purpose — no torch import — so this runs and is tested on the laptop.

The construction: for each class c, draw p ~ Dirichlet(alpha * 1_K) over the K clients and
split class c's indices among them in those proportions. Small alpha concentrates each
class on few clients (severe non-IID); large alpha spreads it evenly (approaches IID).
"""

from __future__ import annotations

import numpy as np


class PartitionError(Exception):
    """Raised when no acceptable partition could be produced."""


def dirichlet_partition(
    labels: np.ndarray,
    num_clients: int,
    alpha: float,
    rng: np.random.Generator,
    min_samples_per_client: int = 10,
    max_attempts: int = 100,
) -> list[np.ndarray]:
    """Split indices of `labels` across `num_clients` with Dirichlet skew.

    Returns a list of index arrays, one per client, disjoint and covering every index.

    Retries until every client has at least `min_samples_per_client`. With small alpha and
    many clients this can be genuinely infeasible, so it raises rather than looping forever
    or silently returning an empty client — an empty client would corrupt the population
    assignment downstream.
    """
    if num_clients < 1:
        raise ValueError(f"num_clients must be >= 1, got {num_clients}")
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")

    labels = np.asarray(labels)
    n = len(labels)
    if n < num_clients * min_samples_per_client:
        raise PartitionError(
            f"{n} samples cannot give {num_clients} clients "
            f"{min_samples_per_client} each (needs {num_clients * min_samples_per_client})"
        )

    classes = np.unique(labels)

    for attempt in range(max_attempts):
        buckets: list[list[np.ndarray]] = [[] for _ in range(num_clients)]

        for c in classes:
            idx = np.where(labels == c)[0]
            rng.shuffle(idx)
            proportions = rng.dirichlet(np.repeat(alpha, num_clients))
            # cumulative split points, dropping the final one (np.split semantics)
            cuts = (np.cumsum(proportions) * len(idx)).astype(int)[:-1]
            for client_id, chunk in enumerate(np.split(idx, cuts)):
                buckets[client_id].append(chunk)

        parts = [
            np.concatenate(b) if b else np.array([], dtype=np.int64) for b in buckets
        ]
        smallest = min(len(p) for p in parts)
        if smallest >= min_samples_per_client:
            for p in parts:
                rng.shuffle(p)
            _assert_valid_partition(parts, n)
            return parts

    raise PartitionError(
        f"could not partition {n} samples into {num_clients} clients with "
        f"alpha={alpha} and min_samples_per_client={min_samples_per_client} "
        f"after {max_attempts} attempts (smallest client had {smallest}). "
        f"Raise alpha, lower min_samples_per_client, or use fewer clients."
    )


def iid_partition(
    labels: np.ndarray,
    num_clients: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Uniform random split. Useful as a control that removes non-IID as a confound."""
    idx = np.arange(len(labels))
    rng.shuffle(idx)
    parts = np.array_split(idx, num_clients)
    _assert_valid_partition(parts, len(labels))
    return [np.asarray(p) for p in parts]


def _assert_valid_partition(parts: list[np.ndarray], n: int) -> None:
    """A partition must be disjoint and cover everything. Silent overlap would leak data."""
    total = sum(len(p) for p in parts)
    if total != n:
        raise PartitionError(f"partition covers {total} indices, expected {n}")
    seen = np.concatenate(parts) if parts else np.array([], dtype=np.int64)
    if len(np.unique(seen)) != n:
        raise PartitionError("partition contains duplicate indices — clients would share data")


def partition_summary(
    parts: list[np.ndarray],
    labels: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Client x class count matrix. Feeds the diagnostic plot required by plan.md Phase 2."""
    summary = np.zeros((len(parts), num_classes), dtype=np.int64)
    for client_id, idx in enumerate(parts):
        if len(idx) == 0:
            continue
        values, counts = np.unique(labels[idx], return_counts=True)
        summary[client_id, values] = counts
    return summary
