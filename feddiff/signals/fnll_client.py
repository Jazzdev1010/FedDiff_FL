"""Client-side statistics for FedCorr and FedNoRo. Pure NumPy, laptop-testable.

Kept apart from `feddiff/federated/fnll.py` (which holds the server-side scoring) because
these run inside a Ray actor on the client's own private data, and the boundary between
"what a client computes about itself" and "what the server does with it" is exactly the
trust boundary the experiment is about.

Nothing here is trustworthy in an adversarial setting. A client controls its own data and
could report any number it liked. FedCorr and FedNoRo were built on the assumption that it
would not, and that assumption is what running them under attack tests.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def per_class_loss(losses: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Mean loss per class, NaN for classes this client does not hold.

    NaN rather than 0 is load-bearing. Under Dirichlet alpha = 0.5 (D-014) most clients
    hold only a few classes, and a zero would read as "this client finds that class
    easy" - making a client with narrow data look uniformly excellent and inverting the
    detection. The server averages over present classes only.
    """
    out = np.full(num_classes, np.nan, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    losses = np.asarray(losses, dtype=np.float64)
    for c in range(num_classes):
        mask = labels == c
        if mask.any():
            out[c] = float(losses[mask].mean())
    return out


def lid_from_probs(probs: np.ndarray, k: int = 20, max_samples: int = 2000, seed: int = 0) -> float:
    """Mean LID of this client's predictions, FedCorr's noisy-client statistic.

    Computed in the SOFTMAX output space - FedCorr's "prediction subspace" - not on the
    penultimate features. A mislabelled sample is one whose prediction sits away from the
    predictions of its neighbours.

    `max_samples` caps the pairwise distance matrix. LID needs an O(n^2) neighbour search
    and a client can hold several thousand samples; at 2000 that is a 4M-entry matrix per
    client per round, which is affordable, and beyond it the mean LID is already stable.
    Subsampling is seeded so a client's statistic is reproducible.
    """
    from feddiff.federated.fnll import lid_scores

    x = np.asarray(probs, dtype=np.float64)
    if len(x) > max_samples:
        rng = np.random.default_rng(seed)
        x = x[rng.choice(len(x), size=max_samples, replace=False)]

    values = lid_scores(x, k=k)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")
