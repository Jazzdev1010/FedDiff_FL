"""Robust aggregation rules — pure NumPy, no torch and no Flower.

Deliberately separated from `defenses.py`, which holds the Strategy subclasses. The
algorithms here are just array maths, so keeping them import-light means they are testable
on the laptop (which has no torch, see WORKFLOW.md) rather than only on the GPU server.
That matters: these rules are where a subtle indexing or axis error would silently corrupt
every result, and the sooner they can be exercised the better.

References
----------
Trimmed Mean / Median : Yin, Chen, Ramchandran & Bartlett, ICML 2018, arXiv:1803.01498
Krum / Multi-Krum     : Blanchard, El Mhamdi, Guerraoui & Stainer, NeurIPS 2017
"""

from __future__ import annotations

import numpy as np

# A client update is a list of per-tensor arrays, matching Flower's NDArrays.
Delta = list


# ---------------------------------------------------------------------------
# Coordinate-wise rules
# ---------------------------------------------------------------------------


def trim_count(n_clients: int, ratio: float) -> int:
    """How many clients to drop from EACH tail.

    Clamped so at least one survives — a ratio near 1 would otherwise trim everything and
    leave `mean` averaging an empty slice.
    """
    k = int(np.floor(ratio * n_clients))
    return int(np.clip(k, 0, max(0, (n_clients - 1) // 2)))


def trimmed_mean(deltas: list[Delta], k: int) -> Delta:
    """Coordinate-wise trimmed mean: drop the k highest and k lowest at every position.

    The sort is across CLIENTS (axis 0), independently per coordinate. A Byzantine client
    can only move a coordinate if it survives the trim there, which bounds its influence
    however extreme its update is.
    """
    n = len(deltas)
    if k <= 0:
        return [np.mean([d[i] for d in deltas], axis=0) for i in range(len(deltas[0]))]

    out: Delta = []
    for i in range(len(deltas[0])):
        ordered = np.sort(np.stack([d[i] for d in deltas]), axis=0)
        out.append(ordered[k : n - k].mean(axis=0))
    return out


def coordinate_median(deltas: list[Delta]) -> Delta:
    """Coordinate-wise median — trimmed_mean at maximum trim, computed directly."""
    return [
        np.median(np.stack([d[i] for d in deltas]), axis=0)
        for i in range(len(deltas[0]))
    ]


def weighted_mean(deltas: list[Delta], weights: np.ndarray) -> Delta:
    """Weighted mean of client deltas. `weights` need not be normalised."""
    weights = np.asarray(weights, dtype=np.float64)
    total = weights.sum()
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    normalised = weights / total
    return [
        sum(w * d[i] for w, d in zip(normalised, deltas))
        for i in range(len(deltas[0]))
    ]


# ---------------------------------------------------------------------------
# Distance-based selection
# ---------------------------------------------------------------------------


def pairwise_sq_distances(deltas: list[Delta]) -> np.ndarray:
    """[n, n] squared Euclidean distances between flattened client updates.

    Accumulated **layer by layer** rather than flattening first. That is a memory
    decision, not a stylistic one: at 100 clients x 11.2 M ResNet-18 parameters a single
    flattened float32 matrix is ~4.5 GB, and the deltas are already resident, so building
    one would roughly double peak memory on a shared GPU box. Accumulating per parameter
    tensor holds at most one layer at a time.

    Uses ||xi - xj||^2 = ||xi||^2 + ||xj||^2 - 2 xi.xj so each layer contributes
    additively to one [n, n] matrix.
    """
    n = len(deltas)
    gram = np.zeros((n, n), dtype=np.float64)
    sq_norms = np.zeros(n, dtype=np.float64)

    for i in range(len(deltas[0])):
        layer = np.stack([d[i].reshape(-1).astype(np.float32) for d in deltas])
        gram += (layer @ layer.T).astype(np.float64)
        sq_norms += np.einsum("ij,ij->i", layer, layer).astype(np.float64)

    dist = sq_norms[:, None] + sq_norms[None, :] - 2.0 * gram
    np.fill_diagonal(dist, 0.0)
    # Float error can push near-zero distances slightly negative.
    return np.maximum(dist, 0.0)


def krum_scores(dist: np.ndarray, n_neighbours: int) -> np.ndarray:
    """Krum score per client: summed squared distance to its closest neighbours.

    A client inside the dense benign cluster has many close neighbours and scores low; an
    outlier scores high. Self-distance is excluded.
    """
    n = dist.shape[0]
    n_neighbours = int(np.clip(n_neighbours, 1, max(1, n - 1)))
    scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        others = np.delete(dist[i], i)
        scores[i] = np.sort(others)[:n_neighbours].sum()
    return scores


def assumed_byzantine(n_clients: int, fraction: float) -> int:
    """f, clamped to Krum's well-definedness bound n >= 2f + 3.

    Clamping rather than raising: a long run must not die because a round happened to
    sample few clients.
    """
    f = int(np.floor(fraction * n_clients))
    return int(np.clip(f, 0, max(0, (n_clients - 3) // 2)))


def multikrum_weights(
    deltas: list[Delta],
    assumed_attacker_fraction: float,
    num_selected: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Multi-Krum selection. Returns (per-client weights, diagnostics).

    Selected clients get weight 1 and are averaged equally — the published rule, which is
    NOT sample-count weighted. Rejected clients get 0.

    `num_selected=1` is plain Krum. `num_selected=None` uses the paper's n - f.
    """
    n = len(deltas)
    if n < 3:
        # Krum is undefined for a handful of clients. Fall back to uniform and say so
        # rather than crashing a multi-hour run.
        return np.ones(n, dtype=np.float64), {"krum": "skipped", "reason": f"only {n} clients"}

    f = assumed_byzantine(n, assumed_attacker_fraction)
    m = n - f if num_selected is None else num_selected
    m = int(np.clip(m, 1, n))

    dist = pairwise_sq_distances(deltas)
    scores = krum_scores(dist, n_neighbours=max(1, n - f - 2))

    keep = np.argsort(scores)[:m]
    weights = np.zeros(n, dtype=np.float64)
    weights[keep] = 1.0

    return weights, {
        "krum_f": int(f),
        "krum_selected": int(m),
        "krum_best_score": float(scores[keep[0]]),
        "krum_worst_kept_score": float(scores[keep[-1]]),
    }


# ---------------------------------------------------------------------------
# FLTrust (Cao et al., NDSS 2021, arXiv:2012.13995)
# ---------------------------------------------------------------------------


def flatten(delta: Delta) -> np.ndarray:
    """One long float32 vector from a per-tensor update."""
    return np.concatenate([p.reshape(-1).astype(np.float32) for p in delta])


def fltrust_scores(
    deltas: list[Delta],
    server_delta: Delta,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Trust scores and magnitude-normalising factors.

    FLTrust bootstraps trust from a small clean root dataset held by the server. The server
    trains on it to obtain its own update g0, then scores each client by directional
    agreement with that reference:

        TS_i = ReLU( cos(g_i, g0) )

    A client pointing away from the server's direction scores 0 and is excluded. Because
    cosine ignores magnitude, each update is additionally rescaled to the server update's
    norm, which is what stops a scaled-up malicious update from dominating:

        scale_i = ||g0|| / ||g_i||

    Returns (trust scores, scale factors, diagnostics).

    NOTE: this is the defense that defines the root-set assumption FedDiff also adopts
    (D-006/D-018), so it is the mandatory comparison for that assumption.
    """
    g0 = flatten(server_delta)
    n0 = float(np.linalg.norm(g0))

    n = len(deltas)
    trust = np.zeros(n, dtype=np.float64)
    scale = np.ones(n, dtype=np.float64)

    if n0 < 1e-12:
        # The server update is zero - typically the root set is degenerate or the model has
        # converged. Fall back to uniform rather than dividing by zero.
        return np.ones(n, dtype=np.float64), scale, {
            "fltrust": "skipped", "reason": "server update has zero norm"
        }

    for i, delta in enumerate(deltas):
        gi = flatten(delta)
        ni = float(np.linalg.norm(gi))
        if ni < 1e-12:
            continue                       # a client that moved nothing contributes nothing
        cos = float(np.dot(gi, g0) / (ni * n0))
        trust[i] = max(0.0, cos)           # ReLU
        scale[i] = n0 / ni

    return trust, scale, {
        "fltrust_server_norm": n0,
        "fltrust_n_zeroed": int((trust <= 0).sum()),
        "fltrust_mean_trust": float(trust.mean()),
    }


# ---------------------------------------------------------------------------
# FLDetector (Zhang et al., KDD 2022, arXiv:2207.09209)
# ---------------------------------------------------------------------------


def _two_loop(s_list: list[np.ndarray], y_list: list[np.ndarray], vector: np.ndarray) -> np.ndarray:
    """L-BFGS two-loop recursion. Returns the INVERSE-Hessian product, H^-1 v.

    This is the standard form, used in optimisation to get a search direction. Note the
    direction: given pairs with y = H s, it reconstructs H^-1 v, not H v.
    """
    if not s_list:
        return np.zeros_like(vector)

    m = len(s_list)
    alpha = np.zeros(m, dtype=np.float64)
    q = vector.astype(np.float64, copy=True)

    rho = []
    for s, y in zip(s_list, y_list):
        denom = float(np.dot(y, s))
        rho.append(1.0 / denom if abs(denom) > 1e-12 else 0.0)

    for i in reversed(range(m)):
        if rho[i] == 0.0:
            continue
        alpha[i] = rho[i] * float(np.dot(s_list[i], q))
        q -= alpha[i] * y_list[i]

    # initial Hessian scaling, gamma = s.y / y.y
    s_last, y_last = s_list[-1], y_list[-1]
    yy = float(np.dot(y_last, y_last))
    gamma = float(np.dot(s_last, y_last)) / yy if yy > 1e-12 else 1.0
    r = gamma * q

    for i in range(m):
        if rho[i] == 0.0:
            continue
        beta = rho[i] * float(np.dot(y_list[i], r))
        r += s_list[i] * (alpha[i] - beta)

    return r


def lbfgs_hvp(
    weight_diffs: list[np.ndarray],
    update_diffs: list[np.ndarray],
    vector: np.ndarray,
) -> np.ndarray:
    """Approximate H·v — the DIRECT Hessian product — from L-BFGS history.

    FLDetector predicts what a client's next update should be, from its own history, via
    the Cauchy mean value theorem:

        g_hat_i^t = g_i^(t-1) + H^t (w^t - w^(t-1))

    which needs H, not H^-1. The two-loop recursion natively gives the inverse.

    The fix uses BFGS duality: the recursion built from pairs (s, y) approximates H^-1,
    so the same recursion fed the SWAPPED pairs (y, s) approximates H. Concretely, if
    y = H s then feeding (s' = y, y' = s) describes an operator H' with s = H' y, i.e.
    H' = H^-1, and the recursion returns (H')^-1 v = H v.

    Getting this backwards is not a subtle inaccuracy: it inverts the curvature, so the
    prediction is wrong by a factor of roughly the squared curvature and the suspicion
    score becomes meaningless. `test_lbfgs_recovers_a_scalar_hessian` guards it.

    The true Hessian is never formed. At 100 clients x 11 M parameters that is what makes
    the method affordable at all.
    """
    return _two_loop(update_diffs, weight_diffs, vector)


def fldetector_suspicion(
    predicted: dict[int, np.ndarray],
    actual: dict[int, np.ndarray],
) -> dict[int, float]:
    """Normalised distance between each client's predicted and actual update.

    A benign client's updates are self-consistent, so the prediction tracks it. A model
    poisoner's are not, and the residual accumulates. Normalising by the sum across clients
    makes the score comparable between rounds, as the paper does.
    """
    raw = {
        cid: float(np.linalg.norm(actual[cid] - predicted[cid]))
        for cid in actual
        if cid in predicted
    }
    total = sum(raw.values())
    if total < 1e-12:
        return {cid: 0.0 for cid in raw}
    return {cid: v / total for cid, v in raw.items()}
