"""Transition-matrix shape signals: Sym, Conc and temporal consistency.

Implements Formulations 2, 3 and 5 of docs/noise_formulation.tex.

Pure NumPy, no torch and no Flower, so it is testable on the laptop.

WHAT IS ACTUALLY MEASURED
-------------------------
The formulation defines the transition matrix over *labels*,

    T[j,k] = P(received label = k | true label = j),

which conditions on the true label and is therefore not observable by the server.
What is computed here instead is the **induced confusion matrix** of a client's model on
the server's clean root set,

    That[j,k] = P(model predicts k | true class is j),

which is the observable *effect* of having trained on labels drawn from T. It is not T.
The two coincide only for a model that has perfectly memorised its training labels. Call it
That in the paper, define it as above, and do not claim it is T.

THE DIAGONAL PROBLEM IN TCS
---------------------------
Formulation 5 defines temporal consistency as the cosine similarity of vec(T) between
consecutive rounds. Applied to the raw matrix this measures almost nothing: That is
diagonally dominant for every client, benign or malicious, so consecutive rounds have
cosine similarity near 1 regardless of behaviour and the discriminator collapses.

The fix is to zero the diagonal before vectorising. The off-diagonal mass is where the noise
structure lives, and it is what actually differs between a stationary attacker and drifting
human error. `temporal_consistency` therefore defaults to `off_diagonal=True`; the raw
variant is kept so the difference can be demonstrated rather than asserted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12


# ---------------------------------------------------------------------------
# Building That from a confusion matrix
# ---------------------------------------------------------------------------


def induced_transition(confusion: np.ndarray) -> np.ndarray:
    """Row-normalise a [C, C] confusion matrix into That.

    `confusion[j, k]` counts true-class-j samples predicted as k. Rows with no support
    (a class absent from the root set) become all-NaN rather than silently zero, so a
    missing class is visible instead of looking like perfect confusion.
    """
    confusion = np.asarray(confusion, dtype=np.float64)
    if confusion.ndim != 2 or confusion.shape[0] != confusion.shape[1]:
        raise ValueError(f"confusion must be square [C, C], got {confusion.shape}")

    support = confusion.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(support > 0, confusion / np.maximum(support, EPS), np.nan)
    return out


def off_diagonal(matrix: np.ndarray) -> np.ndarray:
    """Copy with the diagonal zeroed. The off-diagonal mass is the noise structure."""
    out = np.array(matrix, dtype=np.float64, copy=True)
    np.fill_diagonal(out, 0.0)
    return out


# ---------------------------------------------------------------------------
# Formulation 2: the symmetry measure
# ---------------------------------------------------------------------------


def symmetry(matrix: np.ndarray) -> float:
    """Sym(T) = mean over off-diagonal pairs of |T_jk - T_kj|.

    Formulation 2. Near 0 for natural noise, since unintentional error has no preferred
    direction: if cats are confused with dogs, dogs are confused with cats. Larger for a
    targeted attack, which flips one way only.

    NaN rows (classes absent from the root set) are excluded pairwise rather than
    propagating, so one missing class does not destroy the whole statistic.
    """
    m = np.asarray(matrix, dtype=np.float64)
    c = m.shape[0]
    if c < 2:
        return float("nan")

    diff = np.abs(m - m.T)
    mask = ~np.eye(c, dtype=bool) & np.isfinite(diff)
    if not mask.any():
        return float("nan")
    return float(diff[mask].mean())


def asymmetry_pair(matrix: np.ndarray) -> tuple[int, int, float]:
    """The (j, k) pair with the largest directional imbalance, and its size.

    For a dog->cat attacker this should point at (5, 3). Reported alongside Sym because a
    scalar says *how* directional a client is, while the pair says *where* — and the pair
    is what makes a detection interpretable in the paper.
    """
    m = np.asarray(matrix, dtype=np.float64)
    c = m.shape[0]
    signed = np.where(np.isfinite(m), m, 0.0) - np.where(np.isfinite(m.T), m.T, 0.0)
    np.fill_diagonal(signed, 0.0)
    idx = int(np.argmax(signed))
    j, k = divmod(idx, c)
    return j, k, float(signed[j, k])


# ---------------------------------------------------------------------------
# Formulation 3: concentration
# ---------------------------------------------------------------------------


def concentration(matrix: np.ndarray) -> float:
    """Conc(T) = max off-diagonal entry.

    Formulation 3, computed on That directly. This is the literal definition from the
    formulation, and is distinct from `ProbeResult.concentration()`, which measures the
    same property on the probe *drop* vector. Both are logged so Phase 5 can compare them.
    """
    m = off_diagonal(np.asarray(matrix, dtype=np.float64))
    finite = m[np.isfinite(m)]
    return float(finite.max()) if finite.size else float("nan")


def dominant_target(matrix: np.ndarray) -> tuple[int, float]:
    """The class receiving the most inbound off-diagonal mass, and how much.

    Formulation 3, property 3: an attack has a dominant target class, natural noise does
    not. Returns (class index, inbound mass).
    """
    m = off_diagonal(np.asarray(matrix, dtype=np.float64))
    inbound = np.nansum(m, axis=0)
    k = int(np.argmax(inbound))
    return k, float(inbound[k])


# ---------------------------------------------------------------------------
# Formulation 5: temporal consistency
# ---------------------------------------------------------------------------


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two flattened arrays, NaN-safe.

    Positions that are non-finite in either input are dropped from both, so a class
    missing from one round does not poison the comparison.
    """
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")

    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if x.size == 0:
        return float("nan")

    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if nx < EPS or ny < EPS:
        # A client that moved nothing has no direction to compare. NaN, not 0 or 1.
        return float("nan")
    return float(np.dot(x, y) / (nx * ny))


def temporal_consistency(
    matrices: list[np.ndarray],
    off_diag: bool = True,
) -> float:
    """TCS over a sequence of per-round matrices for ONE client.

    Formulation 5:

        TCS(m) = 1/(R-1) * sum_r cos-sim( vec(T_m^(r)), vec(T_m^(r+1)) )

    Near 1 means the client repeats the same transition pattern every round, which is the
    attacker signature. Near 0 means it drifts, which is the human-noise signature.

    `off_diag=True` zeroes the diagonal first, and this is the default for the reason in
    the module docstring: on the raw matrix the diagonal dominates and every client scores
    near 1. Pass False only to demonstrate that failure.
    """
    if len(matrices) < 2:
        return float("nan")

    prep = [off_diagonal(m) if off_diag else np.asarray(m, dtype=np.float64) for m in matrices]
    sims = [cosine_similarity(prep[i], prep[i + 1]) for i in range(len(prep) - 1)]
    sims = [s for s in sims if np.isfinite(s)]
    return float(np.mean(sims)) if sims else float("nan")


@dataclass
class ClientHistory:
    """Rolling per-client state for online TCS."""

    previous: np.ndarray | None = None
    similarities: list[float] = field(default_factory=list)

    def update(self, matrix: np.ndarray, off_diag: bool = True) -> float | None:
        """Record this round's matrix and return the similarity to the previous one.

        Returns None on the first observation, when there is nothing to compare against.
        """
        current = off_diagonal(matrix) if off_diag else np.asarray(matrix, dtype=np.float64)
        sim: float | None = None
        if self.previous is not None:
            value = cosine_similarity(self.previous, current)
            if np.isfinite(value):
                self.similarities.append(value)
                sim = value
        self.previous = current
        return sim

    @property
    def tcs(self) -> float:
        """Running mean similarity. NaN until at least two rounds have been seen."""
        return float(np.mean(self.similarities)) if self.similarities else float("nan")

    @property
    def observations(self) -> int:
        return len(self.similarities)


class TemporalTracker:
    """Online TCS across rounds, for every client.

    Maintained server-side and updated once per round. Kept separate from the probe so it
    can also run on Tier-1 inputs (the output-layer block), which need no root set --- see
    `window` for the sliding-window variant.
    """

    def __init__(self, off_diag: bool = True, window: int | None = None) -> None:
        self.off_diag = off_diag
        # None means average over all rounds, as Formulation 5 specifies. An integer keeps
        # only the most recent N similarities, which reacts faster to a client that changes
        # behaviour mid-run. Both are exposed because the choice is a hyperparameter.
        self.window = window
        self._clients: dict[int, ClientHistory] = {}

    def update(self, client_id: int, matrix: np.ndarray) -> float | None:
        history = self._clients.setdefault(client_id, ClientHistory())
        sim = history.update(matrix, off_diag=self.off_diag)
        if self.window is not None and len(history.similarities) > self.window:
            del history.similarities[: -self.window]
        return sim

    def tcs(self, client_id: int) -> float:
        history = self._clients.get(client_id)
        return history.tcs if history else float("nan")

    def observations(self, client_id: int) -> int:
        history = self._clients.get(client_id)
        return history.observations if history else 0

    def all_scores(self) -> dict[int, float]:
        return {cid: h.tcs for cid, h in sorted(self._clients.items())}

    def __len__(self) -> int:
        return len(self._clients)


# ---------------------------------------------------------------------------
# One call producing every shape statistic for one client
# ---------------------------------------------------------------------------


def shape_statistics(matrix: np.ndarray) -> dict:
    """All Formulation 2 and 3 statistics for a single client's That."""
    j, k, imbalance = asymmetry_pair(matrix)
    target, inbound = dominant_target(matrix)
    off = off_diagonal(matrix)
    total = float(np.nansum(off))
    peak = concentration(matrix)
    return {
        "symmetry": symmetry(matrix),
        "concentration": peak,
        "offdiag_mass": total,
        # Conc normalised by total off-diagonal mass: near 1 means one cell holds almost
        # everything (targeted), near 1/(C*(C-1)) means it is spread (diffuse).
        "concentration_ratio": float(peak / total) if total > EPS else float("nan"),
        "max_asymmetry_source": j,
        "max_asymmetry_target": k,
        "max_asymmetry": imbalance,
        "dominant_target": target,
        "dominant_target_mass": inbound,
    }
