"""FedCorr and FedNoRo: the federated noisy-label literature, run under attack.

D-030. These are the "missing third literature" — methods built for *honest* label noise,
which have never been evaluated against an adversary. Their detection mechanisms are
independent of each other (LID of prediction subspaces versus per-class loss + GMM), and
that matters: two unrelated methods failing the same way is a far stronger motivation than
one, and it forecloses "you picked a weak FNLL baseline".

WHAT THE EXPERIMENT IS
----------------------
Both were designed on the assumption that every client is honest and merely mislabelled.
Run them in a federation containing P3 attackers and the expected result is that each
flags P2 and P3 **identically** — because both populations simply look like "high loss,
unusual predictions". That plot is the argument for the paper.

WHY THE SCOPE IS DETECTION, NOT THE FULL PIPELINE
--------------------------------------------------
FedCorr and FedNoRo are complete training systems: FedCorr adds label correction, mixup
and a fraction schedule; FedNoRo adds balanced softmax and knowledge distillation. None of
that bears on the claim. The claim is about **which clients they flag**, so what is
implemented here is each method's detection rule plus its aggregation rule, and the
correction machinery is omitted.

State that explicitly in the paper. These are "the detection stage of FedCorr" and "the
detection and aggregation stages of FedNoRo", not the published systems end to end, and
their clean-data accuracy is therefore not comparable to their published numbers. What IS
comparable, and what the experiment measures, is who they identify as noisy.

A NOTE ON TRUST
---------------
Unlike every defense in `advanced.py`, these two consume statistics the CLIENT computes
about its own data — LID and per-class loss. A P3 attacker controls its own client and
could report whatever it liked. That is not a flaw in this implementation; it is the
assumption the methods were built on, and it is part of what the experiment exposes. The
attackers here are honest reporters (D-007: one client class, differing only in labels),
so the comparison is generous to FedCorr and FedNoRo rather than adversarial.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


# ---------------------------------------------------------------------------
# FedCorr: Local Intrinsic Dimensionality  (Xu et al., CVPR 2022)
# ---------------------------------------------------------------------------


def lid_mle(distances: np.ndarray) -> np.ndarray:
    """Maximum-likelihood LID from each row's k nearest-neighbour distances.

        LID(x) = -[ (1/k) * sum_i log(r_i / r_k) ]^-1

    `distances` is [n, k], sorted ascending, r_k the largest. Higher LID means the point
    sits in a locally higher-dimensional, more tangled neighbourhood — which is FedCorr's
    signal for a mislabelled sample, since a wrong label puts a point among neighbours it
    does not belong with.

    Degenerate rows (all-zero distances, duplicated points) return NaN rather than an
    infinity: a duplicate sample is not evidence of anything, and an inf would dominate
    any mean it entered.
    """
    d = np.asarray(distances, dtype=np.float64)
    if d.ndim != 2 or d.shape[1] < 2:
        raise ValueError(f"distances must be [n, k>=2], got {d.shape}")

    r_k = d[:, -1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = d / np.maximum(r_k, EPS)
        logs = np.log(np.maximum(ratio, EPS))
        mean_log = logs.mean(axis=1)
        lid = -1.0 / mean_log

    lid[~np.isfinite(lid)] = np.nan
    lid[(r_k[:, 0] <= EPS)] = np.nan          # every neighbour identical
    return lid


def lid_scores(features: np.ndarray, k: int = 20) -> np.ndarray:
    """LID per sample, neighbours drawn from `features` itself.

    FedCorr computes this on the model's OUTPUT (softmax) space rather than on the
    penultimate features — the "prediction subspace" of the paper. A mislabelled sample
    is one whose prediction sits far from those of its own class.
    """
    x = np.asarray(features, dtype=np.float64).reshape(len(features), -1)
    n = len(x)
    kk = int(np.clip(k, 1, max(n - 1, 1)))
    if n < 3:
        return np.full(n, np.nan)

    sq = (x * x).sum(axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (x @ x.T), 0.0)
    np.fill_diagonal(d2, np.inf)                       # not its own neighbour
    nearest = np.sort(d2, axis=1)[:, :kk]
    return lid_mle(np.sqrt(nearest))


# ---------------------------------------------------------------------------
# FedNoRo: 1-D two-component GMM over client statistics  (Wu et al., IJCAI 2023)
# ---------------------------------------------------------------------------


def gmm_1d(values: np.ndarray, iterations: int = 100, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Split a 1-D sample into two Gaussian components by EM.

    Returns (posterior probability of the HIGHER-mean component, diagnostics). Both
    FedNoRo and FedCorr key on "the component with the larger statistic is the noisy
    one", so orienting the output by mean here means neither caller has to guess which
    component index it got.

    Written out rather than pulled from scikit-learn: one dependency fewer, and the
    seeding obeys the project's own RNG discipline. EM on 1-D data with k = 2 is a dozen
    lines and there is nothing to get subtly wrong that a test cannot pin.
    """
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = np.isfinite(v)
    out = np.full(len(v), np.nan)
    x = v[finite]
    if len(x) < 4 or np.ptp(x) < EPS:
        # Too few points, or every client identical. Splitting would invent a boundary.
        out[finite] = 0.0
        return out, {"gmm": "degenerate", "reason": f"n={len(x)}, range={float(np.ptp(x)) if len(x) else 0:.2e}"}

    # Initialise at the quartiles rather than at random: with n around 100 a bad random
    # start visibly changes which clients end up flagged, and the defense must not
    # depend on that.
    mu = np.array([np.percentile(x, 25), np.percentile(x, 75)], dtype=np.float64)
    var = np.full(2, max(float(x.var()), 1e-6))
    weight = np.array([0.5, 0.5])

    resp = np.zeros((len(x), 2))
    for _ in range(iterations):
        for c in (0, 1):
            resp[:, c] = weight[c] * np.exp(-0.5 * (x - mu[c]) ** 2 / var[c]) / np.sqrt(2 * np.pi * var[c])
        total = resp.sum(axis=1, keepdims=True)
        resp = np.where(total > EPS, resp / np.maximum(total, EPS), 0.5)

        n_c = resp.sum(axis=0)
        if (n_c < EPS).any():
            break
        new_mu = (resp * x[:, None]).sum(axis=0) / n_c
        new_var = np.maximum((resp * (x[:, None] - new_mu) ** 2).sum(axis=0) / n_c, 1e-6)
        weight = n_c / len(x)
        if np.allclose(new_mu, mu, atol=1e-9):
            mu, var = new_mu, new_var
            break
        mu, var = new_mu, new_var

    high = int(np.argmax(mu))
    out[finite] = resp[:, high]
    return out, {
        "gmm_mu_low": float(mu.min()),
        "gmm_mu_high": float(mu.max()),
        "gmm_weight_high": float(weight[high]),
        "gmm_separation": float(abs(mu[1] - mu[0]) / max(np.sqrt(var.max()), EPS)),
    }


def fednoro_weights(
    per_class_loss: np.ndarray,
    updates: np.ndarray,
    num_examples: np.ndarray,
    threshold: float = 0.5,
) -> tuple[np.ndarray, dict]:
    """FedNoRo: loss-GMM detection, then distance-aware aggregation.

    1. Reduce each client's per-class loss vector to a scalar. FedNoRo uses the per-class
       losses because class imbalance makes a raw mean misleading under non-IID: a client
       holding only hard classes looks noisy on mean loss alone. Reducing by the MEAN OVER
       CLASSES THE CLIENT ACTUALLY HAS (NaN elsewhere) normalises that away.
    2. Two-component GMM over those scalars; the higher-mean component is "noisy".
    3. Clean clients aggregate normally, weighted by sample count.
    4. Noisy clients are kept but DOWN-WEIGHTED by how far their update points from the
       clean centroid — `ReLU(cos)`, so a noisy client pulling in a useful direction still
       contributes and one pulling against the clean consensus does not.

    Step 4 is the part worth watching. FedNoRo does not discard noisy clients, which makes
    it the closest existing method to this project's own goal - and it still cannot ask
    WHY a client is noisy, which is the gap.
    """
    losses = np.asarray(per_class_loss, dtype=np.float64)
    n = len(losses)
    if n < 2:
        return np.asarray(num_examples, dtype=np.float64), {"fednoro": "skipped", "reason": "n < 2"}

    with np.errstate(invalid="ignore"):
        scalar = np.nanmean(np.where(np.isfinite(losses), losses, np.nan), axis=1)

    noisy_prob, diag = gmm_1d(scalar)
    is_noisy = np.nan_to_num(noisy_prob, nan=0.0) > threshold

    weights = np.asarray(num_examples, dtype=np.float64).copy()
    if is_noisy.all() or not is_noisy.any():
        # Everyone on one side of the split. Nothing to be distance-aware ABOUT, so fall
        # back to sample-count weighting and record it rather than inventing a centroid.
        return weights, {
            **diag, "fednoro": "no_split",
            "fednoro_n_noisy": int(is_noisy.sum()),
        }

    flat = np.asarray(updates, dtype=np.float64).reshape(n, -1)
    clean_centroid = flat[~is_noisy].mean(axis=0)
    centroid_norm = np.linalg.norm(clean_centroid)

    cosines = np.ones(n)
    if centroid_norm > EPS:
        norms = np.linalg.norm(flat, axis=1)
        cosines = (flat @ clean_centroid) / np.maximum(norms * centroid_norm, EPS)
    relu_cos = np.clip(cosines, 0.0, None)

    weights[is_noisy] *= relu_cos[is_noisy]
    return weights, {
        **diag,
        "fednoro_n_noisy": int(is_noisy.sum()),
        "fednoro_mean_cos_noisy": float(relu_cos[is_noisy].mean()),
        "fednoro_mean_cos_clean": float(relu_cos[~is_noisy].mean()),
        "fednoro_n_zeroed": int((weights <= 0).sum()),
    }


def fedcorr_weights(
    client_lid: np.ndarray,
    num_examples: np.ndarray,
    threshold: float = 0.5,
    noisy_weight: float = 0.0,
) -> tuple[np.ndarray, dict]:
    """FedCorr: flag clients by LID, then exclude them from this round.

    FedCorr's preprocessing stage identifies noisy clients from the LID of their
    prediction subspace and, in the published system, relabels their data. The relabelling
    is omitted here (see the module docstring); what remains is the identification and the
    exclusion, which is what the comparison is about.

    `noisy_weight` defaults to 0 — full exclusion, which is FedCorr's behaviour during
    preprocessing and the behaviour this project exists to argue against. Raise it to
    study a softer variant.
    """
    lid = np.asarray(client_lid, dtype=np.float64)
    n = len(lid)
    weights = np.asarray(num_examples, dtype=np.float64).copy()
    if n < 2 or not np.isfinite(lid).any():
        return weights, {"fedcorr": "skipped", "reason": f"n={n}"}

    noisy_prob, diag = gmm_1d(lid)
    is_noisy = np.nan_to_num(noisy_prob, nan=0.0) > threshold

    if is_noisy.all():
        # Excluding everyone ends the round. FedCorr's fraction schedule prevents this;
        # without that schedule the guard has to be explicit.
        return weights, {**diag, "fedcorr": "all_flagged_fallback", "fedcorr_n_noisy": int(n)}

    weights[is_noisy] *= noisy_weight
    return weights, {
        **diag,
        "fedcorr_n_noisy": int(is_noisy.sum()),
        "fedcorr_mean_lid_noisy": float(np.nanmean(lid[is_noisy])) if is_noisy.any() else float("nan"),
        "fedcorr_mean_lid_clean": float(np.nanmean(lid[~is_noisy])),
    }


# ---------------------------------------------------------------------------
# Strategy wrappers
# ---------------------------------------------------------------------------


def _strategies():
    """Imported lazily: the maths above must stay importable without torch or Flower."""
    import json

    from flwr.common import Scalar

    from feddiff.federated.params import flatten
    from feddiff.federated.strategies import FedDiffBase

    class FedCorr(FedDiffBase):
        """FedCorr (Xu, Chen, Foo, Liu, Zhang & Zhou, CVPR 2022) - detection stage.

        Clients report the mean LID of their prediction subspace; a two-component GMM
        over those values splits clean from noisy; flagged clients are excluded from the
        round.

        **Our reimplementation, and a partial one.** The published system also relabels
        the flagged clients' data, applies mixup, and schedules over client fractions.
        None of that is implemented, because the claim under test is about WHO GETS
        FLAGGED, not about final accuracy. Say so in the paper, and do not compare the
        accuracy of this against FedCorr's published numbers.
        """

        method_name = "fedcorr"

        def fit_config_extras(self, server_round: int) -> dict:
            return {"client_stats": "fedcorr"}

        def select_and_weight(self, server_round, client_ids, deltas, blocks,
                              num_examples, probe):
            lid = np.array(
                [float(m.get("client_lid", np.nan)) for m in self._fit_metrics],
                dtype=np.float64,
            )
            if not np.isfinite(lid).any():
                return np.asarray(num_examples, dtype=np.float64), {
                    "fedcorr": "no_client_lid",
                    "reason": "clients reported none - is fit_config_extras reaching them?",
                }
            weights, diag = fedcorr_weights(
                lid, np.asarray(num_examples, dtype=np.float64),
                noisy_weight=self.cfg.aggregation.fnll_noisy_weight,
            )
            return weights, diag

    class FedNoRo(FedDiffBase):
        """FedNoRo (Wu, Zhu, Tang, Zhao, He, Li & Liu, IJCAI 2023) - detect and aggregate.

        Clients report a per-class loss vector against their own labels; a GMM over the
        per-client mean splits clean from noisy; noisy clients are KEPT but down-weighted
        by the cosine of their update against the clean centroid.

        **The closest published method to this project's goal**, because it retains noisy
        clients rather than discarding them - and still has no way to ask WHY a client is
        noisy. If it down-weights P2 and P3 alike, that is the gap stated by a published
        method rather than by us.

        Our reimplementation. Balanced softmax and the distillation stage are omitted;
        the detection and aggregation rules are what the comparison needs.
        """

        method_name = "fednoro"

        def fit_config_extras(self, server_round: int) -> dict:
            return {"client_stats": "fednoro"}

        def select_and_weight(self, server_round, client_ids, deltas, blocks,
                              num_examples, probe):
            rows = []
            for metrics in self._fit_metrics:
                raw = metrics.get("per_class_loss")
                if raw is None:
                    rows.append([np.nan] * self.num_classes)
                    continue
                parsed = json.loads(raw) if isinstance(raw, str) else list(raw)
                rows.append([np.nan if v is None else float(v) for v in parsed])
            per_class = np.asarray(rows, dtype=np.float64)

            if not np.isfinite(per_class).any():
                return np.asarray(num_examples, dtype=np.float64), {
                    "fednoro": "no_per_class_loss",
                    "reason": "clients reported none - is fit_config_extras reaching them?",
                }

            # Distance-aware aggregation keys on the output-layer block rather than the
            # full delta: same P-002 argument, and the classifier is where a label flip
            # actually shows.
            updates = blocks.reshape(len(blocks), -1)
            return fednoro_weights(
                per_class, updates, np.asarray(num_examples, dtype=np.float64)
            )

    return {"fedcorr": FedCorr, "fednoro": FedNoRo}


FNLL_DEFENSES = _strategies
