"""The three detection measures from FlipDiffer_V4, federated.

Slides 10-21 of the deck specify three techniques, all of them written for centralized
learning with noisy labels:

    1. Measures and threshold   M(x,y) = H(x)  or  1 - Conf(x)
    2. Model prediction-based   M(x,y) = 1 - R(x,y),  R = (1/T) sum_t 1[yhat_t = y]
    3. kNN-based                M(x,y) = 1 - A(x,y),  A = neighbour label agreement

**Every one of them needs (x_i, y_i), and the FL server has neither.** There are only two
places to put them, and one of them does not work:

* *Client-side*, where each client scores its own data and reports a summary. A P3 client
  is controlled by the attacker, so any statistic it reports about its own labels is a
  statistic it can fabricate. Unusable for detection.
* *Server-side on the clean root set* (D-006, D-018), probing the client's MODEL rather
  than its data. Trustworthy, but indirect: it measures what the model learned, not what
  it was fed.

So all three are implemented as root-set model probes. That translation is not a
compromise to apologise for - it is the part of the design that makes the deck's methods
work in FL at all, and it should be stated in the paper.

WHAT EACH ONE IS SUPPOSED TO SEPARATE
-------------------------------------
The deck's own decision table (slide 23) is the target. Reading it as three columns:

| signal              | P1 benign | P2 honest-noisy    | P3 attacker            |
|---------------------|-----------|--------------------|------------------------|
| confidence          | high      | low                | low (on the true label)|
| stability           | stable    | some instability   | systematic disagreement|
| flip / anomaly      | low       | moderate           | high                   |

Confidence alone cannot split P2 from P3 - both are low. The separator is **how** the model
is wrong:

* an attacker is **confidently wrong**: it has been trained to put dog images in the cat
  bin, so it does that with a peaked distribution and it does it the same way every round;
* an honest-noisy client is **uncertain**: human annotation error is inconsistent, so the
  distribution is flat and the prediction wanders between rounds.

That is why `wrong_confidence`, `wrong_entropy`, `instability` and `systematic_error` exist
below and plain accuracy does not. They are the statistics that distinguish intent from
error, which is the whole claim.

All functions here are pure NumPy so they are testable on the laptop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12


def _per_class_mean(values: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Mean of `values` grouped by true label. NaN for classes with no samples."""
    out = np.full(num_classes, np.nan, dtype=np.float64)
    for c in range(num_classes):
        mask = labels == c
        if mask.any():
            out[c] = float(np.mean(values[mask]))
    return out


# ---------------------------------------------------------------------------
# 1. Measures and threshold  (deck slides 10-13)
# ---------------------------------------------------------------------------


def entropy(probs: np.ndarray, normalise: bool = True) -> np.ndarray:
    """H(x) per sample, optionally divided by log C so it lands in [0, 1].

    Normalised by default. Raw entropy is measured in nats and its scale depends on the
    number of classes, which makes any threshold un-portable between CIFAR-10 and
    CIFAR-100. A threshold chosen on one dataset should mean the same thing on the other.
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    h = -(p * np.log(p)).sum(axis=1)
    if normalise:
        c = p.shape[1]
        h = h / np.log(max(c, 2))
    return h


def label_confidence(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Conf(x) = p(y_true | x), per sample. The deck's `1 - Conf` is `1 - this`."""
    p = np.asarray(probs, dtype=np.float64)
    return p[np.arange(len(labels)), np.asarray(labels, dtype=int)]


def threshold_measures(
    probs: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
) -> dict:
    """Deck method 1, plus the two derived statistics that actually separate P2 from P3.

    `strangeness` is the deck's M(x,y) = 1 - Conf(x), averaged. `mean_entropy` is its
    alternative form. Both go DOWN for a benign client and UP for anything wrong, which
    means neither can tell an attacker from a noisy annotator.

    The two that can:

    * **`wrong_confidence`** - mean top-class probability over the samples the model got
      WRONG. An attacker trained to relabel dog as cat is confident about cat, so this is
      high. A model confused by inconsistent human labels is not, so this is low.
    * **`wrong_entropy`** - normalised entropy over those same wrong samples. The mirror
      image: low for an attacker, high for honest confusion.

    Conditioning on being wrong is what makes these work. Averaged over all samples, both
    are dominated by the correct predictions and the difference disappears.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    preds = probs.argmax(axis=1)

    h = entropy(probs)
    conf = label_confidence(probs, labels)
    strangeness = 1.0 - conf

    wrong = preds != labels
    if wrong.any():
        wrong_conf = float(np.mean(probs[wrong].max(axis=1)))
        wrong_ent = float(np.mean(h[wrong]))
    else:
        # A perfect model on the root set. Not an error - the correct reading is "no
        # evidence of wrongness", which is NaN, not zero. Zero would say "confidently
        # wrong about nothing", and would vote ADVERSARIAL on a flawless client.
        wrong_conf = float("nan")
        wrong_ent = float("nan")

    h_raw = entropy(probs, normalise=False)
    wrong_ent_raw = float(np.mean(h_raw[wrong])) if wrong.any() else float("nan")

    return {
        "strangeness": float(np.mean(strangeness)),
        # `mean_entropy_raw` is the deck's H(x) exactly: -sum_c p log p, in nats.
        # `mean_entropy` is the same divided by log C. Both are reported because they
        # serve different jobs - the raw one is what the paper cites, the normalised one
        # is what a threshold is set on, since a band chosen on CIFAR-10 has to still
        # mean something on CIFAR-100 where log C is 2.15x larger.
        "mean_entropy_raw": float(np.mean(h_raw)),
        "mean_entropy": float(np.mean(h)),
        "wrong_confidence": wrong_conf,
        "wrong_entropy_raw": wrong_ent_raw,
        "wrong_entropy": wrong_ent,
        "n_wrong": int(wrong.sum()),
        "strangeness_per_class": _per_class_mean(strangeness, labels, num_classes).tolist(),
        "entropy_per_class": _per_class_mean(h, labels, num_classes).tolist(),
    }


# ---------------------------------------------------------------------------
# 2. Model prediction-based  (deck slides 14-17)
# ---------------------------------------------------------------------------


@dataclass
class _SampleHistory:
    """Per (client, root sample): enough to derive R and the change rate, in O(1) memory."""

    rounds: int = 0
    correct: int = 0
    changes: int = 0
    last_pred: int = -1


@dataclass
class PredictionTracker:
    """Deck method 2, with `T` read as ROUNDS rather than epochs or ensemble members.

    The deck defines R(x,y) = (1/T) sum_t 1[yhat_t = y] over T models or epochs. In FL the
    natural T is the sequence of rounds: each round yields one model per client, evaluated
    on the same fixed root set. So R becomes "how often has this client's model got this
    root sample right, across the rounds so far".

    **The reliability half of this is not enough on its own.** A low R says the client is
    often wrong; it does not say why, and both P2 and P3 are often wrong. The half that
    matters is `instability` - how often the prediction CHANGES between rounds:

        attacker      wrong, and wrong the SAME way every round   -> low instability
        honest-noisy  wrong in different directions               -> high instability

    `systematic_error = (1 - reliability) * (1 - instability)` combines them into one
    number that is high only for a client that is both consistently wrong and consistent
    about how. That is slide 23's "systematic disagreement with global model", and it is
    the statistic this class exists to produce.

    Counters only - no per-round arrays are kept, so memory is O(clients x root samples)
    regardless of how many rounds run.
    """

    num_classes: int
    _clients: dict[int, dict[int, _SampleHistory]] = field(default_factory=dict)

    def update(self, client_id: int, preds: np.ndarray, labels: np.ndarray) -> None:
        """Record one round of this client's root-set predictions."""
        preds = np.asarray(preds, dtype=int)
        labels = np.asarray(labels, dtype=int)
        samples = self._clients.setdefault(client_id, {})
        for i, (pred, label) in enumerate(zip(preds, labels)):
            history = samples.setdefault(i, _SampleHistory())
            if history.rounds and pred != history.last_pred:
                history.changes += 1
            history.rounds += 1
            history.correct += int(pred == label)
            history.last_pred = int(pred)

    def measures(self, client_id: int, labels: np.ndarray) -> dict:
        """R, instability and systematic_error for one client, overall and per class."""
        samples = self._clients.get(client_id)
        if not samples:
            return {
                "reliability": float("nan"),
                "prediction_measure": float("nan"),
                "instability": float("nan"),
                "systematic_error": float("nan"),
                "prediction_rounds": 0,
                "reliability_per_class": [None] * self.num_classes,
            }

        labels = np.asarray(labels, dtype=int)
        n = len(samples)
        reliability = np.empty(n, dtype=np.float64)
        instability = np.empty(n, dtype=np.float64)
        for i in range(n):
            history = samples[i]
            reliability[i] = history.correct / max(history.rounds, 1)
            # A change needs two consecutive rounds, so the denominator is rounds - 1.
            # With one round it is undefined, not zero - zero would read as "perfectly
            # stable" on the strength of a single observation.
            instability[i] = (
                history.changes / (history.rounds - 1) if history.rounds > 1 else np.nan
            )

        mean_reliability = float(np.mean(reliability))
        mean_instability = float(np.nanmean(instability)) if not np.isnan(instability).all() else float("nan")
        systematic = (
            (1.0 - mean_reliability) * (1.0 - mean_instability)
            if not np.isnan(mean_instability) else float("nan")
        )
        rounds = max(h.rounds for h in samples.values())

        return {
            "reliability": mean_reliability,
            # The deck's measure function for method 2, written out under its own name so
            # the paper can cite M directly rather than "1 minus the thing we log".
            "prediction_measure": 1.0 - mean_reliability,
            "instability": mean_instability,
            "systematic_error": systematic,
            "prediction_rounds": int(rounds),
            "reliability_per_class": [
                None if np.isnan(v) else float(v)
                for v in _per_class_mean(reliability, labels[:n], self.num_classes)
            ],
        }

    def __len__(self) -> int:
        return len(self._clients)


# ---------------------------------------------------------------------------
# 3. kNN-based  (deck slides 18-21)
# ---------------------------------------------------------------------------


def knn_agreement(
    features: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    k: int = 5,
    distance: str = "euclidean",
) -> dict:
    """Deck method 3, run on the client's EMBEDDING of the clean root set.

    For each root sample, take its k nearest neighbours among the other root samples in
    the client's feature space and measure what fraction share its true label. A model
    whose representation has been pulled apart for one class will show that class's
    samples surrounded by another class's.

    **`distance` defaults to euclidean, which is the deck's formula**:
    d(x_i, x_j) = ||z_i - z_j||_2 (slide 20). Use that for anything the paper reports.

    `cosine` is available as an ablation. It is scale-free, so a client whose update
    simply grew its feature norms cannot look different for that reason alone - which is
    a real hazard here, since the measure is computed on models that have taken different
    numbers of effective steps. Euclidean has no such protection: two identically-shaped
    embeddings at different scales are far apart under L2 and identical under cosine.
    Worth reporting both once, then fixing one.

    **An honest warning about what this will probably show.** A label-flipping attack over
    3 local epochs (D-020) mostly rotates the classifier head; the feature extractor
    barely moves. So the source class may stay perfectly well clustered while the decision
    boundary above it is completely wrong, and this measure will report nothing.

    That is worth measuring anyway, and a null result here is a real finding rather than a
    failure: it would say the attack is head-only, which is direct evidence for storing the
    output-layer block alone (P-002) and would explain why LFighter's head-clustering works
    at all. If it DOES fire, the attack reaches the representation and that is a different
    and more interesting story.
    """
    x = np.asarray(features, dtype=np.float64)
    x = x.reshape(len(x), -1)
    labels = np.asarray(labels, dtype=int)
    n = len(x)

    kk = int(np.clip(k, 1, max(n - 1, 1)))
    if n < 2:
        return {
            "knn_agreement": float("nan"),
            "knn_disagreement": float("nan"),
            "knn_k": kk,
            "knn_distance": distance,
            "knn_agreement_per_class": [None] * num_classes,
        }

    # One code path for both metrics: `closeness` is always "bigger means nearer", so the
    # neighbour selection below cannot disagree between them.
    if distance == "cosine":
        unit = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), EPS)
        closeness = unit @ unit.T
    elif distance == "euclidean":
        # ||a - b||^2 = |a|^2 + |b|^2 - 2 a.b, negated so nearer is larger. The squared
        # distance orders identically to the distance, so no sqrt is needed.
        sq = (x * x).sum(axis=1)
        closeness = -(sq[:, None] + sq[None, :] - 2.0 * (x @ x.T))
    else:
        raise ValueError(f"distance must be 'euclidean' or 'cosine', got {distance!r}")

    np.fill_diagonal(closeness, -np.inf)           # never a neighbour of itself

    neighbours = np.argpartition(-closeness, kth=kk - 1, axis=1)[:, :kk]
    agreement = (labels[neighbours] == labels[:, None]).mean(axis=1)

    per_class = _per_class_mean(agreement, labels, num_classes)
    return {
        "knn_agreement": float(np.mean(agreement)),
        "knn_disagreement": float(1.0 - np.mean(agreement)),   # the deck's M(x, y)
        "knn_k": kk,
        "knn_distance": distance,
        "knn_agreement_per_class": [
            None if np.isnan(v) else float(v) for v in per_class
        ],
    }
