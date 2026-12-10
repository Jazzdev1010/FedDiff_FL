"""Tests for the three FlipDiffer_V4 measures.

Pure NumPy, so they run on the laptop.

Most of these are not plumbing tests. They construct the P2 and P3 situations directly and
assert the measure separates them, because that separation is the entire reason each
measure was added. A measure that computes cleanly and cannot tell an attacker from a
noisy annotator is worse than no measure — it votes.

The recurring pattern, from the deck's slide-23 table:

    attacker      CONFIDENTLY and CONSISTENTLY wrong
    honest-noisy  UNCERTAINLY and INCONSISTENTLY wrong

Both are simply "wrong" to accuracy, confidence, or loss. Every test below is an
instance of that distinction.
"""

from __future__ import annotations

import numpy as np
import pytest

from feddiff.signals.measures import (
    PredictionTracker,
    entropy,
    knn_agreement,
    label_confidence,
    threshold_measures,
)

C = 10
RNG = np.random.default_rng(0)


def onehot_ish(labels, peak: float) -> np.ndarray:
    """Probabilities peaked at `labels` with `peak` mass, remainder spread evenly."""
    n = len(labels)
    p = np.full((n, C), (1.0 - peak) / (C - 1))
    p[np.arange(n), labels] = peak
    return p


# --- 1. measures and threshold ---------------------------------------------


def test_entropy_is_zero_for_certainty_and_one_for_uniform():
    certain = np.zeros((1, C)); certain[0, 3] = 1.0
    uniform = np.full((1, C), 1.0 / C)
    assert entropy(certain)[0] == pytest.approx(0.0, abs=1e-9)
    assert entropy(uniform)[0] == pytest.approx(1.0)


def test_entropy_normalisation_makes_thresholds_portable():
    """Raw entropy scales with log C, so a threshold set on CIFAR-10 would not transfer."""
    u10 = np.full((1, 10), 0.1)
    u100 = np.full((1, 100), 0.01)
    assert entropy(u10)[0] == pytest.approx(entropy(u100)[0])
    assert entropy(u10, normalise=False)[0] < entropy(u100, normalise=False)[0]


def test_label_confidence_reads_the_true_class_column():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    np.testing.assert_allclose(label_confidence(probs, [0, 2]), [0.7, 0.8])


def test_confident_wrongness_separates_an_attacker_from_a_noisy_client():
    """THE test for method 1. Neither confidence nor accuracy can do this.

    Both clients get exactly the same samples wrong. The attacker is sure about the wrong
    answer; the noisy client is guessing. `strangeness` (the deck's 1 - Conf) cannot see
    the difference; `wrong_confidence` and `wrong_entropy` can.
    """
    labels = np.repeat(np.arange(C), 4)
    n = len(labels)

    # attacker: every class-5 sample is confidently class 3
    attacker = onehot_ish(labels, 0.9)
    src = labels == 5
    attacker[src] = 0.01
    attacker[src, 3] = 1.0 - 0.01 * (C - 1)

    # noisy: the same samples are wrong, but the model is unsure - near-uniform
    noisy = onehot_ish(labels, 0.9)
    noisy[src] = np.full(C, 1.0 / C)
    noisy[src, 3] += 1e-3                       # argmax lands on 3, barely

    a = threshold_measures(attacker, labels, C)
    b = threshold_measures(noisy, labels, C)

    assert a["n_wrong"] == b["n_wrong"], "the comparison is only fair if both are as wrong"
    assert a["wrong_confidence"] > 0.8
    assert b["wrong_confidence"] < 0.3
    assert a["wrong_entropy"] < b["wrong_entropy"]


def test_strangeness_alone_does_not_separate_them():
    """The negative result that justifies the derived statistics above.

    If plain `1 - Conf` separated P2 from P3 there would be no contribution here, and
    every existing confidence-based defense would already work. It does not.
    """
    labels = np.repeat(np.arange(C), 4)
    src = labels == 5

    attacker = onehot_ish(labels, 0.9)
    attacker[src] = 0.01
    attacker[src, 3] = 1.0 - 0.01 * (C - 1)

    noisy = onehot_ish(labels, 0.9)
    noisy[src] = np.full(C, 1.0 / C)

    a = threshold_measures(attacker, labels, C)["strangeness"]
    b = threshold_measures(noisy, labels, C)["strangeness"]
    assert abs(a - b) < 0.05, (
        "if strangeness DID separate them, wrong_confidence would be unnecessary - "
        "recheck the premise before removing it"
    )


def test_a_perfect_client_reports_nan_not_zero_for_wrongness():
    """Zero would read as 'confidently wrong about nothing' and vote ADVERSARIAL."""
    labels = np.arange(C)
    result = threshold_measures(onehot_ish(labels, 0.99), labels, C)
    assert result["n_wrong"] == 0
    assert np.isnan(result["wrong_confidence"])
    assert np.isnan(result["wrong_entropy"])


# --- 2. model prediction-based ---------------------------------------------


def test_reliability_counts_correct_predictions_across_rounds():
    labels = np.array([0, 1, 2])
    tracker = PredictionTracker(num_classes=C)
    for preds in ([0, 1, 2], [0, 1, 0], [0, 1, 2], [0, 1, 0]):
        tracker.update(7, np.array(preds), labels)

    m = tracker.measures(7, labels)
    assert m["prediction_rounds"] == 4
    # samples 0 and 1 always right, sample 2 right half the time
    assert m["reliability"] == pytest.approx((1.0 + 1.0 + 0.5) / 3)


def test_instability_separates_systematic_error_from_wandering_error():
    """THE test for method 2, and the sharpest of the three.

    Both clients are wrong on the same sample every single round. The attacker gives the
    SAME wrong answer each time; the noisy client's answer wanders. Reliability is
    identical - only the change rate tells them apart.
    """
    labels = np.array([5])
    attacker = PredictionTracker(num_classes=C)
    noisy = PredictionTracker(num_classes=C)

    for r in range(8):
        attacker.update(1, np.array([3]), labels)          # always 3
        noisy.update(2, np.array([(r * 3 + 1) % C]), labels)   # never 5, never twice the same

    a = attacker.measures(1, labels)
    b = noisy.measures(2, labels)

    assert a["reliability"] == 0.0 and b["reliability"] == 0.0, "equally wrong by design"
    assert a["instability"] == 0.0
    assert b["instability"] == 1.0
    assert a["systematic_error"] > b["systematic_error"]
    assert a["systematic_error"] == pytest.approx(1.0)


def test_instability_is_undefined_after_a_single_round():
    """One observation cannot show a change. Zero would read as 'perfectly stable'."""
    tracker = PredictionTracker(num_classes=C)
    tracker.update(1, np.array([0, 1]), np.array([0, 1]))
    m = tracker.measures(1, np.array([0, 1]))
    assert np.isnan(m["instability"])
    assert np.isnan(m["systematic_error"])


def test_an_unseen_client_reports_nan_rather_than_a_verdict():
    m = PredictionTracker(num_classes=C).measures(99, np.arange(C))
    assert np.isnan(m["reliability"])
    assert m["prediction_rounds"] == 0


def test_tracker_memory_does_not_grow_with_rounds():
    """Counters, not per-round arrays - a 100-round run must not accumulate history."""
    labels = np.arange(4)
    tracker = PredictionTracker(num_classes=C)
    for _ in range(200):
        tracker.update(1, labels, labels)
    assert len(tracker._clients[1]) == 4          # one record per sample, not per round


# --- 3. kNN ----------------------------------------------------------------


def test_knn_agreement_is_one_for_perfectly_clustered_classes():
    labels = np.repeat(np.arange(4), 6)
    centres = np.eye(4) * 10.0
    features = centres[labels] + 0.01 * RNG.normal(size=(len(labels), 4))
    assert knn_agreement(features, labels, num_classes=4, k=3)["knn_agreement"] > 0.99


def test_knn_agreement_collapses_when_one_class_is_pulled_into_another():
    """The situation method 3 exists to catch: a class dispersed in embedding space."""
    labels = np.repeat(np.arange(4), 6)
    centres = np.eye(4) * 10.0
    features = centres[labels] + 0.01 * RNG.normal(size=(len(labels), 4))

    clean = knn_agreement(features, labels, num_classes=4, k=3)
    # class 2 relocated on top of class 1 - same labels, wrong neighbourhood
    features[labels == 2] = centres[1] + 0.01 * RNG.normal(size=(6, 4))
    moved = knn_agreement(features, labels, num_classes=4, k=3)

    assert moved["knn_agreement_per_class"][2] < clean["knn_agreement_per_class"][2]
    assert moved["knn_agreement_per_class"][2] < 0.5
    assert moved["knn_agreement_per_class"][3] == pytest.approx(1.0)


def test_knn_is_scale_free():
    """Cosine distance, so a client that merely grew its feature norms looks identical."""
    labels = np.repeat(np.arange(4), 5)
    features = np.eye(4)[labels] + 0.01 * RNG.normal(size=(len(labels), 4))
    a = knn_agreement(features, labels, num_classes=4, k=3)["knn_agreement"]
    b = knn_agreement(features * 37.0, labels, num_classes=4, k=3)["knn_agreement"]
    assert a == pytest.approx(b)


def test_knn_never_counts_a_sample_as_its_own_neighbour():
    """Self-similarity is 1, so without masking every point agrees with itself."""
    labels = np.array([0, 1, 1, 1])
    features = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    result = knn_agreement(features, labels, num_classes=2, k=1)
    assert result["knn_agreement_per_class"][0] == 0.0


def test_knn_clamps_k_to_the_available_neighbours():
    labels = np.array([0, 1, 0])
    features = RNG.normal(size=(3, 5))
    assert knn_agreement(features, labels, num_classes=2, k=50)["knn_k"] == 2


def test_knn_handles_a_root_set_of_one():
    result = knn_agreement(RNG.normal(size=(1, 4)), np.array([0]), num_classes=2, k=3)
    assert np.isnan(result["knn_agreement"])


def test_disagreement_is_the_decks_measure_function():
    """The deck defines M(x, y) = 1 - A(x, y). Keep the identity exact."""
    labels = np.repeat(np.arange(3), 4)
    features = np.eye(3)[labels] + 0.05 * RNG.normal(size=(12, 3))
    r = knn_agreement(features, labels, num_classes=3, k=3)
    assert r["knn_disagreement"] == pytest.approx(1.0 - r["knn_agreement"])


# --- fidelity to the deck's written formulas -------------------------------
# Added after an audit found three places where the code and the slides disagreed.
# The researcher compares against published methods, so a silent deviation from their
# own specification is a correctness bug, not a style choice.


def test_knn_default_is_the_decks_euclidean_formula():
    """Slide 20 writes d(x_i, x_j) = ||z_i - z_j||_2. That must be what runs by default."""
    labels = np.repeat(np.arange(3), 4)
    features = RNG.normal(size=(12, 6))
    assert knn_agreement(features, labels, 3, k=3)["knn_distance"] == "euclidean"


def test_euclidean_and_cosine_disagree_when_scale_carries_information():
    """The two metrics are genuinely different, so the choice is not cosmetic.

    Same directions, different magnitudes. Cosine sees one cluster; Euclidean sees the
    scaled points as far from the originals. If this test ever passes trivially, the
    metric switch has stopped doing anything.
    """
    labels = np.array([0, 0, 1, 1])
    direction = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    features = direction * np.array([[1.0], [1.0], [50.0], [50.0]])

    cos = knn_agreement(features, labels, 2, k=1, distance="cosine")["knn_agreement"]
    euc = knn_agreement(features, labels, 2, k=1, distance="euclidean")["knn_agreement"]
    assert euc == pytest.approx(1.0), "L2 keeps the two scales apart"
    assert cos < euc, "cosine cannot see scale, so the clusters merge"


def test_euclidean_agrees_with_cosine_when_features_are_normalised():
    """A sanity check on the implementation: on the unit sphere the two must rank alike."""
    labels = np.repeat(np.arange(4), 5)
    x = np.eye(4)[labels] + 0.1 * RNG.normal(size=(20, 4))
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    a = knn_agreement(x, labels, 4, k=3, distance="euclidean")["knn_agreement"]
    b = knn_agreement(x, labels, 4, k=3, distance="cosine")["knn_agreement"]
    assert a == pytest.approx(b)


def test_an_unknown_distance_is_rejected():
    with pytest.raises(ValueError, match="euclidean.*cosine"):
        knn_agreement(RNG.normal(size=(4, 3)), np.arange(4), 4, distance="manhattan")


def test_raw_entropy_is_the_decks_formula_and_is_reported_alongside():
    """H(x) = -sum p log p, in nats, unnormalised. The paper cites this one."""
    labels = np.arange(10)
    probs = np.full((10, 10), 0.1)                  # uniform: H = log 10
    m = threshold_measures(probs, labels, 10)
    assert m["mean_entropy_raw"] == pytest.approx(np.log(10))
    assert m["mean_entropy"] == pytest.approx(1.0)   # the same, divided by log C


def test_the_decks_prediction_measure_is_exposed_under_its_own_name():
    """Method 2's M(x, y) = 1 - R(x, y), so the paper can cite M rather than derive it."""
    labels = np.array([0, 1])
    tracker = PredictionTracker(num_classes=C)
    tracker.update(3, np.array([0, 9]), labels)      # one right, one wrong
    tracker.update(3, np.array([0, 9]), labels)

    m = tracker.measures(3, labels)
    assert m["reliability"] == pytest.approx(0.5)
    assert m["prediction_measure"] == pytest.approx(0.5)
    assert m["prediction_measure"] == pytest.approx(1.0 - m["reliability"])
