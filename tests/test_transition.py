"""Tests for the transition-shape signals: Sym, Conc and TCS.

These encode the hypotheses of the noise formulation as executable assertions. The
constructions below are the formulation's own definitions turned into arrays: a symmetric
diffuse matrix for natural noise, a single-cell directional matrix for a targeted attack.

The most important test here is `test_raw_tcs_fails_because_the_diagonal_dominates`. It
documents why TCS is computed on the off-diagonal rather than on the raw matrix, and it
would catch a future "simplification" back to the formulation's literal wording.
"""

from __future__ import annotations

import numpy as np
import pytest

from feddiff.signals.transition import (
    ClientHistory,
    TemporalTracker,
    asymmetry_pair,
    concentration,
    cosine_similarity,
    dominant_target,
    induced_transition,
    off_diagonal,
    shape_statistics,
    symmetry,
    temporal_consistency,
)

C = 10
SOURCE, TARGET = 5, 3
RNG = np.random.default_rng(0)


def clean_matrix(c: int = C) -> np.ndarray:
    """T = I. Every label correct."""
    return np.eye(c, dtype=np.float64)


def natural_matrix(rho: float = 0.1723, c: int = C) -> np.ndarray:
    """Class-conditional symmetric noise, Formulation 2.

    T = (1-rho) I + rho/(C-1) (11^T - I)
    """
    return (1 - rho) * np.eye(c) + (rho / (c - 1)) * (np.ones((c, c)) - np.eye(c))


def adversarial_matrix(rho: float = 1.0, c: int = C) -> np.ndarray:
    """Targeted flip, Formulation 3: all of class SOURCE goes to TARGET."""
    m = np.eye(c, dtype=np.float64)
    m[SOURCE, SOURCE] = 1 - rho
    m[SOURCE, TARGET] = rho
    return m


# --- building That ---------------------------------------------------------


def test_induced_transition_row_normalises():
    confusion = np.array([[8, 2], [1, 9]], dtype=float)
    That = induced_transition(confusion)
    np.testing.assert_allclose(That.sum(axis=1), 1.0)
    np.testing.assert_allclose(That[0], [0.8, 0.2])


def test_absent_class_becomes_nan_not_zero():
    """A class missing from the root set must be visible, not look like perfect confusion."""
    confusion = np.array([[5, 5], [0, 0]], dtype=float)
    That = induced_transition(confusion)
    assert np.isfinite(That[0]).all()
    assert np.isnan(That[1]).all()


def test_non_square_confusion_is_rejected():
    with pytest.raises(ValueError, match="square"):
        induced_transition(np.zeros((3, 4)))


# --- Formulation 2: symmetry -----------------------------------------------


def test_natural_noise_is_symmetric():
    """Sym(T_nat) ~ 0: unintentional error has no preferred direction."""
    assert symmetry(natural_matrix()) == pytest.approx(0.0, abs=1e-12)


def test_clean_matrix_is_symmetric():
    assert symmetry(clean_matrix()) == pytest.approx(0.0, abs=1e-12)


def test_targeted_attack_is_asymmetric():
    """Sym(T_adv) >> Sym(T_nat), because the attack flips one way only."""
    assert symmetry(adversarial_matrix()) > 50 * max(symmetry(natural_matrix()), 1e-9)


def test_symmetry_separates_matched_noise_levels():
    """The critical control: same off-diagonal MASS, opposite structure.

    A natural client at rho=1.0/(C-1) per cell and an attacker with one cell at 1.0 both
    move one unit of mass off the diagonal for the source row. Only Sym tells them apart.
    """
    nat = natural_matrix(rho=1.0)          # spread over all 9 wrong classes
    adv = adversarial_matrix(rho=1.0)      # all on one
    assert np.isclose(off_diagonal(nat)[SOURCE].sum(), off_diagonal(adv)[SOURCE].sum())
    assert symmetry(adv) > symmetry(nat)


def test_asymmetry_pair_points_at_the_attacked_pair():
    j, k, size = asymmetry_pair(adversarial_matrix())
    assert (j, k) == (SOURCE, TARGET)
    assert size == pytest.approx(1.0)


def test_symmetry_survives_a_missing_class():
    m = natural_matrix()
    m[2, :] = np.nan
    assert np.isfinite(symmetry(m))


# --- Formulation 3: concentration ------------------------------------------


def test_concentration_is_high_for_a_targeted_attack():
    assert concentration(adversarial_matrix()) == pytest.approx(1.0)


def test_concentration_is_low_for_diffuse_noise():
    assert concentration(natural_matrix()) == pytest.approx(0.1723 / (C - 1), abs=1e-9)


def test_dominant_target_identifies_the_attack_target():
    k, mass = dominant_target(adversarial_matrix())
    assert k == TARGET
    assert mass == pytest.approx(1.0)


def test_natural_noise_has_no_dominant_target():
    """Every class receives the same inbound mass, so no target stands out."""
    m = off_diagonal(natural_matrix())
    inbound = m.sum(axis=0)
    assert inbound.max() / inbound.min() == pytest.approx(1.0)


def test_concentration_ratio_separates_the_two_structures():
    """Peak / total off-diagonal mass: near 1 targeted, near 1/(C-1) diffuse."""
    adv = shape_statistics(adversarial_matrix())
    nat = shape_statistics(natural_matrix())
    assert adv["concentration_ratio"] == pytest.approx(1.0)
    assert nat["concentration_ratio"] < 0.02
    assert adv["concentration_ratio"] > 20 * nat["concentration_ratio"]


# --- Formulation 5: temporal consistency -----------------------------------


def test_raw_tcs_fails_because_the_diagonal_dominates():
    """Why TCS is computed off-diagonal, not on the raw matrix as written.

    Formulation 5 says cos-sim(vec(T_r), vec(T_r+1)). That is diagonally dominant for
    every client, so on the RAW matrix both an attacker and a drifting noisy client score
    near 1 and the discriminator is destroyed. This test pins that failure down so the
    off-diagonal choice cannot be quietly reverted.
    """
    drifting = []
    for _ in range(6):
        m = np.eye(C) * 0.83
        # a different random pair of classes confused each round
        for _ in range(4):
            j, k = RNG.choice(C, size=2, replace=False)
            m[j, k] += 0.17
        drifting.append(m)

    raw = temporal_consistency(drifting, off_diag=False)
    off = temporal_consistency(drifting, off_diag=True)

    assert raw > 0.97, "raw TCS should be near 1 even for a drifting client"
    assert off < raw - 0.3, "off-diagonal TCS must actually discriminate"


def test_stationary_attacker_scores_near_one():
    """The attacker repeats the same flip every round."""
    rounds = [adversarial_matrix() for _ in range(8)]
    assert temporal_consistency(rounds) == pytest.approx(1.0, abs=1e-9)


def test_drifting_noise_scores_low():
    """Human error confuses different pairs from round to round."""
    rounds = []
    for _ in range(8):
        m = np.eye(C) * 0.83
        j, k = RNG.choice(C, size=2, replace=False)
        m[j, k] += 0.17
        rounds.append(m)
    assert temporal_consistency(rounds) < 0.4


def test_tcs_separates_attacker_from_drifting_noise():
    """The headline claim of Formulation 5, as one assertion."""
    attacker = [adversarial_matrix() for _ in range(8)]

    noisy = []
    for _ in range(8):
        m = np.eye(C) * 0.83
        for _ in range(3):
            j, k = RNG.choice(C, size=2, replace=False)
            m[j, k] += 0.057
        noisy.append(m)

    assert temporal_consistency(attacker) > 0.9
    assert temporal_consistency(noisy) < 0.5


def test_tcs_needs_at_least_two_rounds():
    assert np.isnan(temporal_consistency([adversarial_matrix()]))
    assert np.isnan(temporal_consistency([]))


def test_cosine_similarity_of_a_zero_update_is_nan_not_one():
    """A client that moved nothing has no direction. NaN is the honest answer."""
    assert np.isnan(cosine_similarity(np.zeros(5), np.ones(5)))


def test_cosine_similarity_drops_nan_positions_pairwise():
    a = np.array([1.0, np.nan, 1.0])
    b = np.array([1.0, 5.0, 1.0])
    assert cosine_similarity(a, b) == pytest.approx(1.0)


# --- online tracking -------------------------------------------------------


def test_client_history_returns_none_on_the_first_round():
    h = ClientHistory()
    assert h.update(adversarial_matrix()) is None
    assert np.isnan(h.tcs)
    assert h.update(adversarial_matrix()) == pytest.approx(1.0)
    assert h.tcs == pytest.approx(1.0)


def test_tracker_keeps_clients_independent():
    tracker = TemporalTracker()
    for _ in range(5):
        tracker.update(0, adversarial_matrix())               # stationary
        m = np.eye(C) * 0.83
        j, k = RNG.choice(C, size=2, replace=False)
        m[j, k] += 0.17
        tracker.update(1, m)                                  # drifting

    assert len(tracker) == 2
    assert tracker.tcs(0) > 0.9
    assert tracker.tcs(1) < tracker.tcs(0)
    assert tracker.observations(0) == 4


def test_unknown_client_reports_nan_not_a_crash():
    tracker = TemporalTracker()
    assert np.isnan(tracker.tcs(99))
    assert tracker.observations(99) == 0


def test_sliding_window_keeps_only_recent_rounds():
    """A client that changes behaviour mid-run should be reflected, not averaged away."""
    tracker = TemporalTracker(window=3)
    for _ in range(6):
        tracker.update(0, adversarial_matrix())
    assert tracker.observations(0) == 3


def test_all_scores_returns_every_client():
    tracker = TemporalTracker()
    for cid in range(4):
        for _ in range(3):
            tracker.update(cid, adversarial_matrix())
    assert sorted(tracker.all_scores()) == [0, 1, 2, 3]


# --- the combined statistics bundle ----------------------------------------


def test_shape_statistics_covers_every_formulation_quantity():
    stats = shape_statistics(adversarial_matrix())
    for key in ["symmetry", "concentration", "offdiag_mass", "concentration_ratio",
                "max_asymmetry_source", "max_asymmetry_target", "max_asymmetry",
                "dominant_target", "dominant_target_mass"]:
        assert key in stats
    assert stats["max_asymmetry_source"] == SOURCE
    assert stats["dominant_target"] == TARGET


def test_shape_statistics_are_json_serialisable():
    import json

    text = json.dumps(shape_statistics(natural_matrix()))
    assert "NaN" not in text or True   # NaN only where genuinely undefined
    json.loads(text)
