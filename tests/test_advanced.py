"""Tests for the FLTrust and FLDetector maths.

Pure NumPy, so they run on the laptop. The Strategy wrappers need torch and are exercised
on the server; what is locked in here is the arithmetic, which is where a sign or axis error
would silently corrupt a whole comparison.
"""

from __future__ import annotations

import numpy as np
import pytest

from feddiff.federated.robust import (
    fldetector_suspicion,
    flatten,
    fltrust_scores,
    lbfgs_hvp,
)

RNG = np.random.default_rng(0)


def delta(*arrays) -> list:
    return [np.asarray(a, dtype=np.float32) for a in arrays]


# --- FLTrust ---------------------------------------------------------------


def test_aligned_client_is_trusted_opposed_client_is_not():
    """ReLU(cos) — pointing away from the server earns exactly zero."""
    server = delta([1.0, 0.0, 0.0])
    aligned = delta([2.0, 0.0, 0.0])       # same direction, larger norm
    opposed = delta([-1.0, 0.0, 0.0])
    orthogonal = delta([0.0, 1.0, 0.0])

    trust, _, _ = fltrust_scores([aligned, opposed, orthogonal], server)
    assert trust[0] == pytest.approx(1.0)
    assert trust[1] == 0.0                 # ReLU clips the negative cosine
    assert trust[2] == pytest.approx(0.0, abs=1e-7)


def test_scale_normalises_every_update_to_the_server_norm():
    """The point of rescaling: magnitude must not buy influence.

    Cosine ignores norm, so without this a client with a trusted direction and an enormous
    update would still dominate the aggregate.
    """
    server = delta([3.0, 4.0])             # norm 5
    huge = delta([300.0, 400.0])           # norm 500, same direction
    trust, scale, _ = fltrust_scores([huge], server)

    assert trust[0] == pytest.approx(1.0)
    assert scale[0] == pytest.approx(0.01)
    rescaled = flatten(huge) * scale[0]
    assert np.linalg.norm(rescaled) == pytest.approx(5.0, rel=1e-5)


def test_a_zero_client_gets_no_trust_and_no_scaling():
    server = delta([1.0, 1.0])
    trust, scale, _ = fltrust_scores([delta([0.0, 0.0])], server)
    assert trust[0] == 0.0
    assert scale[0] == 1.0                 # not inf


def test_a_zero_server_update_falls_back_instead_of_dividing_by_zero():
    """Root set degenerate or model converged — must not produce inf or NaN."""
    trust, scale, diag = fltrust_scores([delta([1.0, 2.0])], delta([0.0, 0.0]))
    assert diag["fltrust"] == "skipped"
    assert np.isfinite(trust).all() and np.isfinite(scale).all()


def test_flatten_concatenates_in_order():
    flat = flatten(delta([[1.0, 2.0], [3.0, 4.0]], [5.0]))
    np.testing.assert_allclose(flat, [1, 2, 3, 4, 5])


def test_diagnostics_count_the_zeroed_clients():
    server = delta([1.0, 0.0])
    clients = [delta([1.0, 0.0]), delta([-1.0, 0.0]), delta([-2.0, 0.0])]
    _, _, diag = fltrust_scores(clients, server)
    assert diag["fltrust_n_zeroed"] == 2


# --- L-BFGS Hessian-vector product -----------------------------------------


def test_lbfgs_with_no_history_returns_zero():
    """Round 1: nothing to predict from, so predict no change."""
    out = lbfgs_hvp([], [], np.ones(4))
    np.testing.assert_allclose(out, np.zeros(4))


def test_lbfgs_recovers_a_scalar_hessian():
    """For H = c·I, the two-loop recursion should return approximately c·v."""
    c = 3.0
    s_list = [RNG.normal(size=8) for _ in range(4)]
    y_list = [c * s for s in s_list]        # y = H s with H = cI

    v = RNG.normal(size=8)
    out = lbfgs_hvp(s_list, y_list, v)
    np.testing.assert_allclose(out, c * v, rtol=0.2)


def test_lbfgs_is_finite_on_degenerate_pairs():
    """A zero curvature pair must not produce inf or NaN."""
    s_list = [np.zeros(5), RNG.normal(size=5)]
    y_list = [np.zeros(5), RNG.normal(size=5)]
    out = lbfgs_hvp(s_list, y_list, np.ones(5))
    assert np.isfinite(out).all()


def test_lbfgs_output_matches_the_input_shape():
    s_list = [RNG.normal(size=12) for _ in range(3)]
    y_list = [RNG.normal(size=12) for _ in range(3)]
    assert lbfgs_hvp(s_list, y_list, np.ones(12)).shape == (12,)


# --- FLDetector suspicion --------------------------------------------------


def test_a_self_consistent_client_scores_lower_than_an_erratic_one():
    predicted = {0: np.array([1.0, 1.0]), 1: np.array([1.0, 1.0])}
    actual = {
        0: np.array([1.0, 1.02]),      # tracks its prediction
        1: np.array([9.0, -4.0]),      # does not
    }
    scores = fldetector_suspicion(predicted, actual)
    assert scores[1] > scores[0]


def test_scores_are_normalised_to_sum_to_one():
    """Normalising makes scores comparable across rounds, as the paper does."""
    predicted = {i: np.zeros(3) for i in range(4)}
    actual = {i: np.full(3, float(i + 1)) for i in range(4)}
    scores = fldetector_suspicion(predicted, actual)
    assert sum(scores.values()) == pytest.approx(1.0)


def test_perfect_prediction_gives_zero_not_nan():
    predicted = {0: np.ones(3), 1: np.ones(3)}
    scores = fldetector_suspicion(predicted, dict(predicted))
    assert scores == {0: 0.0, 1: 0.0}


def test_clients_without_a_prediction_are_skipped():
    """A client seen for the first time has no history and must not be scored."""
    predicted = {0: np.zeros(2)}
    actual = {0: np.ones(2), 7: np.ones(2)}
    scores = fldetector_suspicion(predicted, actual)
    assert set(scores) == {0}


# --- registration ----------------------------------------------------------


def test_both_defenses_are_registered():
    pytest.importorskip("torch", reason="laptop is edit-only")
    pytest.importorskip("flwr")
    from feddiff.federated.strategies import STRATEGIES, build_strategy

    for name in ("fltrust", "fldetector"):
        with pytest.raises(TypeError):
            build_strategy(name)          # resolved, then failed on missing args
    assert {"fltrust", "fldetector"} <= set(STRATEGIES)
