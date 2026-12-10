"""Tests for FedCorr and FedNoRo (D-030).

Pure NumPy, so they run on the laptop.

Two kinds of test here. The ordinary ones check the maths — LID recovers a known
dimension, the GMM finds a known split. The load-bearing one is
`test_fednoro_cannot_tell_an_attacker_from_a_noisy_client`, which asserts that a
published method FAILS at the thing this project exists to do.

That is a strange test to write and worth being explicit about: it encodes the paper's
premise as an executable claim. If it ever starts failing — if FedNoRo turns out to
separate P2 from P3 after all — the contribution needs rethinking, and it is much better
to learn that from a test than from a reviewer.
"""

from __future__ import annotations

import numpy as np
import pytest

from feddiff.federated.fnll import (
    fedcorr_weights,
    fednoro_weights,
    gmm_1d,
    lid_mle,
    lid_scores,
)
from feddiff.signals.fnll_client import lid_from_probs, per_class_loss

C = 10
RNG = np.random.default_rng(0)


# --- LID -------------------------------------------------------------------


def test_lid_recovers_the_dimension_of_uniform_data():
    """On d-dimensional uniform data the MLE estimate should land near d.

    Loose bounds: the estimator is high-variance at any realistic k, which is itself
    worth knowing before trusting a per-client mean of it.
    """
    for d in (2, 5):
        x = RNG.uniform(size=(600, d))
        estimate = np.nanmean(lid_scores(x, k=20))
        assert 0.5 * d < estimate < 3.0 * d, f"d={d} gave {estimate:.2f}"


def test_lid_is_higher_for_tangled_data_than_for_clean_clusters():
    """FedCorr's premise: mislabelled points sit in messier neighbourhoods."""
    labels = np.repeat(np.arange(4), 40)
    tidy = np.eye(4)[labels] + 0.02 * RNG.normal(size=(160, 4))
    messy = RNG.normal(size=(160, 4))
    assert np.nanmean(lid_scores(messy, k=15)) > np.nanmean(lid_scores(tidy, k=15))


def test_lid_rejects_a_degenerate_neighbourhood_instead_of_returning_inf():
    """Identical points give log(1)=0 and a division by zero. NaN, not inf.

    An inf would dominate any mean it entered, so one duplicated sample would decide the
    client's whole score.
    """
    out = lid_mle(np.zeros((3, 5)))
    assert np.isnan(out).all()


def test_lid_needs_at_least_two_neighbours():
    with pytest.raises(ValueError, match=r"\[n, k>=2\]"):
        lid_mle(np.ones((4, 1)))


def test_lid_from_probs_subsamples_large_clients_reproducibly():
    probs = RNG.dirichlet(np.ones(C), size=3000)
    a = lid_from_probs(probs, max_samples=500, seed=1)
    b = lid_from_probs(probs, max_samples=500, seed=1)
    assert a == pytest.approx(b)
    assert np.isfinite(a)


# --- per-class loss --------------------------------------------------------


def test_absent_classes_are_nan_not_zero():
    """Under Dirichlet 0.5 most clients hold few classes.

    A zero would read as "this client finds that class easy", making a narrow client
    look uniformly excellent and inverting the detection entirely.
    """
    labels = np.array([2, 2, 7])
    out = per_class_loss(np.array([1.0, 3.0, 5.0]), labels, C)
    assert out[2] == pytest.approx(2.0)
    assert out[7] == pytest.approx(5.0)
    assert np.isnan(np.delete(out, [2, 7])).all()


# --- GMM -------------------------------------------------------------------


def test_gmm_separates_two_clear_groups():
    values = np.concatenate([RNG.normal(1.0, 0.1, 40), RNG.normal(5.0, 0.1, 20)])
    prob, diag = gmm_1d(values)
    assert (prob[:40] < 0.5).all()
    assert (prob[40:] > 0.5).all()
    assert diag["gmm_mu_high"] > diag["gmm_mu_low"]


def test_gmm_orients_on_the_higher_mean_regardless_of_input_order():
    """Callers rely on 'returned probability = probability of being the noisy one'."""
    low, high = RNG.normal(1.0, 0.1, 30), RNG.normal(9.0, 0.1, 30)
    a, _ = gmm_1d(np.concatenate([low, high]))
    b, _ = gmm_1d(np.concatenate([high, low]))
    assert a[:30].mean() < 0.5 < a[30:].mean()
    assert b[:30].mean() > 0.5 > b[30:].mean()


def test_gmm_refuses_to_invent_a_split_in_uniform_data():
    prob, diag = gmm_1d(np.full(30, 4.2))
    assert diag["gmm"] == "degenerate"
    assert (prob == 0.0).all()


def test_gmm_is_deterministic():
    values = np.concatenate([RNG.normal(0, 1, 50), RNG.normal(3, 1, 50)])
    np.testing.assert_allclose(gmm_1d(values)[0], gmm_1d(values)[0])


# --- FedNoRo ---------------------------------------------------------------


def make_losses(n_clean=40, n_noisy=40, n_attacker=20, classes_held=4):
    """Per-class loss vectors for a mixed federation, with non-IID class coverage."""
    rows, truth = [], []
    for group, n, base in (("p1", n_clean, 0.4), ("p2", n_noisy, 1.6), ("p3", n_attacker, 1.6)):
        for _ in range(n):
            vec = np.full(C, np.nan)
            held = RNG.choice(C, size=classes_held, replace=False)
            vec[held] = RNG.normal(base, 0.25, size=classes_held)
            rows.append(vec)
            truth.append(group)
    return np.array(rows), np.array(truth)


def test_fednoro_flags_the_high_loss_clients():
    losses, truth = make_losses()
    updates = RNG.normal(size=(len(losses), 64))
    weights, diag = fednoro_weights(losses, updates, np.full(len(losses), 500))
    assert diag["fednoro_n_noisy"] > 0
    # the clean group should keep more weight on average than the high-loss groups
    assert weights[truth == "p1"].mean() > weights[truth != "p1"].mean()


def test_fednoro_cannot_tell_an_attacker_from_a_noisy_client():
    """THE PAPER'S PREMISE, as an executable claim.

    P2 and P3 are given the SAME loss distribution here, which is the realistic case:
    an honest client with 17% human noise and an attacker who flipped one class both
    disagree with the global model about a similar fraction of their data. FedNoRo sees
    one number per client and has no way to ask WHY the loss is high.

    If this test ever fails - if FedNoRo separates them after all - the contribution
    needs rethinking. Much better to learn that here than from a reviewer.
    """
    losses, truth = make_losses()
    updates = RNG.normal(size=(len(losses), 64))
    weights, _ = fednoro_weights(losses, updates, np.full(len(losses), 500))

    p2, p3 = weights[truth == "p2"], weights[truth == "p3"]
    relative = abs(p2.mean() - p3.mean()) / max(p2.mean(), p3.mean(), 1e-9)
    assert relative < 0.25, (
        f"FedNoRo treated P2 and P3 differently ({p2.mean():.3f} vs {p3.mean():.3f}); "
        f"the premise that it cannot distinguish them needs re-examining"
    )


def test_fednoro_keeps_noisy_clients_rather_than_dropping_them():
    """The feature that makes it the closest prior work: retention, not exclusion."""
    losses, truth = make_losses()
    # noisy clients whose updates agree with the clean direction
    shared = RNG.normal(size=64)
    updates = np.stack([shared + 0.1 * RNG.normal(size=64) for _ in range(len(losses))])
    weights, _ = fednoro_weights(losses, updates, np.full(len(losses), 500))
    assert (weights[truth != "p1"] > 0).all()


def test_fednoro_falls_back_when_the_gmm_finds_no_split():
    losses = np.full((10, C), np.nan)
    losses[:, 0] = 1.0                      # every client identical
    weights, diag = fednoro_weights(losses, RNG.normal(size=(10, 8)), np.full(10, 100))
    assert diag["fednoro"] == "no_split"
    assert (weights > 0).all()


def test_fednoro_averages_only_over_classes_a_client_holds():
    """A client holding one easy class must not outrank one holding four hard ones."""
    losses = np.full((6, C), np.nan)
    losses[:3, 0] = 0.2                      # narrow, easy
    losses[3:, :4] = 2.0                     # broad, hard
    weights, _ = fednoro_weights(losses, RNG.normal(size=(6, 8)), np.full(6, 100))
    assert weights[:3].mean() > weights[3:].mean()


# --- FedCorr ---------------------------------------------------------------


def test_fedcorr_excludes_the_high_lid_group():
    lid = np.concatenate([RNG.normal(4.0, 0.3, 60), RNG.normal(9.0, 0.3, 40)])
    weights, diag = fedcorr_weights(lid, np.full(100, 500))
    assert diag["fedcorr_n_noisy"] == pytest.approx(40, abs=6)
    assert (weights[60:] == 0).sum() > 30
    assert (weights[:60] > 0).all()


def test_fedcorr_exclusion_is_total_by_default():
    """FedCorr's preprocessing drops flagged clients outright - the behaviour this
    project argues against, so it must be the default rather than a softened version."""
    lid = np.concatenate([RNG.normal(2.0, 0.2, 30), RNG.normal(8.0, 0.2, 20)])
    weights, _ = fedcorr_weights(lid, np.full(50, 100))
    assert (weights == 0).any()


def test_fedcorr_softer_variant_is_available():
    lid = np.concatenate([RNG.normal(2.0, 0.2, 30), RNG.normal(8.0, 0.2, 20)])
    weights, _ = fedcorr_weights(lid, np.full(50, 100), noisy_weight=0.3)
    assert (weights > 0).all()


def test_fedcorr_does_not_end_the_round_when_everything_is_flagged():
    weights, diag = fedcorr_weights(np.full(8, 5.0), np.full(8, 100))
    assert (weights > 0).all()


def test_fedcorr_survives_all_nan_lid():
    weights, diag = fedcorr_weights(np.full(6, np.nan), np.full(6, 100))
    assert diag["fedcorr"] == "skipped"
    assert (weights > 0).all()


# --- registration ----------------------------------------------------------


def test_both_are_registered():
    pytest.importorskip("torch", reason="laptop is edit-only")
    pytest.importorskip("flwr")
    from feddiff.federated.strategies import STRATEGIES, build_strategy

    for name in ("fedcorr", "fednoro"):
        with pytest.raises(TypeError):          # resolves, then wants real arguments
            build_strategy(name)
    assert {"fedcorr", "fednoro"} <= set(STRATEGIES)


def test_they_ask_clients_for_the_statistics_they_need():
    """Without fit_config_extras reaching the client, both silently fall back to FedAvg."""
    pytest.importorskip("torch", reason="laptop is edit-only")
    pytest.importorskip("flwr")
    from feddiff.federated.fnll import FNLL_DEFENSES

    built = FNLL_DEFENSES()
    assert built["fedcorr"].fit_config_extras(None, 1) == {"client_stats": "fedcorr"}
    assert built["fednoro"].fit_config_extras(None, 1) == {"client_stats": "fednoro"}
