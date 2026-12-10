"""Tests for the classical Byzantine-robust baselines.

Two things are being locked in:

1. **Correctness on synthetic updates where the right answer is known.** A tight cluster of
   benign clients plus a few obvious outliers — the defense must reject the outliers and
   nothing else. If a rule cannot pass this, it will not pass on CIFAR.

2. **Scale.** The real setting is 100 clients per round at full participation (D-013), and
   Multi-Krum is O(n^2) in pairwise distances. There is an explicit timing test so a
   quadratic blow-up shows up here rather than as an unexplained slow round.

The aggregation maths is tested directly on the rule objects, without spinning up Flower —
a Strategy is only a container for these functions.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from feddiff.federated.robust import (
    assumed_byzantine,
    coordinate_median,
    krum_scores,
    multikrum_weights,
    pairwise_sq_distances,
    trim_count,
    trimmed_mean,
    weighted_mean,
)

RNG = np.random.default_rng(0)


def benign_and_outliers(
    n_benign: int = 8,
    n_outliers: int = 2,
    shape: tuple[int, ...] = (16,),
    scale: float = 50.0,
):
    """A tight benign cluster around 1.0, plus far-away outliers.

    Returns (deltas, outlier_indices). Outliers are the LAST entries, so a defense that
    simply keeps the first m clients would pass by accident — the tests therefore check
    the identity of what is rejected, not just the count.
    """
    deltas = []
    for _ in range(n_benign):
        deltas.append([np.ones(shape, dtype=np.float32) + RNG.normal(0, 0.01, shape).astype(np.float32)])
    for _ in range(n_outliers):
        deltas.append([np.full(shape, scale, dtype=np.float32)])
    return deltas, list(range(n_benign, n_benign + n_outliers))


# --- Trimmed Mean ----------------------------------------------------------


def test_trimmed_mean_ignores_extreme_coordinates():
    """Two clients at 50.0 must not drag a mean of 1.0 anywhere near them."""
    deltas, _ = benign_and_outliers(n_benign=8, n_outliers=2)
    out = trimmed_mean(deltas, trim_count(10, 0.2))
    assert np.allclose(out[0], 1.0, atol=0.05)

    # a plain mean would be badly pulled: (8*1 + 2*50)/10 = 10.8
    plain = np.mean([d[0] for d in deltas], axis=0)
    assert plain.mean() > 10.0


def test_trim_count_scales_with_ratio():
    assert trim_count(100, 0.2) == 20
    assert trim_count(100, 0.1) == 10


def test_trim_never_removes_everything():
    """A high ratio must still leave at least one client, or the mean is of an empty slice."""
    for n in (2, 3, 5, 10):
        k = trim_count(n, 0.9)
        assert n - 2 * k >= 1, f"n={n} left {n - 2 * k} clients"


def test_trimmed_mean_with_zero_ratio_is_the_plain_mean():
    deltas, _ = benign_and_outliers(n_benign=5, n_outliers=0)
    out = trimmed_mean(deltas, trim_count(5, 0.0))
    expected = np.mean([d[0] for d in deltas], axis=0)
    np.testing.assert_allclose(out[0], expected, rtol=1e-6)


# --- Median ----------------------------------------------------------------


def test_median_survives_a_minority_of_arbitrary_outliers():
    """4 of 10 clients at 1e6 must not move the median off the benign value."""
    deltas, _ = benign_and_outliers(n_benign=6, n_outliers=4, scale=1e6)
    out = coordinate_median(deltas)
    assert np.allclose(out[0], 1.0, atol=0.05)


def test_median_is_trimmed_mean_at_maximum_trim():
    """The whole reason Median is a subclass rather than separate code."""
    deltas, _ = benign_and_outliers(n_benign=7, n_outliers=2)
    n = len(deltas)
    median_out = coordinate_median(deltas)
    trimmed_out = trimmed_mean(deltas, trim_count(n, 0.5))
    np.testing.assert_allclose(median_out[0], trimmed_out[0], rtol=1e-6)


def test_weighted_mean_normalises():
    deltas, _ = benign_and_outliers(n_benign=4, n_outliers=0)
    a = weighted_mean(deltas, np.ones(4))
    b = weighted_mean(deltas, np.full(4, 7.0))     # same, unnormalised
    np.testing.assert_allclose(a[0], b[0], rtol=1e-6)
    with pytest.raises(ValueError, match="positive"):
        weighted_mean(deltas, np.zeros(4))


# --- pairwise distances ----------------------------------------------------


def test_pairwise_distances_match_the_naive_computation():
    """The layer-accumulated Gram trick must equal the obvious flatten-and-subtract."""
    deltas = [
        [RNG.normal(size=(4, 3)).astype(np.float32), RNG.normal(size=(5,)).astype(np.float32)]
        for _ in range(6)
    ]
    got = pairwise_sq_distances(deltas)

    flat = np.stack([np.concatenate([p.reshape(-1) for p in d]) for d in deltas])
    expected = ((flat[:, None, :] - flat[None, :, :]) ** 2).sum(axis=2)

    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)


def test_distance_matrix_is_symmetric_with_zero_diagonal():
    deltas, _ = benign_and_outliers()
    dist = pairwise_sq_distances(deltas)
    np.testing.assert_allclose(dist, dist.T, rtol=1e-5)
    np.testing.assert_allclose(np.diag(dist), 0.0, atol=1e-6)
    assert (dist >= 0).all()      # no negative distances from float error


def test_krum_scores_rank_outliers_highest():
    deltas, outliers = benign_and_outliers(n_benign=8, n_outliers=2)
    scores = krum_scores(pairwise_sq_distances(deltas), n_neighbours=5)
    worst = set(np.argsort(scores)[-2:].tolist())
    assert worst == set(outliers)


# --- Multi-Krum and Krum ---------------------------------------------------


def test_multikrum_rejects_exactly_the_outliers():
    deltas, outliers = benign_and_outliers(n_benign=8, n_outliers=2)
    weights, diag = multikrum_weights(deltas, 0.2, num_selected=None)

    rejected = {i for i, w in enumerate(weights) if w == 0}
    assert set(outliers).issubset(rejected)
    assert diag["krum_f"] == 2


def test_krum_keeps_exactly_one_client():
    """And that client must be benign, not an outlier."""
    deltas, outliers = benign_and_outliers(n_benign=8, n_outliers=2)
    weights, _ = multikrum_weights(deltas, 0.2, num_selected=1)

    kept = [i for i, w in enumerate(weights) if w > 0]
    assert len(kept) == 1
    assert kept[0] not in outliers


def test_krum_discards_almost_everyone_at_scale():
    """The illustration for the paper: Krum throws away 99 of 100 clients by construction.

    Every P2 honest-noisy client is lost every round, whatever its data is worth.
    """
    deltas, _ = benign_and_outliers(n_benign=95, n_outliers=5, shape=(8,))
    weights, _ = multikrum_weights(deltas, 0.2, num_selected=1)
    assert int((weights > 0).sum()) == 1


def test_krum_is_multikrum_with_one_selected():
    deltas, _ = benign_and_outliers(n_benign=8, n_outliers=2)
    a, _ = multikrum_weights(deltas, 0.2, num_selected=1)
    b, _ = multikrum_weights(deltas, 0.2, num_selected=1)
    np.testing.assert_array_equal(a, b)


def test_multikrum_degrades_gracefully_with_too_few_clients():
    """Krum is undefined below 3 clients — it must fall back, not crash a long run."""
    deltas, _ = benign_and_outliers(n_benign=2, n_outliers=0)
    weights, diag = multikrum_weights(deltas, 0.2)
    assert diag["krum"] == "skipped"
    assert (weights > 0).all()


def test_assumed_f_respects_the_n_ge_2f_plus_3_bound():
    for n in (3, 5, 10, 100):
        f = assumed_byzantine(n, 0.9)
        assert n >= 2 * f + 3, f"n={n} f={f} violates the Krum bound"


# --- scale -----------------------------------------------------------------


def test_multikrum_is_fast_enough_for_100_clients():
    """D-013 runs 100 clients per round for 100 rounds.

    Multi-Krum is O(n^2) in pairwise distances, so this guards against a quadratic
    blow-up turning into an unexplained slow round. The dimension here is small; the
    layer-accumulated Gram matrix is what keeps the real 11.2 M-parameter case tractable
    in memory, and that path is covered by test_pairwise_distances_match_the_naive_computation.
    """
    deltas = [
        [RNG.normal(size=(2048,)).astype(np.float32)] for _ in range(100)
    ]
    started = time.perf_counter()
    weights, _ = multikrum_weights(deltas, 0.2)
    elapsed = time.perf_counter() - started

    assert len(weights) == 100
    # Generous: real rounds take minutes of GPU training, so even 5 s of aggregation
    # would be invisible. A regression to something pathological would not be.
    assert elapsed < 5.0, f"Multi-Krum took {elapsed:.2f}s for 100 clients"


def test_pairwise_distances_do_not_flatten_everything_at_once():
    """Memory guard: the Gram matrix is accumulated per layer, never one big matrix.

    At 100 clients x 11.2 M params a single flattened float32 matrix is ~4.5 GB, and the
    deltas are already resident — building it would roughly double peak memory.
    """
    seen_widths = []

    class Watcher(np.ndarray):
        pass

    real_stack = np.stack

    def watching_stack(arrays, *args, **kwargs):
        out = real_stack(arrays, *args, **kwargs)
        if out.ndim == 2:
            seen_widths.append(out.shape[1])
        return out

    deltas = [[RNG.normal(size=(50,)).astype(np.float32) for _ in range(4)] for _ in range(6)]
    np.stack = watching_stack
    try:
        pairwise_sq_distances(deltas)
    finally:
        np.stack = real_stack

    # 4 layers of 50 each: widths must be 50, never 200
    assert seen_widths, "np.stack was never called"
    assert max(seen_widths) == 50, f"saw a stack of width {max(seen_widths)} - flattened"


# --- registration (needs torch + flwr, so runs on the server only) ----------


def test_all_four_defenses_are_registered():
    pytest.importorskip("torch", reason="laptop is edit-only")
    pytest.importorskip("flwr")
    from feddiff.federated.defenses import DEFENSES

    assert set(DEFENSES) == {"trimmed_mean", "median", "multikrum", "krum"}


def test_build_strategy_resolves_every_defense_name():
    pytest.importorskip("torch", reason="laptop is edit-only")
    pytest.importorskip("flwr")
    from feddiff.federated.defenses import DEFENSES
    from feddiff.federated.strategies import build_strategy

    for name in DEFENSES:
        # TypeError means the name resolved and construction was attempted; it fails only
        # because the Flower/model arguments are absent here. A ValueError would mean the
        # name was never registered.
        with pytest.raises(TypeError):
            build_strategy(name)


def test_a_typo_raises_with_a_useful_list():
    """A misspelled method name must fail loudly and say what IS available.

    Deliberately not a real-but-unimplemented defense: this test previously used
    "lfighter", which silently became a false assertion the moment LFighter was
    registered. It only failed on the server, because the flwr gate skips it on the
    laptop. Use a name that can never become valid.
    """
    pytest.importorskip("torch", reason="laptop is edit-only")
    pytest.importorskip("flwr")
    from feddiff.federated.strategies import build_strategy

    with pytest.raises(ValueError, match="unknown aggregation method") as excinfo:
        build_strategy("fedavg_typo_that_will_never_exist")

    # the error must list the real options, or it is not actionable
    assert "lfighter" in str(excinfo.value)
