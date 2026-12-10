"""Tests for FoolsGold, CONTRA and LFighter.

Pure NumPy, so they run on the laptop.

The load-bearing test here is `test_foolsgold_also_penalises_honest_but_correlated_clients`
— it demonstrates FedDiff's motivating claim on a published baseline. FoolsGold cannot
distinguish "similar because coordinated" from "similar because human annotators confuse the
same classes", and that inability is the paper's premise.
"""

from __future__ import annotations

import numpy as np
import pytest

from feddiff.federated.similarity import (
    contra_weights,
    cosine_matrix,
    foolsgold_weights,
    lfighter_weights,
    most_moved_classes,
)

C, FEAT = 10, 8
SOURCE, TARGET = 5, 3
RNG = np.random.default_rng(0)


# The real feature is the flattened output-layer block: 10 classes x 513 = 5130 numbers.
# 512 is used here to keep the tests fast while staying in the regime where unrelated
# clients have cosine ~ 1/sqrt(d) ~ 0.04. At a small dim like 32 that baseline rises to
# ~0.18 and CONTRA's 0.1 threshold flags every client - see the note in similarity.py.
DIM = 512


def diverse(n: int, dim: int = DIM) -> np.ndarray:
    """Honest clients with different data: near-orthogonal directions."""
    return RNG.normal(size=(n, dim))


def colluding(n: int, dim: int = DIM, jitter: float = 0.02) -> np.ndarray:
    """A group pursuing one objective: one direction plus small noise."""
    base = RNG.normal(size=dim)
    return np.stack([base + jitter * RNG.normal(size=dim) for _ in range(n)])


# --- cosine matrix ---------------------------------------------------------


def test_cosine_matrix_is_symmetric_with_zero_diagonal():
    cs = cosine_matrix(diverse(6))
    np.testing.assert_allclose(cs, cs.T, atol=1e-9)
    np.testing.assert_allclose(np.diag(cs), 0.0)
    assert (np.abs(cs) <= 1.0 + 1e-9).all()


def test_identical_rows_have_similarity_one():
    x = np.stack([np.ones(5), np.ones(5), -np.ones(5)])
    cs = cosine_matrix(x)
    assert cs[0, 1] == pytest.approx(1.0)
    assert cs[0, 2] == pytest.approx(-1.0)


def test_zero_rows_do_not_produce_nan():
    cs = cosine_matrix(np.stack([np.zeros(4), np.ones(4)]))
    assert np.isfinite(cs).all()


# --- FoolsGold -------------------------------------------------------------


def test_foolsgold_penalises_a_colluding_group():
    """Its intended behaviour: sybils converge on one direction and lose weight."""
    history = np.concatenate([diverse(8), colluding(4)])
    weights, _ = foolsgold_weights(history)
    assert weights[8:].mean() < weights[:8].mean()


def test_foolsgold_also_penalises_honest_but_correlated_clients():
    """FEDDIFF'S MOTIVATING CLAIM, demonstrated on a published baseline.

    Human annotation confusions are systematic: annotators confuse the same class pairs, so
    honest noisy clients drift in a shared direction. FoolsGold sees only similarity, and
    has no way to ask WHY these clients agree — so it penalises them exactly as it would a
    sybil group.

    Here the correlated group is honest, and FoolsGold still down-weights it. That is the
    cost of binary thinking, measured rather than asserted.
    """
    clean = diverse(8)
    # honest clients whose noise happens to share a direction - more jitter than colluders,
    # because human error is correlated but not coordinated
    correlated_honest = colluding(6, jitter=0.35)

    weights, _ = foolsgold_weights(np.concatenate([clean, correlated_honest]))
    assert weights[8:].mean() < weights[:8].mean(), (
        "FoolsGold should down-weight correlated-but-honest clients - if it does not, "
        "the motivating premise needs re-examining"
    )


def test_foolsgold_weights_stay_in_range():
    weights, _ = foolsgold_weights(np.concatenate([diverse(6), colluding(3)]))
    assert ((weights >= 0) & (weights <= 1)).all()


def test_foolsgold_handles_a_single_client():
    weights, diag = foolsgold_weights(diverse(1))
    assert diag["foolsgold"] == "skipped"
    assert weights[0] == 1.0


def test_foolsgold_falls_back_when_everyone_is_identical():
    """All-identical clients would otherwise zero the entire round."""
    weights, diag = foolsgold_weights(np.ones((5, 10)))
    assert diag["foolsgold"] == "degenerate"
    assert (weights > 0).all()


# --- CONTRA ----------------------------------------------------------------


def test_contra_erodes_reputation_of_persistently_similar_clients():
    """The difference from FoolsGold: it remembers across rounds.

    Note the feature dimension matters here - see DIM above. CONTRA's threshold is
    calibrated against the ~1/sqrt(d) baseline similarity of unrelated clients.
    """
    history = np.concatenate([diverse(8), colluding(4)])
    reputation = np.ones(12)

    for _ in range(5):
        _, reputation, _ = contra_weights(history, reputation)

    assert reputation[8:].mean() < reputation[:8].mean()
    assert reputation[8:].mean() < 0.9      # visibly eroded, not marginally


def test_contra_reputation_stays_in_range():
    reputation = np.ones(10)
    for _ in range(20):
        _, reputation, _ = contra_weights(diverse(10), reputation)
    assert ((reputation > 0) & (reputation <= 1.0)).all()


def test_contra_weight_combines_alignment_and_reputation():
    """A client with a damaged reputation is penalised even when this round looks fine."""
    history = diverse(6)
    good = np.ones(6)
    damaged = np.ones(6)
    damaged[0] = 0.1

    w_good, _, _ = contra_weights(history, good)
    w_damaged, _, _ = contra_weights(history, damaged)
    assert w_damaged[0] < w_good[0]


def test_contra_top_k_is_more_robust_than_a_single_maximum():
    """k > 1 means one accidental near-match does not condemn a client."""
    history = diverse(10)
    history[1] = history[0] + 0.001 * RNG.normal(size=history.shape[1])  # one close pair

    w1, _, _ = contra_weights(history, np.ones(10), k=1)
    w3, _, _ = contra_weights(history, np.ones(10), k=3)
    assert w3[0] > w1[0]


def test_contra_handles_a_single_client():
    weights, reputation, diag = contra_weights(diverse(1), np.ones(1))
    assert diag["contra"] == "skipped"
    assert weights[0] == 1.0


# --- LFighter --------------------------------------------------------------


def blocks_with_attack(n_benign: int = 8, n_attackers: int = 2) -> tuple[np.ndarray, list[int]]:
    """Output-layer blocks where attackers push hard on the SOURCE and TARGET rows."""
    blocks = RNG.normal(scale=0.01, size=(n_benign + n_attackers, C, FEAT))
    for i in range(n_benign, n_benign + n_attackers):
        blocks[i, SOURCE, :] -= 1.0      # push the source class down
        blocks[i, TARGET, :] += 1.0      # and the target class up
    return blocks, list(range(n_benign, n_benign + n_attackers))


def test_most_moved_classes_finds_the_attacked_pair():
    blocks, _ = blocks_with_attack()
    found = set(most_moved_classes(blocks))
    assert found == {SOURCE, TARGET}


def test_lfighter_rejects_the_attacker_cluster():
    blocks, attackers = blocks_with_attack(n_benign=8, n_attackers=2)
    weights, diag = lfighter_weights(blocks)

    rejected = {i for i, w in enumerate(weights) if w == 0}
    assert rejected == set(attackers)
    assert {diag["lfighter_source_class"], diag["lfighter_target_class"]} == {SOURCE, TARGET}


def test_lfighter_uses_the_official_dissimilarity_rule_by_default():
    """D-034. The published rule is a score, not a minority assumption.

    This test previously asserted `"minority"`, which is what our reimplementation did and
    what the official code does only in the degenerate case where every within-cluster
    cosine is positive. Asserting it froze that bug in place.
    """
    blocks, _ = blocks_with_attack(n_benign=9, n_attackers=3)
    _, diag = lfighter_weights(blocks)
    assert diag["lfighter_rule"] == "dissimilarity"
    assert diag["lfighter_rejected"] == 3
    # Both cluster scores must exist and differ, or the rejection was arbitrary.
    assert diag["lfighter_ds0"] != diag["lfighter_ds1"]


def test_lfighter_minority_rule_is_still_reachable_for_reproduction():
    """Numbers measured before the D-034 correction must remain regenerable."""
    blocks, _ = blocks_with_attack(n_benign=9, n_attackers=3)
    _, diag = lfighter_weights(blocks, rule="minority")
    assert diag["lfighter_rule"] == "minority"
    assert diag["lfighter_rejected"] == 3


def test_dissimilarity_collapses_to_the_size_ratio_when_cosines_are_positive():
    """D-034, the detail that made the old reimplementation look faithful.

    `cosine_similarity(g) - eye(n)` leaves a ZERO on the diagonal and the official `min`
    includes it, so when every within-cluster cosine is positive `mincs` is identically 0
    and the score is exactly n/m -- at which point "reject the lower score" IS "reject the
    minority". Our old rule assumed this case unconditionally.
    """
    from feddiff.federated.similarity import _dissimilarity

    aligned = np.tile(np.array([1.0, 1.0, 1.0]), (4, 1)) + RNG.normal(scale=1e-3, size=(4, 3))
    assert _dissimilarity(aligned, m=10) == pytest.approx(4 / 10, abs=1e-6)


def test_dissimilarity_rises_when_a_cluster_is_internally_opposed():
    """A diverse cluster scores HIGHER and is therefore the one LFighter keeps."""
    from feddiff.federated.similarity import _dissimilarity

    opposed = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    assert _dissimilarity(opposed, m=10) > 4 / 10


def test_paper_density_discriminates_where_the_released_code_cancels():
    """D-034/D-044. The released code's density term carries no information on a tight
    cluster; the published one carries nearly all of it.

    `_dissimilarity` returns (n/m) * dns. Dividing by n/m isolates dns, which is 1.0 for a
    tight cluster -- the degenerate case where `min()` picks the zeroed diagonal. The
    paper's version excludes the diagonal and returns the mean maximum pairwise angle,
    which is near 0 for a tight cluster and large for a diverse one.
    """
    from feddiff.federated.similarity import _dissimilarity, _inverse_density_paper

    tight = np.tile(np.array([1.0, 1.0, 1.0]), (4, 1)) + RNG.normal(scale=1e-3, size=(4, 3))
    loose = np.array([[1.0, 0.0, 0.0], [-1.0, 0.1, 0.0],
                      [0.0, 1.0, 0.0], [0.0, -1.0, 0.1]])

    # released code: the density term is identically 1 on a tight cluster
    assert _dissimilarity(tight, m=10) / 0.4 == pytest.approx(1.0, abs=1e-6)

    # paper: near zero for a tight cluster, large for a diverse one
    assert _inverse_density_paper(tight) < 0.05
    assert _inverse_density_paper(loose) > 1.5


def test_lfighter_paper_rule_is_selectable_and_reports_itself():
    blocks, attackers = blocks_with_attack(n_benign=8, n_attackers=2)
    weights, diag = lfighter_weights(blocks, rule="paper")
    assert diag["lfighter_rule"] == "paper_density"
    assert {i for i, w in enumerate(weights) if w == 0} == set(attackers)


def test_paper_density_treats_a_singleton_as_maximally_dissimilar():
    """Undefined in the paper. pi keeps the singleton, which never invents an attacker."""
    from feddiff.federated.similarity import _inverse_density_paper

    assert _inverse_density_paper(np.array([[1.0, 2.0, 3.0]])) == pytest.approx(np.pi)


def test_lfighter_most_moved_uses_l2_rows_plus_absolute_bias():
    """Official ranking: sum_i ||dw_ic||_2 + sum_i |db_ic|, bias ranked but not clustered."""
    from feddiff.federated.similarity import _lfighter_most_moved

    blocks = np.zeros((2, 4, 3))        # 2 clients, 4 classes, 2 weights + 1 bias
    blocks[:, 1, :2] = [3.0, 4.0]       # class 1: L2 norm 5 per client  -> 10
    blocks[:, 2, 2] = 6.0               # class 2: bias only             -> 12
    blocks[:, 3, :2] = [1.0, 0.0]       # class 3: L2 norm 1 per client  -> 2
    assert set(_lfighter_most_moved(blocks, has_bias=True)) == {1, 2}


def test_lfighter_is_deterministic_for_a_given_seed():
    """k-means restarts must not make the defense irreproducible across runs."""
    blocks, _ = blocks_with_attack()
    a, _ = lfighter_weights(blocks, seed=42)
    b, _ = lfighter_weights(blocks, seed=42)
    np.testing.assert_array_equal(a, b)


def test_lfighter_scales_to_a_hundred_clients():
    """D-013 runs 100 clients per round."""
    blocks, attackers = blocks_with_attack(n_benign=80, n_attackers=20)
    weights, diag = lfighter_weights(blocks)
    rejected = {i for i, w in enumerate(weights) if w == 0}
    # the attacker cluster should dominate what is rejected
    assert len(rejected & set(attackers)) >= 18


def test_lfighter_skips_when_there_are_too_few_clients():
    blocks, _ = blocks_with_attack(n_benign=2, n_attackers=0)
    weights, diag = lfighter_weights(blocks)
    assert diag["lfighter"] == "skipped"
    assert (weights > 0).all()


def test_lfighter_does_not_reject_everyone_when_no_attack_is_present():
    """With only benign clients the split is arbitrary, but most must survive."""
    blocks = RNG.normal(scale=0.01, size=(10, C, FEAT))
    weights, _ = lfighter_weights(blocks)
    assert weights.sum() >= 5


# --- registration ----------------------------------------------------------


def test_all_three_are_registered():
    pytest.importorskip("torch", reason="laptop is edit-only")
    pytest.importorskip("flwr")
    from feddiff.federated.strategies import STRATEGIES, build_strategy

    build_strategy("fedavg") if False else None
    for name in ("foolsgold", "contra", "lfighter"):
        with pytest.raises(TypeError):
            build_strategy(name)
    assert {"foolsgold", "contra", "lfighter"} <= set(STRATEGIES)
