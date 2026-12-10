"""Tests for the data layer.

Everything here is pure NumPy, so it runs on the laptop without torch or torchvision.
The properties being locked in are the ones whose failure would silently corrupt results:
disjoint partitions, exact population counts, no root-set leakage, and a registry that
records what actually happened rather than what the config asked for.
"""

from __future__ import annotations

import numpy as np
import pytest

from feddiff.data.cifar_n import (
    CIFAR10N_VARIANTS,
    CifarNError,
    noise_rate,
    variant_table,
)
from feddiff.data.partition import (
    PartitionError,
    dirichlet_partition,
    iid_partition,
    partition_summary,
)
from feddiff.data.populations import (
    Profile,
    apply_label_flip,
    assign_profiles,
    build_client_labels,
)
from feddiff.data.registry import ClientRegistry
from feddiff.data.root_set import RootSetError, assert_root_set_isolated, carve_root_set

NUM_CLASSES = 10


@pytest.fixture
def labels():
    """5000 samples, 10 classes, perfectly balanced — a miniature CIFAR-10."""
    return np.repeat(np.arange(NUM_CLASSES), 500)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# --- partitioning ----------------------------------------------------------


def test_dirichlet_partition_is_disjoint_and_complete(labels, rng):
    parts = dirichlet_partition(labels, num_clients=20, alpha=0.5, rng=rng)
    assert len(parts) == 20
    everything = np.concatenate(parts)
    assert len(everything) == len(labels)
    assert len(np.unique(everything)) == len(labels)


def test_dirichlet_respects_min_samples(labels, rng):
    parts = dirichlet_partition(
        labels, num_clients=20, alpha=0.5, rng=rng, min_samples_per_client=50
    )
    assert min(len(p) for p in parts) >= 50


def test_smaller_alpha_is_more_skewed(labels):
    """The defining property of Dirichlet partitioning — worth asserting, not assuming."""

    def concentration(alpha: float, seed: int) -> float:
        parts = dirichlet_partition(
            labels, num_clients=20, alpha=alpha,
            rng=np.random.default_rng(seed), min_samples_per_client=1,
        )
        summary = partition_summary(parts, labels, NUM_CLASSES)
        shares = summary / np.maximum(summary.sum(axis=1, keepdims=True), 1)
        return float(np.mean(shares.max(axis=1)))  # mean dominant-class share

    skewed = np.mean([concentration(0.1, s) for s in range(5)])
    even = np.mean([concentration(10.0, s) for s in range(5)])
    assert skewed > even


def test_partition_raises_when_infeasible(labels, rng):
    with pytest.raises(PartitionError, match="cannot give"):
        dirichlet_partition(
            labels, num_clients=1000, alpha=0.5, rng=rng, min_samples_per_client=100
        )


def test_iid_partition_is_balanced(labels, rng):
    parts = iid_partition(labels, num_clients=10, rng=rng)
    sizes = [len(p) for p in parts]
    assert max(sizes) - min(sizes) <= 1


def test_partition_summary_counts_correctly(labels, rng):
    parts = dirichlet_partition(labels, num_clients=5, alpha=1.0, rng=rng)
    summary = partition_summary(parts, labels, NUM_CLASSES)
    assert summary.sum() == len(labels)
    # every class column must total that class's true frequency
    np.testing.assert_array_equal(summary.sum(axis=0), np.full(NUM_CLASSES, 500))


# --- population assignment -------------------------------------------------


def test_profiles_sum_to_num_clients_exactly(rng):
    """D-015: 40/40/20 at 100 clients must be exactly 40/40/20, not 39/40/20."""
    profiles = assign_profiles(
        100,
        {Profile.P1_BENIGN: 0.4, Profile.P2_NOISY: 0.4, Profile.P3_ATTACKER: 0.2},
        rng,
    )
    assert len(profiles) == 100
    assert profiles.count(Profile.P1_BENIGN) == 40
    assert profiles.count(Profile.P2_NOISY) == 40
    assert profiles.count(Profile.P3_ATTACKER) == 20


def test_profile_counts_survive_awkward_fractions(rng):
    """Largest-remainder must not drop or duplicate a client."""
    for n in (7, 13, 33, 99, 101):
        profiles = assign_profiles(
            n,
            {Profile.P1_BENIGN: 1 / 3, Profile.P2_NOISY: 1 / 3, Profile.P3_ATTACKER: 1 / 3},
            np.random.default_rng(n),
        )
        assert len(profiles) == n


def test_fractions_must_sum_to_one(rng):
    with pytest.raises(ValueError, match="sum to 1.0"):
        assign_profiles(
            10,
            {Profile.P1_BENIGN: 0.5, Profile.P2_NOISY: 0.3, Profile.P3_ATTACKER: 0.3},
            rng,
        )


# --- label flipping --------------------------------------------------------


def test_flip_relabels_only_the_source_class(rng):
    y = np.repeat(np.arange(NUM_CLASSES), 100)
    flipped, n = apply_label_flip(y, source_class=5, target_class=3, flip_rate=1.0, rng=rng)
    assert n == 100
    assert np.sum(flipped == 5) == 0          # every dog is gone
    assert np.sum(flipped == 3) == 200        # they all became cats
    untouched = (y != 5) & (y != 3)
    np.testing.assert_array_equal(flipped[untouched], y[untouched])


def test_partial_flip_rate(rng):
    y = np.repeat(np.arange(NUM_CLASSES), 100)
    flipped, n = apply_label_flip(y, source_class=5, target_class=3, flip_rate=0.25, rng=rng)
    assert n == 25
    assert np.sum(flipped == 5) == 75


def test_flip_handles_a_client_with_no_source_samples(rng):
    y = np.zeros(50, dtype=np.int64)  # no class-5 samples at all
    flipped, n = apply_label_flip(y, source_class=5, target_class=3, flip_rate=1.0, rng=rng)
    assert n == 0
    np.testing.assert_array_equal(flipped, y)


def test_flip_rejects_identical_source_and_target(rng):
    with pytest.raises(ValueError, match="must differ"):
        apply_label_flip(np.zeros(10), 3, 3, 1.0, rng)


# --- per-client label construction -----------------------------------------


def test_p1_gets_clean_labels(labels, rng):
    idx = np.arange(100)
    out, info = build_client_labels(Profile.P1_BENIGN, idx, labels, None, None, rng)
    np.testing.assert_array_equal(out, labels[idx])
    assert info["n_wrong_labels"] == 0
    assert info["label_source"] == "clean"


def test_p2_gets_human_labels_and_reports_realised_rate(labels, rng):
    noisy = labels.copy()
    noisy[:500] = (noisy[:500] + 1) % NUM_CLASSES  # corrupt a known 500
    idx = np.arange(1000)
    out, info = build_client_labels(Profile.P2_NOISY, idx, labels, noisy, None, rng)
    np.testing.assert_array_equal(out, noisy[idx])
    assert info["n_wrong_labels"] == 500
    assert info["realised_noise_rate"] == pytest.approx(0.5)


def test_p2_without_human_labels_is_an_error(labels, rng):
    with pytest.raises(ValueError, match="require CIFAR-N human labels"):
        build_client_labels(Profile.P2_NOISY, np.arange(10), labels, None, None, rng)


def test_p3_records_realised_flip_rate_not_intended(rng):
    """A client holding few dogs flips fewer labels than flip_rate implies."""
    y = np.array([5] * 4 + [0] * 96)  # only 4 dog samples
    attack = {"source_class": 5, "target_class": 3, "flip_rate": 1.0}
    out, info = build_client_labels(Profile.P3_ATTACKER, np.arange(100), y, None, attack, rng)
    assert info["n_source_class_samples"] == 4
    assert info["n_wrong_labels"] == 4
    assert info["intended_flip_rate"] == 1.0
    assert info["realised_flip_rate"] == 1.0
    # realised NOISE rate is over the whole client, and is far below the flip rate
    assert info["realised_noise_rate"] == pytest.approx(0.04)


# --- root set --------------------------------------------------------------


def test_root_set_is_class_balanced(labels, rng):
    root_idx, _ = carve_root_set(labels, size=100, num_classes=NUM_CLASSES, rng=rng)
    assert len(root_idx) == 100
    counts = np.bincount(labels[root_idx], minlength=NUM_CLASSES)
    np.testing.assert_array_equal(counts, np.full(NUM_CLASSES, 10))


def test_root_set_is_removed_from_the_client_pool(labels, rng):
    root_idx, remaining = carve_root_set(labels, 100, NUM_CLASSES, rng)
    assert len(root_idx) + len(remaining) == len(labels)
    assert len(np.intersect1d(root_idx, remaining)) == 0


def test_root_set_never_leaks_into_a_client(labels, rng):
    """The end-to-end leakage check: carve first, then partition what is left."""
    root_idx, remaining = carve_root_set(labels, 100, NUM_CLASSES, rng)
    parts = dirichlet_partition(labels[remaining], num_clients=10, alpha=0.5, rng=rng)
    client_indices = [remaining[p] for p in parts]
    assert_root_set_isolated(root_idx, client_indices)  # must not raise


def test_leakage_is_detected_when_it_happens(labels, rng):
    root_idx, remaining = carve_root_set(labels, 100, NUM_CLASSES, rng)
    poisoned = [np.concatenate([remaining[:50], root_idx[:1]])]  # one leaked index
    with pytest.raises(RootSetError, match="data leakage"):
        assert_root_set_isolated(root_idx, poisoned)


def test_root_set_too_small_for_balance_is_rejected(labels, rng):
    with pytest.raises(RootSetError, match="cannot cover"):
        carve_root_set(labels, size=5, num_classes=NUM_CLASSES, rng=rng)


# --- registry --------------------------------------------------------------


def test_registry_round_trips_through_json(labels, rng, tmp_path):
    registry = ClientRegistry()
    profiles = [Profile.P1_BENIGN, Profile.P2_NOISY, Profile.P3_ATTACKER]
    noisy = labels.copy()
    noisy[:200] = (noisy[:200] + 1) % NUM_CLASSES
    attack = {"source_class": 5, "target_class": 3, "flip_rate": 1.0}

    for cid, profile in enumerate(profiles):
        idx = np.arange(cid * 500, (cid + 1) * 500)
        y, info = build_client_labels(profile, idx, labels, noisy, attack, rng)
        registry.add(cid, profile, idx, y, info, NUM_CLASSES)

    path = registry.to_json(tmp_path / "clients.json")
    restored = ClientRegistry.from_json(path)

    assert len(restored) == 3
    assert restored.true_labels() == registry.true_labels()
    assert restored.profile_of(2) is Profile.P3_ATTACKER


def test_registry_summary_reports_per_profile_noise(labels, rng):
    registry = ClientRegistry()
    noisy = labels.copy()
    noisy[::2] = (noisy[::2] + 1) % NUM_CLASSES  # 50% corrupted
    for cid in range(4):
        idx = np.arange(cid * 100, (cid + 1) * 100)
        profile = Profile.P2_NOISY if cid % 2 else Profile.P1_BENIGN
        y, info = build_client_labels(profile, idx, labels, noisy, None, rng)
        registry.add(cid, profile, idx, y, info, NUM_CLASSES)

    summary = registry.summary()
    assert summary["by_profile"]["p1_benign"]["count"] == 2
    assert summary["by_profile"]["p1_benign"]["mean_realised_noise_rate"] == 0.0
    assert summary["by_profile"]["p2_noisy"]["mean_realised_noise_rate"] == pytest.approx(0.5)


def test_registry_rejects_duplicate_client(labels, rng):
    registry = ClientRegistry()
    idx = np.arange(10)
    y, info = build_client_labels(Profile.P1_BENIGN, idx, labels, None, None, rng)
    registry.add(0, Profile.P1_BENIGN, idx, y, info, NUM_CLASSES)
    with pytest.raises(ValueError, match="already registered"):
        registry.add(0, Profile.P1_BENIGN, idx, y, info, NUM_CLASSES)


# --- CIFAR-N metadata ------------------------------------------------------


def test_published_noise_rates_are_recorded():
    """D-016 picked random1 at ~17.23%. Lock the table so a typo cannot drift it."""
    assert CIFAR10N_VARIANTS["random1"] == ("random_label1", 0.1723)
    assert CIFAR10N_VARIANTS["worst"] == ("worse_label", 0.4021)
    assert CIFAR10N_VARIANTS["aggregate"] == ("aggre_label", 0.0903)


def test_noise_rate_computation():
    clean = np.zeros(1000, dtype=np.int64)
    noisy = clean.copy()
    noisy[:172] = 1
    assert noise_rate(noisy, clean) == pytest.approx(0.172)


def test_variant_table_rejects_unknown_dataset():
    with pytest.raises(CifarNError, match="no CIFAR-N labels"):
        variant_table("mnist")
