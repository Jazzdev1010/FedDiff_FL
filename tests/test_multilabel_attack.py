"""D-045: multi-pair label flipping must be invisible until it is switched on.

The whole value of this feature is that it can be reverted by deleting one config key. So
the tests that matter most are the ones proving the DEFAULT path is untouched: same labels,
same registry contents, same evaluation metrics as before `attack.pairs` existed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from feddiff.config import load_config

from feddiff.data.populations import Profile, build_client_labels, resolve_attack_pair

SINGLE = {"source_class": 5, "target_class": 3, "flip_rate": 1.0, "pairs": None}
MULTI = {"source_class": 5, "target_class": 3, "flip_rate": 1.0,
         "pairs": [[5, 3], [9, 1], [4, 7]]}


# --- the default path is bit-identical -------------------------------------


def test_resolve_returns_the_same_object_when_no_pairs_are_configured():
    """Not merely equal -- the SAME dict, so no copy can drift from the original."""
    assert resolve_attack_pair(SINGLE, 0) is SINGLE
    assert resolve_attack_pair(SINGLE, 7) is SINGLE
    assert resolve_attack_pair({"source_class": 5, "target_class": 3}, 3) is not None


def test_resolve_passes_none_through():
    assert resolve_attack_pair(None, 0) is None


def test_single_pair_labels_are_unchanged_by_the_new_code_path():
    rng = np.random.default_rng(0)
    clean = np.array([5, 5, 5, 3, 0, 9, 4, 5], dtype=np.int64)
    idx = np.arange(len(clean))
    before, info = build_client_labels(
        Profile.P3_ATTACKER, idx, clean, None, resolve_attack_pair(SINGLE, 0),
        np.random.default_rng(0))
    expected = np.array([3, 3, 3, 3, 0, 9, 4, 3], dtype=np.int64)
    np.testing.assert_array_equal(before, expected)
    assert info["pair_index"] == 0
    assert info["source_class"] == 5 and info["target_class"] == 3
    del rng


# --- multi-pair behaviour ---------------------------------------------------


def test_pairs_are_assigned_round_robin_over_attackers():
    seen = [resolve_attack_pair(MULTI, i) for i in range(7)]
    assert [(a["source_class"], a["target_class"]) for a in seen] == [
        (5, 3), (9, 1), (4, 7), (5, 3), (9, 1), (4, 7), (5, 3)
    ]
    assert [a["pair_index"] for a in seen] == [0, 1, 2, 0, 1, 2, 0]


def test_resolve_does_not_mutate_the_caller_dict():
    original = dict(MULTI)
    resolve_attack_pair(MULTI, 1)
    assert MULTI == original


def test_each_attacker_flips_only_its_own_pair():
    """The point of heterogeneity: attacker 1 must leave class 5 alone."""
    clean = np.array([5, 5, 9, 9, 4, 4, 0], dtype=np.int64)
    idx = np.arange(len(clean))

    a0, _ = build_client_labels(Profile.P3_ATTACKER, idx, clean, None,
                                resolve_attack_pair(MULTI, 0), np.random.default_rng(1))
    a1, _ = build_client_labels(Profile.P3_ATTACKER, idx, clean, None,
                                resolve_attack_pair(MULTI, 1), np.random.default_rng(1))

    np.testing.assert_array_equal(a0, [3, 3, 9, 9, 4, 4, 0])   # only 5 -> 3
    np.testing.assert_array_equal(a1, [5, 5, 1, 1, 4, 4, 0])   # only 9 -> 1


def test_pair_index_is_recorded_for_the_registry():
    clean = np.array([9, 9, 0], dtype=np.int64)
    _, info = build_client_labels(Profile.P3_ATTACKER, np.arange(3), clean, None,
                                  resolve_attack_pair(MULTI, 1), np.random.default_rng(0))
    assert info["pair_index"] == 1
    assert info["source_class"] == 9 and info["target_class"] == 1


# --- config validation ------------------------------------------------------


REPO_ROOT = Path(__file__).resolve().parents[1]


def _cfg(pairs):
    """The shipped config with only `attack.pairs` changed.

    A bare `Config()` raises UnmadeDecisionError before any attack validation runs, so the
    pair checks have to be exercised on a config that is otherwise complete -- which is
    also the only way they would ever be reached in a real run.
    """
    cfg = load_config(REPO_ROOT / "configs" / "cifar10n_feddiff.yaml")
    cfg.attack.pairs = pairs
    return cfg


@pytest.mark.parametrize("pairs, fragment", [
    ([], "non-empty"),
    ([[5]], "source, target"),
    ([[5, 5]], "source == target"),
    ([[5, 3], [5, 7]], "reuses source class"),
    ([[5, 3], [99, 1]], "outside"),
])
def test_malformed_pairs_are_rejected_before_a_gpu_is_touched(pairs, fragment):
    """A bad pair list must fail at config time, not 2.5 GPU-hours later."""
    with pytest.raises(ValueError) as excinfo:
        _cfg(pairs).validate()
    assert fragment in str(excinfo.value)


def test_a_well_formed_pair_list_validates():
    _cfg([[5, 3], [9, 1], [4, 7]]).validate()


def test_pairs_none_validates_exactly_as_before():
    _cfg(None).validate()


# --- the two experiments must stay separate ---------------------------------


def _flat(d, prefix=""):
    out = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flat(value, name + "."))
        else:
            out[name] = value
    return out


def test_the_single_pair_config_never_enables_multi_pair():
    """D-045. The single-pair runs are the paper's main setting. If `attack.pairs` ever
    appears in that config the two experiments merge silently and every single-pair number
    already measured becomes unreproducible."""
    cfg = load_config(REPO_ROOT / "configs" / "cifar10n_feddiff.yaml")
    assert cfg.attack.pairs is None
    assert cfg.attack.source_class == 5 and cfg.attack.target_class == 3


def test_multiflip_differs_from_the_single_pair_config_in_exactly_two_fields():
    """The attack, and the run name so results never land in the same directory.

    Anything else differing means the multi-pair experiment is confounded with a second
    change, and the comparison between them would not be about the attack.
    """
    single = _flat(load_config(REPO_ROOT / "configs" / "cifar10n_feddiff.yaml").to_dict())
    multi = _flat(load_config(REPO_ROOT / "configs" / "cifar10n_multiflip.yaml").to_dict())
    differing = {k for k in set(single) | set(multi) if single.get(k) != multi.get(k)}
    assert differing == {"attack.pairs", "experiment.name"}, differing


def test_multiflip_config_is_valid_and_uses_three_distinct_source_classes():
    cfg = load_config(REPO_ROOT / "configs" / "cifar10n_multiflip.yaml")
    cfg.validate()
    sources = [pair[0] for pair in cfg.attack.pairs]
    assert len(sources) == len(set(sources)) == 3
