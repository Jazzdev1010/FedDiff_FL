"""Tests for the shared separation statistics.

These back the live wandb curves as well as the offline characterisation table, so an
error here would mis-draw a chart the researcher uses to decide whether to keep a run
going.
"""

from __future__ import annotations

import numpy as np
import pytest

from feddiff.signals.separation import auc, round_separation


def test_auc_is_one_for_perfectly_separated_groups():
    assert auc(np.array([5.0, 6.0, 7.0]), np.array([1.0, 2.0])) == 1.0


def test_auc_is_zero_when_the_order_is_reversed():
    """Not 'no signal' - a strong signal pointing the wrong way. The distinction
    matters, because a band applied with the wrong sign would excuse attackers."""
    assert auc(np.array([1.0, 2.0]), np.array([5.0, 6.0])) == 0.0


def test_auc_is_half_for_identical_distributions():
    rng = np.random.default_rng(0)
    value = auc(rng.normal(size=400), rng.normal(size=400))
    assert 0.44 < value < 0.56


def test_ties_count_as_half():
    """Quantisation makes ties common at a 10-sample-per-class root set, so ignoring
    them would bias every statistic computed on That."""
    assert auc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == pytest.approx(0.5)


def test_auc_ignores_nan():
    assert auc(np.array([5.0, np.nan, 6.0]), np.array([1.0, np.nan])) == 1.0


def test_auc_is_nan_when_a_group_is_empty():
    """The no-attack control has no P3 clients at all - legitimate, not an error."""
    assert np.isnan(auc(np.array([]), np.array([1.0, 2.0])))


# --- round_separation ------------------------------------------------------


def rows_for(p1, p2, p3, name="concentration_ratio"):
    rows, profiles = [], {}
    cid = 0
    for profile, values in (("p1_benign", p1), ("p2_noisy", p2), ("p3_attacker", p3)):
        for v in values:
            rows.append({"client_id": cid, name: v})
            profiles[cid] = profile
            cid += 1
    return rows, profiles


def test_reports_per_profile_means_and_pairwise_aucs():
    rows, profiles = rows_for([0.1] * 5, [0.2] * 5, [0.9] * 5)
    out = round_separation(rows, profiles, {"concentration_ratio": True})

    assert out["signal/concentration_ratio/p1"] == pytest.approx(0.1)
    assert out["signal/concentration_ratio/p3"] == pytest.approx(0.9)
    assert out["auc/concentration_ratio/p3_vs_p2"] == 1.0
    assert out["auc/BEST_p3_vs_p2"] == 1.0


def test_an_inverted_signal_is_negated_so_every_auc_reads_the_same_way():
    """instability and knn_agreement are LOW for an attacker. Without the negation the
    chart would show 0.0 and look like total failure when it is total success."""
    rows, profiles = rows_for([0.5] * 5, [0.9] * 5, [0.05] * 5, name="instability")
    out = round_separation(rows, profiles, {"instability": False})
    assert out["auc/instability/p3_vs_p2"] == 1.0


def test_best_tracks_the_strongest_signal_not_the_first():
    rows, profiles = [], {}
    for cid, profile in enumerate(["p2_noisy"] * 5 + ["p3_attacker"] * 5):
        attacker = profile == "p3_attacker"
        rows.append({
            "client_id": cid,
            "useless": 0.5,                          # identical everywhere
            "good": 0.9 if attacker else 0.1,
        })
        profiles[cid] = profile
    out = round_separation(rows, profiles, {"useless": True, "good": True})

    assert out["auc/good/p3_vs_p2"] == 1.0
    assert out["auc/useless/p3_vs_p2"] == pytest.approx(0.5)
    assert out["auc/BEST_p3_vs_p2"] == 1.0
    assert out["auc/BEST_p3_vs_p2_signal_count"] == 2


def test_a_control_run_with_no_attackers_yields_no_p3_comparisons():
    rows, profiles = rows_for([0.1] * 5, [0.2] * 5, [])
    out = round_separation(rows, profiles, {"concentration_ratio": True})
    assert "auc/concentration_ratio/p2_vs_p1" in out
    assert "auc/concentration_ratio/p3_vs_p2" not in out
    assert "auc/BEST_p3_vs_p2" not in out


def test_unknown_clients_are_ignored_rather_than_miscounted():
    rows, profiles = rows_for([0.1] * 3, [0.2] * 3, [0.9] * 3)
    rows.append({"client_id": 999, "concentration_ratio": 42.0})
    out = round_separation(rows, profiles, {"concentration_ratio": True})
    assert out["signal/concentration_ratio/p3"] == pytest.approx(0.9)


def test_missing_and_none_values_do_not_crash_the_round():
    rows = [
        {"client_id": 0, "tcs": 0.2},
        {"client_id": 1, "tcs": None},
        {"client_id": 2},
        {"client_id": 3, "tcs": 0.9},
    ]
    profiles = {0: "p2_noisy", 1: "p2_noisy", 2: "p3_attacker", 3: "p3_attacker"}
    out = round_separation(rows, profiles, {"tcs": True})
    assert np.isfinite(out["signal/tcs/p3"])


def test_the_live_logger_and_the_offline_study_share_one_implementation():
    """Two copies of an AUC drift, and then a chart and a table disagree silently."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "characterise", Path(__file__).resolve().parents[1] / "scripts" / "characterise.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.auc is auc
