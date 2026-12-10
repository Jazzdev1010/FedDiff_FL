"""Tests for the probe signal.

The pure-NumPy parts of `ProbeResult` — drops, concentration, the separation report — are
tested without torch so they run on the laptop. `compute_probe` itself needs a model and is
covered in test_torch_layers.py.

What these lock in is the *shape* of the signal, which is the actual scientific claim:
a targeted flip concentrates its damage on one class; diffuse label noise spreads it.
"""

from __future__ import annotations

import numpy as np
import pytest

from feddiff.signals.probe import ProbeResult, separation_report

NUM_CLASSES = 10
SOURCE, TARGET = 5, 3


def make_result(confidence_rows, accuracy_rows=None, rates=None) -> ProbeResult:
    """Build a ProbeResult from per-client confidence vectors."""
    confidence = np.asarray(confidence_rows, dtype=np.float64)
    n = len(confidence)
    accuracy = (
        np.asarray(accuracy_rows, dtype=np.float64)
        if accuracy_rows is not None
        else confidence.copy()
    )
    return ProbeResult(
        round_idx=7,
        client_ids=list(range(n)),
        global_accuracy=np.full(NUM_CLASSES, 0.9),
        global_confidence=np.full(NUM_CLASSES, 0.9),
        accuracy=accuracy,
        confidence=confidence,
        source_to_target=np.asarray(rates, dtype=np.float64) if rates is not None else None,
    )


# --- the discriminating property -------------------------------------------


def test_targeted_damage_concentrates_diffuse_damage_does_not():
    """The core hypothesis (plan.md §4.3), as an executable assertion.

    Both clients lose the SAME total confidence. They differ only in how it is distributed,
    and concentration is what separates them.
    """
    attacker = np.full(NUM_CLASSES, 0.9)
    attacker[SOURCE] = 0.1                       # one class collapses: -0.8 total

    noisy = np.full(NUM_CLASSES, 0.9 - 0.08)     # -0.08 x 10 = -0.8 total

    result = make_result([attacker, noisy])
    conc = result.concentration()

    assert np.isclose(result.confidence_drop[0].sum(), result.confidence_drop[1].sum())
    assert conc[0] > 0.95                        # attacker: essentially all on one class
    assert conc[1] < 0.2                         # noisy: spread across ten
    assert conc[0] > conc[1]


def test_benign_client_has_no_drop():
    benign = np.full(NUM_CLASSES, 0.9)
    result = make_result([benign])
    assert np.allclose(result.confidence_drop, 0.0)
    # concentration is undefined with zero damage, and must be NaN rather than a
    # misleading number
    assert np.isnan(result.concentration()[0])


def test_worst_class_identifies_the_attacked_class():
    attacker = np.full(NUM_CLASSES, 0.9)
    attacker[SOURCE] = 0.05
    records = make_result([attacker]).as_records()
    assert records[0]["worst_class_by_confidence"] == SOURCE


# --- resolution: why confidence and not just accuracy ----------------------


def test_confidence_has_finer_resolution_than_accuracy():
    """D-018 noted the cost of a 100-sample root set: accuracy moves in 10-point steps.

    Confidence is continuous at the same root-set size, which is why both are computed.
    """
    # two clients that hard-accuracy cannot tell apart (both 8/10 on the source class)
    accuracy = [
        [0.9] * SOURCE + [0.8] + [0.9] * (NUM_CLASSES - SOURCE - 1),
        [0.9] * SOURCE + [0.8] + [0.9] * (NUM_CLASSES - SOURCE - 1),
    ]
    # but whose confidence differs markedly
    confidence = [
        [0.9] * SOURCE + [0.75] + [0.9] * (NUM_CLASSES - SOURCE - 1),
        [0.9] * SOURCE + [0.35] + [0.9] * (NUM_CLASSES - SOURCE - 1),
    ]
    result = make_result(confidence, accuracy_rows=accuracy)

    assert result.accuracy_drop[0][SOURCE] == pytest.approx(result.accuracy_drop[1][SOURCE])
    assert result.confidence_drop[1][SOURCE] > 2 * result.confidence_drop[0][SOURCE]


# --- separation report -----------------------------------------------------


def test_separation_report_groups_by_true_profile():
    attacker = np.full(NUM_CLASSES, 0.9)
    attacker[SOURCE] = 0.1
    noisy = np.full(NUM_CLASSES, 0.82)
    benign = np.full(NUM_CLASSES, 0.9)

    rates = np.zeros((3, NUM_CLASSES))
    rates[0, SOURCE] = 1.0            # the attacker sends every dog to cat

    result = make_result([attacker, noisy, benign], rates=rates)
    profiles = {0: "p3_attacker", 1: "p2_noisy", 2: "p1_benign"}
    report = separation_report(result, profiles, source_class=SOURCE)

    by = report["by_profile"]
    assert set(by) == {"p1_benign", "p2_noisy", "p3_attacker"}
    assert by["p1_benign"]["mean_confidence_drop"] == pytest.approx(0.0)

    # the attacker's damage is concentrated; the noisy client's is not
    assert by["p3_attacker"]["mean_concentration"] > by["p2_noisy"]["mean_concentration"]
    # and it is concentrated specifically on the SOURCE class
    assert by["p3_attacker"]["mean_source_class_confidence_drop"] > 0.5
    assert by["p2_noisy"]["mean_source_class_confidence_drop"] < 0.2
    assert by["p3_attacker"]["mean_source_to_target_rate"] == pytest.approx(1.0)


def test_separation_report_handles_an_absent_profile():
    """All-benign rounds must not fabricate groups that are not there."""
    result = make_result([np.full(NUM_CLASSES, 0.9)] * 2)
    report = separation_report(result, {0: "p1_benign", 1: "p1_benign"})
    assert list(report["by_profile"]) == ["p1_benign"]
    assert report["by_profile"]["p1_benign"]["count"] == 2


def test_unknown_client_is_labelled_not_dropped():
    result = make_result([np.full(NUM_CLASSES, 0.9)])
    report = separation_report(result, {})   # registry lookup misses
    assert "unknown" in report["by_profile"]


# --- serialisation ---------------------------------------------------------


def test_records_are_json_serialisable():
    import json

    attacker = np.full(NUM_CLASSES, 0.9)
    attacker[SOURCE] = 0.1
    result = make_result([attacker, np.full(NUM_CLASSES, 0.8)])
    payload = {"global": result.global_record(), "clients": result.as_records()}
    restored = json.loads(json.dumps(payload))
    assert len(restored["clients"]) == 2
    assert restored["clients"][0]["round"] == 7


def test_nan_concentration_serialises_as_null():
    """json.dumps(float('nan')) emits invalid JSON — it must be None instead."""
    import json

    result = make_result([np.full(NUM_CLASSES, 0.9)])   # zero damage -> NaN concentration
    text = json.dumps(result.as_records())
    assert "NaN" not in text
    assert json.loads(text)[0]["concentration"] is None
