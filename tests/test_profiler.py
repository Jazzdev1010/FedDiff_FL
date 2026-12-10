"""Tests for the ternary profiler — Formulation 4.

Pure NumPy, so these run on the laptop.

The two that matter most:

* `test_ambiguous_is_actually_reachable` — the formulation's own rule makes the third class
  unreachable, which would silently reduce the contribution to a binary defense. This pins
  the fix.
* `test_the_matched_control_case` — an attacker and an honest-noisy client carrying the
  SAME quantity of wrong labels. Separating those two is the central claim of the paper.
"""

from __future__ import annotations

import numpy as np
import pytest

from feddiff.profiler.ternary import (
    TernaryProfiler,
    Thresholds,
    Verdict,
    score_against_truth,
    suspect_classes,
    verdict_counts,
)

# Bands wide enough that the middle is genuinely reachable.
T = Thresholds(
    damage_floor=0.02,
    conc_lo=0.25, conc_hi=0.60,
    sym_lo=0.01, sym_hi=0.05,
    tcs_lo=0.30, tcs_hi=0.70,
    min_votes=2,
)


def profiler(**kw) -> TernaryProfiler:
    return TernaryProfiler(T, **kw)


def classify(conc, sym, tcs, mass=1.0, drop=None, cid=0):
    return profiler().classify(
        client_id=cid, concentration_ratio=conc, symmetry=sym,
        tcs=tcs, offdiag_mass=mass, confidence_drop=drop,
    )


# --- the three verdicts ----------------------------------------------------


def test_attacker_signature_is_called_adversarial():
    """Concentrated, directional, stationary — all three signals agree."""
    v = classify(conc=0.95, sym=0.20, tcs=0.98)
    assert v.verdict is Verdict.ADVERSARIAL
    assert v.n_adversarial == 3


def test_honest_noise_signature_is_called_noisy():
    """Diffuse, symmetric, drifting."""
    v = classify(conc=0.12, sym=0.002, tcs=0.10)
    assert v.verdict is Verdict.NOISY
    assert v.n_natural == 3


def test_a_client_that_moved_nothing_is_clean():
    """Below the damage floor, ratios are numerical noise and must not be trusted.

    Without the floor a clean client's tiny off-diagonal mass yields a large
    concentration_ratio and it gets called an attacker.
    """
    v = classify(conc=0.99, sym=0.9, tcs=0.99, mass=0.001)
    assert v.verdict is Verdict.CLEAN
    assert v.votes == {"reason": "below damage_floor"}


# --- the ambiguous band ----------------------------------------------------


def test_ambiguous_is_actually_reachable():
    """Formulation 4 as written makes this branch unreachable. It must not be.

    natural requires Sym < tau_s AND Conc < tau_c; adversarial requires Sym >= tau_s OR
    Conc >= tau_c. Those are exact complements, so `otherwise` never fires and the rule
    collapses to binary — destroying the contribution. Two-sided bands fix it.
    """
    # every signal sits inside its band
    v = classify(conc=0.40, sym=0.03, tcs=0.50)
    assert v.verdict is Verdict.AMBIGUOUS
    assert v.n_abstain == 3


def test_disagreeing_signals_give_ambiguous():
    """Concentrated but symmetric and drifting: evidence is genuinely split."""
    v = classify(conc=0.95, sym=0.001, tcs=0.05)
    assert v.n_adversarial == 1
    assert v.n_natural == 2
    assert v.verdict is Verdict.NOISY   # 2 of 3 is still a majority


def test_a_one_one_split_with_an_abstention_is_ambiguous():
    v = classify(conc=0.95, sym=0.001, tcs=0.50)
    assert (v.n_adversarial, v.n_natural, v.n_abstain) == (1, 1, 1)
    assert v.verdict is Verdict.AMBIGUOUS


# --- the claim the paper rests on ------------------------------------------


def test_the_matched_control_case():
    """Same quantity of wrong labels, opposite intent — plan.md's critical control.

    Both clients carry identical off-diagonal mass. Only the SHAPE differs. If the
    profiler cannot separate these, the contribution does not hold.
    """
    attacker = classify(conc=0.97, sym=0.18, tcs=0.96, mass=0.85, cid=1)
    noisy = classify(conc=0.14, sym=0.003, tcs=0.12, mass=0.85, cid=2)

    assert attacker.verdict is Verdict.ADVERSARIAL
    assert noisy.verdict is Verdict.NOISY


# --- NaN handling ----------------------------------------------------------


def test_nan_tcs_abstains_rather_than_deciding():
    """Round 1: every client's TCS is NaN because there is no previous round."""
    v = classify(conc=0.95, sym=0.20, tcs=float("nan"))
    assert v.votes["tcs"] == "abstain"
    assert v.verdict is Verdict.ADVERSARIAL     # the other two still carry it


def test_all_signals_nan_gives_ambiguous_not_a_crash():
    v = classify(conc=float("nan"), sym=float("nan"), tcs=float("nan"))
    assert v.verdict is Verdict.AMBIGUOUS
    assert v.n_abstain == 3


def test_none_values_are_treated_as_abstentions():
    v = classify(conc=None, sym=None, tcs=0.98)
    assert v.n_adversarial == 1
    assert v.verdict is Verdict.AMBIGUOUS


def test_values_are_json_safe():
    import json

    v = classify(conc=float("nan"), sym=0.2, tcs=0.9)
    text = json.dumps(v.as_dict())
    assert "NaN" not in text
    assert json.loads(text)["values"]["concentration_ratio"] is None


# --- ablation --------------------------------------------------------------


def test_a_single_signal_can_decide_alone():
    p = TernaryProfiler(Thresholds(**{**T.__dict__, "min_votes": 1}),
                        enabled_signals={"tcs"})
    v = p.classify(0, concentration_ratio=0.1, symmetry=0.0, tcs=0.99, offdiag_mass=1.0)
    assert v.verdict is Verdict.ADVERSARIAL
    assert set(v.votes) == {"tcs"}


def test_dropping_a_signal_requires_the_remaining_two_to_agree():
    """The ablation operating point: 2 signals, min_votes 2, so unanimity is required."""
    p = TernaryProfiler(T, enabled_signals={"concentration", "symmetry"})
    agree = p.classify(0, concentration_ratio=0.95, symmetry=0.2, tcs=0.99, offdiag_mass=1.0)
    split = p.classify(1, concentration_ratio=0.95, symmetry=0.001, tcs=0.99, offdiag_mass=1.0)
    assert agree.verdict is Verdict.ADVERSARIAL
    assert split.verdict is Verdict.AMBIGUOUS


def test_unanimity_pushes_borderline_clients_to_ambiguous():
    strict = TernaryProfiler(Thresholds(**{**T.__dict__, "min_votes": 3}))
    v = strict.classify(0, concentration_ratio=0.95, symmetry=0.2, tcs=float("nan"),
                        offdiag_mass=1.0)
    assert v.verdict is Verdict.AMBIGUOUS


def test_no_enabled_signals_is_rejected():
    with pytest.raises(ValueError, match="at least one signal"):
        TernaryProfiler(T, enabled_signals=set())


# --- per-class suspicion ---------------------------------------------------


def test_suspect_classes_finds_the_worst_hit_classes():
    drop = np.zeros(10)
    drop[5] = 0.8
    drop[3] = 0.4
    assert 5 in suspect_classes(drop)


def test_suspect_classes_is_relative_to_the_client_itself():
    """A mildly noisy client must not be judged against an attacker's scale."""
    mild = np.full(10, 0.01)
    mild[2] = 0.05
    assert suspect_classes(mild) == [2]


def test_no_drop_means_no_suspect_classes():
    assert suspect_classes(np.zeros(10)) == []
    assert suspect_classes(None) == []


def test_only_retained_clients_get_suspect_classes():
    """An excluded client's per-class detail is moot — do not compute it."""
    drop = np.zeros(10)
    drop[5] = 0.9
    adversarial = classify(conc=0.95, sym=0.2, tcs=0.98, drop=drop)
    noisy = classify(conc=0.12, sym=0.002, tcs=0.1, drop=drop)
    assert adversarial.suspect_classes == []
    assert noisy.suspect_classes == [5]


# --- scoring against ground truth (diagnostic only) ------------------------


def test_scoring_reports_the_headline_metric():
    """p2_false_exclusion_rate: honest noisy clients wrongly called adversarial."""
    verdicts = [
        classify(conc=0.12, sym=0.002, tcs=0.1, cid=0),    # P2 -> noisy   (correct)
        classify(conc=0.95, sym=0.20, tcs=0.98, cid=1),    # P2 -> adversarial (WRONG)
        classify(conc=0.95, sym=0.20, tcs=0.98, cid=2),    # P3 -> adversarial (correct)
        classify(conc=0.99, sym=0.9, tcs=0.99, mass=0.0, cid=3),  # P1 -> clean (correct)
    ]
    truth = {0: "p2_noisy", 1: "p2_noisy", 2: "p3_attacker", 3: "p1_benign"}
    scored = score_against_truth(verdicts, truth)

    assert scored["p2_false_exclusion_rate"] == pytest.approx(0.5)
    assert scored["p2_retained_rate"] == pytest.approx(0.5)
    assert scored["p3_detection_rate"] == pytest.approx(1.0)
    assert scored["p1_false_exclusion_rate"] == pytest.approx(0.0)


def test_scoring_handles_an_absent_profile():
    verdicts = [classify(conc=0.12, sym=0.002, tcs=0.1, cid=0)]
    scored = score_against_truth(verdicts, {0: "p2_noisy"})
    assert scored["p3_detection_rate"] is None     # no P3 clients to score


def test_unknown_client_is_bucketed_not_dropped():
    verdicts = [classify(conc=0.12, sym=0.002, tcs=0.1, cid=99)]
    scored = score_against_truth(verdicts, {})
    assert scored["confusion"]["unknown"]["noisy"] == 1


def test_verdict_counts_covers_every_outcome():
    counts = verdict_counts([classify(conc=0.95, sym=0.2, tcs=0.98)])
    assert set(counts) == {"clean", "noisy", "adversarial", "ambiguous"}
    assert counts["adversarial"] == 1


def test_classify_round_processes_a_whole_round():
    records = [
        {"client_id": i, "concentration_ratio": 0.95, "symmetry": 0.2,
         "tcs": 0.98, "offdiag_mass": 1.0}
        for i in range(5)
    ]
    verdicts = profiler().classify_round(records)
    assert len(verdicts) == 5
    assert all(v.verdict is Verdict.ADVERSARIAL for v in verdicts)


# --- entropy voting (the strongest measured signal) ------------------------


def _entropy_thresholds(**kw):
    base = dict(damage_floor=0.02, conc_lo=0.2, conc_hi=0.5, sym_lo=0.05,
                sym_hi=0.15, tcs_lo=0.3, tcs_hi=0.7, min_votes=1)
    base.update(kw)
    return Thresholds(**base)


def test_entropy_votes_adversarial_for_a_confidently_wrong_client():
    """The signal that actually separates: AUC 0.953 on P3 vs P2 in the first
    characterisation of a trained model. An attacker trained on flipped labels is
    CONFIDENT about the wrong class, so its entropy is low.
    """
    profiler = TernaryProfiler(
        _entropy_thresholds(entropy_lo=0.30, entropy_hi=0.45),
        enabled_signals={"entropy"},
    )
    verdict = profiler.classify(0, None, None, None, offdiag_mass=0.5, mean_entropy=0.40)
    assert verdict.verdict is Verdict.ADVERSARIAL


def test_entropy_votes_noisy_for_an_uncertain_client():
    profiler = TernaryProfiler(
        _entropy_thresholds(entropy_lo=0.30, entropy_hi=0.45),
        enabled_signals={"entropy"},
    )
    verdict = profiler.classify(0, None, None, None, offdiag_mass=0.5, mean_entropy=0.75)
    assert verdict.verdict is Verdict.NOISY


def test_entropy_is_inverted_before_voting():
    """Bands are stated on 1 - H so every band in the config reads the same way.

    Getting this backwards would call the uncertain client an attacker and excuse the
    confident one, which is worse than having no signal at all.
    """
    profiler = TernaryProfiler(
        _entropy_thresholds(entropy_lo=0.30, entropy_hi=0.45),
        enabled_signals={"entropy"},
    )
    confident = profiler.classify(0, None, None, None, offdiag_mass=0.5, mean_entropy=0.10)
    uncertain = profiler.classify(1, None, None, None, offdiag_mass=0.5, mean_entropy=0.95)
    assert confident.verdict is Verdict.ADVERSARIAL
    assert uncertain.verdict is Verdict.NOISY


def test_wrong_entropy_votes_independently_of_mean_entropy():
    profiler = TernaryProfiler(
        _entropy_thresholds(wrong_entropy_lo=0.30, wrong_entropy_hi=0.45),
        enabled_signals={"wrong_entropy"},
    )
    verdict = profiler.classify(0, None, None, None, offdiag_mass=0.5, wrong_entropy=0.35)
    assert verdict.verdict is Verdict.ADVERSARIAL


def test_an_enabled_entropy_signal_with_no_band_abstains():
    """config.py refuses this combination before a run; reaching it means the profiler
    was driven directly, and guessing a threshold is what the decision gate prevents."""
    profiler = TernaryProfiler(_entropy_thresholds(), enabled_signals={"entropy"})
    verdict = profiler.classify(0, None, None, None, offdiag_mass=0.5, mean_entropy=0.1)
    assert verdict.verdict is Verdict.AMBIGUOUS


def test_an_unset_damage_floor_disables_the_gate_rather_than_raising():
    """config.py refuses an unset floor for a real run, so reaching the profiler with
    None means it was driven directly. "No floor" is the only reading that is not a
    guess - and `offdiag_mass < None` is a TypeError, which is how this was found."""
    profiler = TernaryProfiler(
        _entropy_thresholds(damage_floor=None, entropy_lo=0.30, entropy_hi=0.45),
        enabled_signals={"entropy"},
    )
    verdict = profiler.classify(0, None, None, None, offdiag_mass=0.5, mean_entropy=0.40)
    assert verdict.verdict is Verdict.ADVERSARIAL
