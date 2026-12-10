"""Ternary client profiling — Formulation 4.

Three-way verdicts (clean / noisy / adversarial, plus ambiguous) from the shape signals,
so "retain this client, carefully" becomes expressible. The profiler never sees ground
truth; `score_against_truth` is a post-hoc diagnostic only.
"""

from feddiff.profiler.ternary import (
    ClientVerdict,
    TernaryProfiler,
    Thresholds,
    Verdict,
    score_against_truth,
    gap_band,
    suspect_classes,
    suspect_classes_population,
    verdict_counts,
)

__all__ = [
    "ClientVerdict",
    "TernaryProfiler",
    "Thresholds",
    "Verdict",
    "score_against_truth",
    "gap_band",
    "suspect_classes",
    "suspect_classes_population",
    "verdict_counts",
]
