#!/usr/bin/env python
"""Threshold at the gap in each round's own margins, instead of at a fixed number.

    python scripts/gap_rule.py \
        --attacked results/*a10_feddiff_s0 results/*a10_feddiff_s1 results/*a10_feddiff_s2 \
                   results/*a10_feddiff_s3 results/*a10_feddiff_s4 \
        --control  results/*a10_control*

    python scripts/gap_rule.py --attacked ... --control ... --min-gap 0.05 0.10 0.15

WHY
---
`cluster_margin` reaches **AUC 0.9999** against P2 under a full-strength attack -- the
ranking is all but perfect. Yet measured detection runs 82.74 % to 99.68 % across five
seeds. With a ranking that good, every point of that spread is THRESHOLD PLACEMENT: one
band, fitted on a worst-case criterion, applied to five Dirichlet partitions whose margin
scales differ. The signal is not the weak part. The number is.

LFighter never has this problem because it never uses a number: it clusters into two
groups and rejects one, which is a RELATIVE decision that rescales itself per round. That
is also precisely why it rejects 39 % of an attack-free federation -- a rule that always
fires has no way to say "nobody here".

Copying the relative part naively fails, and we measured that: `robust_band --normalise
mad` takes worst-case detection from 85.65 % to 43.55 %, because the population it
normalises against CONTAINS 20 % attackers, who move the median and the MAD they are
supposed to be measured against.

THE RULE TESTED HERE
--------------------
Per round, over the trailing-mean margins the live aggregator would have:

    1. sort the clients' scores
    2. find the largest gap between consecutive scores, searching only ABOVE the median --
       the adversarial group is the minority by assumption, and a gap in the lower half
       would split benign clients from each other
    3. if that gap is smaller than `--min-gap`, ABSTAIN: exclude nobody this round
    4. if the implied upper group exceeds `--max-frac` of the federation, ABSTAIN as well:
       a defense that would discard a third of the clients has not found an attack, it has
       found structure in the partition
    5. otherwise exclude the upper group

Step 3 is the whole point, and it is what LFighter cannot express. The threshold is on a
GAP -- a distance between two scores in the same round, on the same scale -- rather than
on an absolute score, so a partition that shifts every margin up or down moves the gap
with it and the rule does not need recalibrating.

WHAT WOULD MAKE IT WORTH SHIPPING
---------------------------------
All of these, on runs the rule was not tuned on:

    * worst-case P3 detection ABOVE the fixed band's 85.65 %
    * P2 at or near 0 %, as the fixed band already achieves
    * P1 no worse than the fixed band at the operating point we would compare against
    * clean-control false alarms near 0 % -- this is the contribution LFighter fails, and
      a relative rule is exactly where it would be lost

If worst-case detection does not improve, the fixed band stays and this file is a recorded
negative result. Replays logged signals only; runs nothing, changes nothing.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.trailing_sweep import read_profiles, read_rounds  # noqa: E402

PROFILES = ("p1_benign", "p2_noisy", "p3_attacker")


def trailing_by_round(
    rounds: dict[int, dict[int, float]],
    window: int,
    from_round: int,
    min_obs: int,
) -> dict[int, dict[int, float]]:
    """round -> {client: trailing mean}, keeping the ROUND grouping.

    `trailing_sweep.trailing` flattens every round into one list, which is right for
    fitting a global band and useless here: a per-round rule needs the round's whole
    population at once. Same semantics as the live `TrailingMean` otherwise -- a deque
    capped at `window`, non-finite values never appended, history accumulating from round
    1 while reporting starts at `from_round`, and a client with fewer than `min_obs`
    observations having no score yet.
    """
    history: dict[int, deque] = defaultdict(lambda: deque(maxlen=max(1, window)))
    out: dict[int, dict[int, float]] = {}
    for rnd in sorted(rounds):
        for client_id, value in rounds[rnd].items():
            if np.isfinite(value):
                history[client_id].append(float(value))
        if rnd < from_round:
            continue
        scores = {c: float(np.mean(h)) for c, h in history.items() if len(h) >= min_obs}
        if scores:
            out[rnd] = scores
    return out


def gap_threshold(
    scores: dict[int, float],
    min_gap: float,
    max_frac: float,
) -> float | None:
    """The cut point for one round, or None to abstain.

    Returns the LOWEST score in the upper group, so the caller excludes on `>=`, matching
    the live `_band_vote` convention exactly.
    """
    values = np.sort(np.asarray(list(scores.values()), dtype=np.float64))
    n = values.size
    if n < 4:
        return None

    # Search above the median only. The adversarial group is the minority by assumption
    # (20 % by design, and a defense that cannot assume a minority cannot act at all), so
    # a gap in the lower half would be splitting benign clients from one another.
    start = n // 2
    gaps = values[start + 1:] - values[start:-1]
    if gaps.size == 0:
        return None
    best = int(np.argmax(gaps))
    if float(gaps[best]) < min_gap:
        return None                      # no gap worth acting on: abstain

    cut_index = start + best + 1
    if (n - cut_index) / n > max_frac:
        return None                      # would discard too many: abstain
    return float(values[cut_index])


def evaluate(
    run: str,
    window: int,
    from_round: int,
    min_obs: int,
    min_gap: float,
    max_frac: float,
    signal: str,
) -> dict | None:
    rounds = read_rounds(run, signal)
    if not rounds:
        return None
    try:
        truth = read_profiles(run)
    except (OSError, KeyError, ValueError):
        return None

    per_round = trailing_by_round(rounds, window, from_round, min_obs)
    if not per_round:
        return None

    hits = {p: [] for p in PROFILES}
    fired = 0
    for scores in per_round.values():
        cut = gap_threshold(scores, min_gap, max_frac)
        if cut is not None:
            fired += 1
        for client_id, value in scores.items():
            profile = truth.get(client_id)
            if profile in hits:
                hits[profile].append(1.0 if (cut is not None and value >= cut) else 0.0)
    out = {p: (float(np.mean(v)) if v else float("nan")) for p, v in hits.items()}
    out["fired"] = fired / len(per_round)
    out["rounds"] = len(per_round)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--attacked", nargs="+", required=True)
    parser.add_argument("--control", nargs="+", required=True)
    parser.add_argument("--signal", default="cluster_margin")
    parser.add_argument("--window", type=int, default=40)
    parser.add_argument("--from-round", type=int, default=20)
    parser.add_argument("--min-observations", type=int, default=5)
    parser.add_argument("--max-frac", type=float, default=0.35,
                        help="never exclude more than this fraction in a round; above it "
                             "the rule has found partition structure, not an attack")
    parser.add_argument("--min-gap", type=float, nargs="+",
                        default=[0.0, 0.02, 0.05, 0.08, 0.12, 0.18, 0.25],
                        help="abstain when the largest gap is smaller than this. 0.0 "
                             "means never abstain, which is LFighter's always-fire rule "
                             "and is included so the cost of abstention is visible.")
    args = parser.parse_args()

    attacked = [d for p in args.attacked for d in sorted(glob.glob(p)) if os.path.isdir(d)]
    control = [d for p in args.control for d in sorted(glob.glob(p)) if os.path.isdir(d)]
    if not attacked or not control:
        print("need at least one attacked run and one control run", file=sys.stderr)
        return 1

    print()
    print(f"signal {args.signal}   K={args.window}   rounds >= {args.from_round}"
          f"   max-frac {args.max_frac}")
    print(f"attacked {len(attacked)}: {', '.join(os.path.basename(r) for r in attacked)}")
    print(f"control  {len(control)}: {', '.join(os.path.basename(r) for r in control)}")
    print()
    print("  the fixed band at this window measured, on seeds 0-2 then held out on 3-4:")
    print("      P1 1.25% mean / 2.50% worst   P2 0.00%   P3 94.76% mean / 90.00% worst")
    print("      clean control 0.00% false alarms")

    header = (f"  {'min-gap':>8} {'P3 mean':>9} {'P3 WORST':>9} {'P1 mean':>9} "
              f"{'P1 worst':>9} {'P2 worst':>9} {'clean FP':>9} {'fires':>7}")
    print()
    print("=" * len(header))
    print("  WORST is across seeds -- it is what a reviewer running your code will hit")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for min_gap in args.min_gap:
        rows = []
        for run in attacked:
            got = evaluate(run, args.window, args.from_round, args.min_observations,
                           min_gap, args.max_frac, args.signal)
            if got:
                rows.append(got)
        cleans = []
        for run in control:
            got = evaluate(run, args.window, args.from_round, args.min_observations,
                           min_gap, args.max_frac, args.signal)
            if got:
                cleans.append(got)
        if not rows or not cleans:
            print(f"  {min_gap:8.3f}   no usable runs at this setting")
            continue

        p3 = np.array([r["p3_attacker"] for r in rows], dtype=np.float64)
        p1 = np.array([r["p1_benign"] for r in rows], dtype=np.float64)
        p2 = np.array([r["p2_noisy"] for r in rows], dtype=np.float64)
        # Every crossing on an attack-free run is a false alarm, whatever the client's
        # nominal profile: with flip_rate 0.0 the P3 clients are honest too.
        clean = np.array([max(c["p1_benign"], c["p2_noisy"], c["p3_attacker"])
                          for c in cleans], dtype=np.float64)
        fires = float(np.mean([r["fired"] for r in rows]))
        print(f"  {min_gap:8.3f} {100 * np.nanmean(p3):8.2f}% {100 * np.nanmin(p3):8.2f}% "
              f"{100 * np.nanmean(p1):8.2f}% {100 * np.nanmax(p1):8.2f}% "
              f"{100 * np.nanmax(p2):8.2f}% {100 * np.nanmax(clean):8.2f}% "
              f"{100 * fires:6.1f}%")

    print()
    print("  READING IT")
    print("    `fires` is how often the rule acted at all. At min-gap 0.0 it fires every")
    print("    round -- that row IS LFighter's always-reject rule on our signal, and its")
    print("    clean-FP column is the cost of never abstaining.")
    print()
    print("    Ship this only if worst-case P3 beats 90.00% AND clean FP stays near 0%.")
    print("    A row that wins on detection while the control column climbs has bought")
    print("    detection with the contribution, which is not a trade we make.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
