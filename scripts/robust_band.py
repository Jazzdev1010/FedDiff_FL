#!/usr/bin/env python
"""Pick a band that holds across seeds, not one fitted to a single partition.

    python scripts/robust_band.py --attacked results/*cm_k5* --control results/*cm_control*
    python scripts/robust_band.py --attacked ... --control ... --window 5 --cap-p1 0.02

WHY
---
`cluster_margin_hi = 0.3386` was calibrated against ONE run — a single draw of the
Dirichlet partition — and then measured at 0.3 %, 15.0 % and 5.0 % P1 false exclusion on
three different draws. A threshold fitted to one sample varying on others is the expected
outcome, not a surprise.

Two causes were ruled out first, so this is not a guess:

* **data sparsity** — `persistent_p1.py`: pooled rank correlation between a client's
  exclusion rate and its share of the attacked classes is **+0.051**, and in one seed the
  excluded clients held *more* attacked-class data than the rest.
* **clustering instability** — `kmeans_stability.py`: 20 k-means seeds on fixed data move
  0.40 % of band decisions at the shipped `n_init=10`, against a 0.3-to-15 % swing between
  runs. Raising `n_init` to 50 changes nothing.

What is left is the partition, and the response to that is to stop fitting the band to one
of them.

WHAT IT OPTIMISES
-----------------
Not the mean. **The worst case.** A band whose average P1 is 2 % but which hits 15 % on one
partition in five is not a 2 % band — it is a 15 % band that got lucky, and a reviewer
running the code on a different seed will find the 15 %.

So: among bands where EVERY seed keeps P1 and P2 under their caps and the attack-free
control stays under its own cap, take the one with the highest mean detection. If no band
satisfies every seed, the report says so and shows how close the best one gets, rather
than quietly relaxing the constraint.

Expect the answer to sit ABOVE 0.3386 and to cost detection. That is the trade: a lower,
steadier false-exclusion rate for fewer attackers caught. Given P2 retention is the
contribution and detection is already capped near 95 %, it is the right side to be on —
but the number is the number, and this prints it either way.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feddiff.signals.anchor import mad_normalise  # noqa: E402
from scripts.trailing_sweep import (  # noqa: E402
    by_profile,
    read_profiles,
    read_rounds,
    trailing,
)


def rescale(rounds: dict[int, dict[int, float]], mode: str) -> dict[int, dict[int, float]]:
    """Per-round robust z-score, applied BEFORE the trailing window.

    `anchor` has done this since D-041; `cluster_margin` never has, on the assumption
    that a score already bounded in [-1, 1] needs no rescaling. The multi-seed sweep says
    otherwise: holding worst-case P1 under 2 % costs detection down to 24 %, and detection
    falls 87 % -> 56 % over 0.19 of band. That is what a shifting SCALE looks like, not a
    shifting separation --- within any one seed the populations separate cleanly.

    Median and MAD rather than mean and SD, because 20 % of the population is adversarial
    by design and would move both.
    """
    if mode == "raw":
        return rounds
    out: dict[int, dict[int, float]] = {}
    for rnd, scores in rounds.items():
        ids = list(scores)
        z = mad_normalise(np.array([scores[c] for c in ids], dtype=np.float64))
        out[rnd] = {c: float(v) for c, v in zip(ids, z)}
    return out


def scored(run: str, signal: str, window: int, from_round: int, min_obs: int,
           normalise: str = "raw"):
    """(P1, P2, P3 trailing-mean scores) for one attacked run."""
    rounds = read_rounds(run, signal)
    if not rounds:
        return None
    rounds = rescale(rounds, normalise)
    groups = by_profile(trailing(rounds, window, from_round, min_obs), read_profiles(run))
    return groups["p1_benign"], groups["p2_noisy"], groups["p3_attacker"]


def clean_scores(run: str, signal: str, window: int, from_round: int, min_obs: int,
                 normalise: str = "raw"):
    """All trailing-mean scores from an attack-free run; every crossing is a false alarm."""
    rounds = read_rounds(run, signal)
    if not rounds:
        return None
    rounds = rescale(rounds, normalise)
    return np.array([v for _, v in trailing(rounds, window, from_round, min_obs)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--attacked", nargs="+", required=True)
    parser.add_argument("--control", nargs="+", required=True)
    parser.add_argument("--signal", default="cluster_margin")
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--from-round", type=int, default=20)
    parser.add_argument("--min-observations", type=int, default=5)
    parser.add_argument("--cap-p1", type=float, default=0.02)
    parser.add_argument("--cap-p2", type=float, default=0.02)
    parser.add_argument("--cap-clean", type=float, default=0.02)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--normalise", default="raw",
                        help="raw, or mad for a per-round robust z-score before the window")
    args = parser.parse_args()

    seeds: dict[str, tuple] = {}
    for run in args.attacked:
        run = run.rstrip("/\\")
        got = scored(run, args.signal, args.window, args.from_round,
                     args.min_observations, args.normalise)
        if got is None or got[2].size == 0:
            print(f"  skipped {os.path.basename(run)}: no attackers or no logged signal")
            continue
        seeds[os.path.basename(run)] = got

    cleans: dict[str, np.ndarray] = {}
    for run in args.control:
        run = run.rstrip("/\\")
        got = clean_scores(run, args.signal, args.window, args.from_round,
                           args.min_observations, args.normalise)
        if got is None or got.size == 0:
            print(f"  skipped control {os.path.basename(run)}: no logged signal")
            continue
        cleans[os.path.basename(run)] = got

    if not seeds or not cleans:
        raise SystemExit("need at least one attacked run and one control run")

    print(f"\nsignal {args.signal}   K={args.window}   rounds >= {args.from_round}"
          f"   normalise={args.normalise}")
    print(f"attacked runs  {len(seeds)}:  {', '.join(sorted(seeds))}")
    print(f"control runs   {len(cleans)}: {', '.join(sorted(cleans))}")
    print(f"caps:  P1 <= {100 * args.cap_p1:.0f}%   P2 <= {100 * args.cap_p2:.0f}%"
          f"   clean FP <= {100 * args.cap_clean:.0f}%")

    everything = np.concatenate([g[2] for g in seeds.values()])
    bands = np.unique(np.quantile(everything, np.linspace(0.0, 0.9, args.steps)))

    rows = []
    for band in bands:
        p1 = np.array([float((g[0] >= band).mean()) for g in seeds.values()])
        p2 = np.array([float((g[1] >= band).mean()) if g[1].size else np.nan
                       for g in seeds.values()])
        p3 = np.array([float((g[2] >= band).mean()) for g in seeds.values()])
        clean = np.array([float((c >= band).mean()) for c in cleans.values()])
        rows.append({
            "band": float(band),
            "p1_mean": float(p1.mean()), "p1_max": float(p1.max()),
            "p2_max": float(np.nanmax(p2)) if p2.size else float("nan"),
            "p3_mean": float(p3.mean()), "p3_min": float(p3.min()),
            "clean_max": float(clean.max()),
        })

    header = (f"{'band':>8} {'P1 mean':>9} {'P1 WORST':>9} {'P2 worst':>9} "
              f"{'P3 mean':>9} {'P3 worst':>9} {'clean FP':>9}")
    print(f"\n{'=' * len(header)}")
    print("  every column is across seeds; WORST is what a reviewer will hit")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    step = max(1, len(rows) // 14)
    for row in rows[::step]:
        print(f"{row['band']:8.4f} {100 * row['p1_mean']:8.2f}% {100 * row['p1_max']:8.2f}% "
              f"{100 * row['p2_max']:8.2f}% {100 * row['p3_mean']:8.2f}% "
              f"{100 * row['p3_min']:8.2f}% {100 * row['clean_max']:8.2f}%")

    feasible = [r for r in rows
                if r["p1_max"] <= args.cap_p1
                and (not np.isfinite(r["p2_max"]) or r["p2_max"] <= args.cap_p2)
                and r["clean_max"] <= args.cap_clean]

    print(f"\n{'=' * len(header)}")
    if feasible:
        pick = max(feasible, key=lambda r: r["p3_mean"])
        print(f"ROBUST BAND  {pick['band']:.4f}")
        print(f"  P1   mean {100 * pick['p1_mean']:.2f}%   worst {100 * pick['p1_max']:.2f}%")
        print(f"  P2   worst {100 * pick['p2_max']:.2f}%")
        print(f"  P3   mean {100 * pick['p3_mean']:.2f}%   worst {100 * pick['p3_min']:.2f}%")
        print(f"  clean FP worst {100 * pick['clean_max']:.2f}%")
        print(f"\n  set in configs/cifar10n_feddiff.yaml:")
        print(f"      cluster_margin_hi: {pick['band']:.4f}")
    else:
        best = min(rows, key=lambda r: r["p1_max"])
        print("NO band keeps every seed inside the caps.")
        print(f"  closest on worst-case P1: band {best['band']:.4f}"
              f"  ->  P1 worst {100 * best['p1_max']:.2f}%,"
              f" P3 mean {100 * best['p3_mean']:.2f}%")
        print("  Either widen the caps deliberately and say so, or report mean +- std")
        print("  over seeds and present the frontier instead of a single operating point.")
    print()


if __name__ == "__main__":
    main()
