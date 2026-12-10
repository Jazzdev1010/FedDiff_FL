#!/usr/bin/env python
"""Exclude on CLUSTER MEMBERSHIP held over time, not on an absolute margin.

    python scripts/persistence_sweep.py --attacked results/*cm_k5* --control results/*cm_control*
    python scripts/persistence_sweep.py --attacked ... --control ... --windows 3,5,10,20

WHY A FIXED BAND CANNOT WORK
----------------------------
`cluster_margin` is a distance ratio in [-1, 1], and D-043 bands it at an absolute value.
Measured across five partitions at the shipped band 0.3386:

    seed   P1 excl   P3 caught
      0      0.3 %     91.8 %
      1     15.0 %     85.3 %
      2      5.0 %     80.0 %
      4      8.7 %     75.8 %
      3     22.5 %     62.9 %

`robust_band.py` then showed no band fixes this: holding worst-case P1 under 2 % drives
mean detection to 24 %, and a per-round robust z-score does not help either (P3 worst
0.00 % — one partition's attackers never clear the threshold in MAD units).

The band is the problem. A margin of 0.34 does not mean the same thing in two different
partitions, because the geometry it is measured in changes.

WHAT LFIGHTER DOES INSTEAD
--------------------------
It never thresholds a number. It clusters each round and rejects whichever cluster it
judges malicious. That decision is *relative to that round's own geometry*, so it is
scale-free by construction — which is why its operating point does not drift the way ours
does, and why it reaches 97.4 % detection where our banded version reaches 79.2 %.

The cost is that it must reject a cluster EVERY round whether or not one deserves it: on
an attack-free federation it discarded 45.9 % of benign clients and 26.2 % of honest-noisy
ones, against FedDiff's 0.58 %.

THE SYNTHESIS THIS TESTS
------------------------
Take LFighter's adaptive criterion and make it ternary with persistence:

    in_minority_i(t)  =  margin_i(t) > 0        this round's cluster assignment
    excluded_i(t)     =  mean(in_minority_i over the last K rounds) >= fraction

The parameter is a FRACTION OF ROUNDS. It is dimensionless, so it cannot drift between
partitions the way an absolute margin does — and it keeps the property the band was for:
an honest client that lands in the suspicious cluster occasionally is not excluded, while
an attacker that lives there is. `kmeans_stability.py` already showed the assignment is
stable within a run (0.40 % of decisions flip across 20 k-means seeds), so the quantity
being accumulated is itself reliable.

Everything needed is already logged — `cluster_margin > 0` IS the assignment. No GPU, no
new runs, and nothing in the live decision path is touched by this file.

HOW TO READ IT
--------------
Worst case across seeds, not mean. A rule averaging 2 % P1 that hits 15 % on one partition
in five is a 15 % rule that got lucky, and a reviewer running the code on another seed
will find the 15 %.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.trailing_sweep import read_profiles, read_rounds  # noqa: E402

PROFILES = ("p1_benign", "p2_noisy", "p3_attacker")


def membership_rates(
    rounds: dict[int, dict[int, float]],
    window: int,
    from_round: int,
    min_observations: int = 5,
) -> list[tuple[int, float]]:
    """(client_id, fraction of the last `window` rounds spent in the minority cluster).

    `cluster_margin` is (d_benign - d_malicious) / (d_benign + d_malicious), so a POSITIVE
    margin means the client sits nearer the cluster the round judged malicious. The sign
    is the assignment; the magnitude is what we are deliberately discarding here.

    History accumulates from the first round, as the live profiler would; only the
    reporting starts at `from_round`.
    """
    history: dict[int, deque] = defaultdict(lambda: deque(maxlen=max(1, window)))
    out: list[tuple[int, float]] = []
    for rnd in sorted(rounds):
        for cid, value in rounds[rnd].items():
            if not np.isfinite(value):
                continue
            history[cid].append(1.0 if value > 0.0 else 0.0)
            if rnd < from_round or len(history[cid]) < min(window, min_observations):
                continue
            out.append((cid, float(np.mean(history[cid]))))
    return out


def grouped(rates: list[tuple[int, float]],
            profiles: dict[int, str]) -> dict[str, np.ndarray]:
    bins: dict[str, list[float]] = {p: [] for p in PROFILES}
    for cid, value in rates:
        profile = profiles.get(cid)
        if profile in bins:
            bins[profile].append(value)
    return {p: np.array(v, dtype=np.float64) for p, v in bins.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--attacked", nargs="+", required=True)
    parser.add_argument("--control", nargs="+", required=True)
    parser.add_argument("--signal", default="cluster_margin")
    parser.add_argument("--windows", default="3,5,10,20")
    parser.add_argument("--from-round", type=int, default=20)
    parser.add_argument("--min-observations", type=int, default=5)
    parser.add_argument("--cap-p1", type=float, default=0.02)
    parser.add_argument("--cap-p2", type=float, default=0.02)
    parser.add_argument("--cap-clean", type=float, default=0.02)
    args = parser.parse_args()

    windows = [int(w) for w in args.windows.split(",") if w.strip()]
    best: dict | None = None

    for window in windows:
        seeds: dict[str, dict[str, np.ndarray]] = {}
        for run in args.attacked:
            run = run.rstrip("/\\")
            rounds = read_rounds(run, args.signal)
            if not rounds:
                continue
            groups = grouped(
                membership_rates(rounds, window, args.from_round, args.min_observations),
                read_profiles(run),
            )
            if groups["p3_attacker"].size:
                seeds[os.path.basename(run)] = groups

        cleans: list[np.ndarray] = []
        for run in args.control:
            run = run.rstrip("/\\")
            rounds = read_rounds(run, args.signal)
            if not rounds:
                continue
            values = np.array([v for _, v in membership_rates(
                rounds, window, args.from_round, args.min_observations)])
            if values.size:
                cleans.append(values)

        if not seeds or not cleans:
            print(f"K={window}: not enough runs with a logged {args.signal!r}")
            continue

        header = (f"{'fraction':>9} {'P1 mean':>9} {'P1 WORST':>9} {'P2 worst':>9} "
                  f"{'P3 mean':>9} {'P3 worst':>9} {'clean FP':>9}")
        print(f"\n{'=' * len(header)}")
        print(f"K = {window}    {len(seeds)} attacked seed(s), {len(cleans)} control(s)")
        print("  exclude a client in the minority cluster for at least this"
              " fraction of the window")
        print("=" * len(header))
        print(header)
        print("-" * len(header))

        rows = []
        for fraction in np.round(np.arange(0.05, 1.001, 0.05), 3):
            p1 = np.array([float((g["p1_benign"] >= fraction).mean())
                           if g["p1_benign"].size else np.nan for g in seeds.values()])
            p2 = np.array([float((g["p2_noisy"] >= fraction).mean())
                           if g["p2_noisy"].size else np.nan for g in seeds.values()])
            p3 = np.array([float((g["p3_attacker"] >= fraction).mean())
                           for g in seeds.values()])
            clean = np.array([float((c >= fraction).mean()) for c in cleans])
            row = {"window": window, "fraction": float(fraction),
                   "p1_mean": float(np.nanmean(p1)), "p1_max": float(np.nanmax(p1)),
                   "p2_max": float(np.nanmax(p2)),
                   "p3_mean": float(p3.mean()), "p3_min": float(p3.min()),
                   "clean_max": float(clean.max())}
            rows.append(row)
            print(f"{row['fraction']:9.2f} {100 * row['p1_mean']:8.2f}% "
                  f"{100 * row['p1_max']:8.2f}% {100 * row['p2_max']:8.2f}% "
                  f"{100 * row['p3_mean']:8.2f}% {100 * row['p3_min']:8.2f}% "
                  f"{100 * row['clean_max']:8.2f}%")

        feasible = [r for r in rows
                    if r["p1_max"] <= args.cap_p1
                    and (not np.isfinite(r["p2_max"]) or r["p2_max"] <= args.cap_p2)
                    and r["clean_max"] <= args.cap_clean]
        if feasible:
            pick = max(feasible, key=lambda r: r["p3_mean"])
            print(f"\n  best within caps at K={window}: fraction {pick['fraction']:.2f}"
                  f"  ->  P3 mean {100 * pick['p3_mean']:.2f}%,"
                  f" worst {100 * pick['p3_min']:.2f}%")
            if best is None or pick["p3_mean"] > best["p3_mean"]:
                best = pick
        else:
            print(f"\n  no fraction keeps every seed inside the caps at K={window}")

    print(f"\n{'=' * 72}")
    if best:
        print(f"BEST RULE   K = {best['window']}   fraction >= {best['fraction']:.2f}")
        print(f"  P1   mean {100 * best['p1_mean']:.2f}%   worst {100 * best['p1_max']:.2f}%")
        print(f"  P2   worst {100 * best['p2_max']:.2f}%")
        print(f"  P3   mean {100 * best['p3_mean']:.2f}%   worst {100 * best['p3_min']:.2f}%")
        print(f"  clean FP worst {100 * best['clean_max']:.2f}%")
        print("\n  Compare: LFighter 10.7 % P1 / 97.4 % P3, and 45.9 % P1 on a clean")
        print("  federation. A rule beating BOTH is the result; beating only the second")
        print("  is the result the paper already has.")
    else:
        print("No (K, fraction) keeps every seed inside the caps.")
        print("  Membership persistence is no better than the margin band, and the")
        print("  variance is a property of this evidence channel rather than of how it")
        print("  is thresholded. Report mean +- std and the frontier.")
    print()


if __name__ == "__main__":
    main()
