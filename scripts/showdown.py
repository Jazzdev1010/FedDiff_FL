#!/usr/bin/env python
"""FedDiff against LFighter, seed by seed, on every column that decides the paper.

    python scripts/showdown.py --feddiff 'results/*a10_sd_feddiff_s*' \
                               --lfighter 'results/*a10_lfighter_s*'

WHY A SEPARATE SCRIPT
---------------------
`exclusion_table.py` ranks every method on one list, which is right for the baseline table
and wrong for this. Seven of nine baselines do not defend this attack at all; the only
comparison that decides anything is ours against LFighter, and it has to be made SEED BY
SEED on the same partition. A mean over five of our seeds against a mean over four of
theirs is not a comparison, it is two summaries side by side -- and with P3 detection
ranging 82.7-99.7 % across our own seeds, the seed is the dominant term.

WHAT IT MEASURES, AND WHY THESE FIVE
------------------------------------
    P3 caught   attackers excluded.      LFighter's strength: 96.6-100 %.
    P2 excl     honest-noisy clients excluded. The error this work exists to avoid --
                and BOTH methods are near zero here under a full-strength attack. That
                is the honest finding: the P2 story does not separate us in THIS setting.
                It separates us when the attack is stealthy or absent, which is a
                different experiment and must not be quoted as though it were this one.
    P1 excl     benign clients excluded. What LFighter SPENDS to reach 100 %: 3.5-16.1 %.
                The budget we had been refusing to spend.
    accuracy    final model quality.     Ours led on all four paired seeds.
    src->tgt    attack success, against a clean federation's own 0.2120 floor.
                Theirs led on all four.

A win on P3 alone is not a win: a defense that excludes forty clients a round catches
every attacker and is still the wrong defense. The verdict counts columns, counts them by
seed rather than by mean, and reports ties rather than resolving them in our favour.

Last-10-round means, not the final round. One round moves src->tgt by several points, and
reading one is how a comparison gets decided by noise.

Reads finished runs, writes nothing, and uses ground truth only to label rows.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

METRICS = ("test_accuracy", "source_class_recall", "source_to_target_rate")


def seed_of(run: str) -> int | None:
    """Seed from a run directory name, e.g. ..._a10_lfighter_s3 -> 3."""
    match = re.search(r"_s(\d+)$", os.path.basename(run.rstrip("/\\")))
    return int(match.group(1)) if match else None


def exclusion(run: str, from_round: int, at_round: int | None = None) -> dict[str, float]:
    """Mean P1/P2/P3 exclusion over rounds in [from_round, at_round]."""
    out: dict[str, list[float]] = {"p1": [], "p2": [], "p3": [], "n": []}
    for path in sorted(glob.glob(os.path.join(run, "signals", "weights_*.json"))):
        rnd = int(os.path.basename(path).split("_")[1].split(".")[0])
        if rnd < from_round or (at_round is not None and rnd > at_round):
            continue
        try:
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        scored = payload.get("scored")
        if not scored:
            continue
        for key, field in (("p1", "p1_false_exclusion_rate"),
                           ("p2", "p2_false_exclusion_rate"),
                           ("p3", "p3_detection_rate")):
            value = scored.get(field)
            if value is not None:
                out[key].append(float(value))
        out["n"].append(float(payload.get("n_excluded", 0)))
    return {k: (float(np.mean(v)) if v else float("nan")) for k, v in out.items()}


def quality(run: str, tail: int = 10, at_round: int | None = None) -> dict[str, float]:
    """Means of the `tail` rounds ending at `at_round` (or at the run's last round).

    `at_round` is what makes a 100-round run comparable with a 50-round one. Without it
    this takes rounds 91-100 from one and 41-50 from the other and calls them the same
    measurement, which is how a round-count mismatch silently decides a comparison. Every
    round is in rounds.csv, so truncating costs nothing and no run has to be repeated
    because the other one was configured differently.
    """
    path = os.path.join(run, "rounds.csv")
    blank = {k: float("nan") for k in METRICS}
    if not os.path.exists(path):
        return blank
    try:
        with open(path, encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except OSError:
        return blank
    if at_round is not None:
        kept = []
        for row in rows:
            try:
                if int(float(row.get("round", "nan"))) <= at_round:
                    kept.append(row)
            except (TypeError, ValueError):
                continue
        # A run that never reached `at_round` must not be silently reported on fewer
        # rounds than its partner: say nothing rather than something misleading.
        if len(kept) < tail:
            return blank
        rows = kept
    rows = rows[-tail:]
    out = {}
    for key in METRICS:
        values = []
        for row in rows:
            raw = row.get(key)
            if raw in (None, ""):
                continue
            try:
                value = float(raw)
            except ValueError:
                continue
            if np.isfinite(value):
                values.append(value)
        out[key] = float(np.mean(values)) if values else float("nan")
    return out


def collect(patterns: list[str], from_round: int,
            at_round: int | None = None) -> dict[int, dict]:
    """seed -> metrics, for every run matching any pattern. A later run wins a clash."""
    found: dict[int, dict] = {}
    for pattern in patterns:
        for run in sorted(glob.glob(pattern)):
            if not os.path.isdir(run):
                continue
            seed = seed_of(run)
            if seed is None:
                continue
            row = {"run": os.path.basename(run.rstrip("/\\"))}
            row.update(exclusion(run, from_round, at_round))
            row.update(quality(run, at_round=at_round))
            found[seed] = row
    return found


def pct(value: float) -> str:
    return "   n/a" if not np.isfinite(value) else f"{100 * value:5.1f}%"


def num(value: float) -> str:
    return "   n/a" if not np.isfinite(value) else f"{value:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--feddiff", nargs="+", required=True, help="glob(s)")
    parser.add_argument("--lfighter", nargs="+", required=True, help="glob(s)")
    parser.add_argument("--from-round", type=int, default=20)
    parser.add_argument("--at-round", type=int, default=None,
                        help="truncate EVERY run to this round before comparing, so a "
                             "100-round run and a 50-round one are measured on the same "
                             "window. A run that never reached it reports n/a.")
    parser.add_argument("--floor", type=float, default=0.2120,
                        help="src->tgt on a clean federation with no attack (a10_control)")
    args = parser.parse_args()

    ours = collect(args.feddiff, args.from_round, args.at_round)
    theirs = collect(args.lfighter, args.from_round, args.at_round)
    seeds = sorted(set(ours) & set(theirs))
    if not seeds:
        print("no seed has BOTH a FedDiff and an LFighter run.", file=sys.stderr)
        print(f"  feddiff seeds  {sorted(ours)}", file=sys.stderr)
        print(f"  lfighter seeds {sorted(theirs)}", file=sys.stderr)
        return 1

    unpaired = set(ours) ^ set(theirs)
    header = (f"{'seed':<5} {'method':<9} {'P3 caught':>10} {'P2 excl':>9} {'P1 excl':>9} "
              f"{'excl/rd':>8} {'accuracy':>9} {'src->tgt':>9}")
    print()
    print(f"paired on {len(seeds)} seed(s): {', '.join(str(s) for s in seeds)}"
          f"   rounds {args.from_round}"
          f"{('-' + str(args.at_round)) if args.at_round else '+'}"
          f"   clean floor src->tgt {args.floor:.4f}")
    if unpaired:
        print(f"  UNPAIRED, therefore excluded: seeds {sorted(unpaired)}")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for seed in seeds:
        for label, table in (("FedDiff", ours), ("LFighter", theirs)):
            row = table[seed]
            print(f"{seed:<5} {label:<9} {pct(row['p3']):>10} {pct(row['p2']):>9} "
                  f"{pct(row['p1']):>9} {row['n']:8.1f} {num(row['test_accuracy']):>9} "
                  f"{num(row['source_to_target_rate']):>9}")
        print("-" * len(header))

    print()
    print("ACROSS SEEDS   mean +- std, and who leads, counted BY SEED")
    print("=" * len(header))
    columns = (
        ("P3 caught", "p3", True, pct),
        ("P2 excluded", "p2", False, pct),
        ("P1 excluded", "p1", False, pct),
        ("accuracy", "test_accuracy", True, num),
        ("src->tgt", "source_to_target_rate", False, num),
    )
    wins = {"FedDiff": 0, "LFighter": 0, "tie": 0}
    for name, key, higher_is_better, fmt in columns:
        a = np.array([ours[s][key] for s in seeds], dtype=np.float64)
        b = np.array([theirs[s][key] for s in seeds], dtype=np.float64)
        if not (np.isfinite(a).any() and np.isfinite(b).any()):
            continue
        pairs = [(x, y) for x, y in zip(a, b) if np.isfinite(x) and np.isfinite(y)]
        n_eq = sum(1 for x, y in pairs if x == y)
        n_ours = sum(1 for x, y in pairs
                     if x != y and ((x > y) if higher_is_better else (x < y)))
        n_theirs = len(pairs) - n_ours - n_eq
        if n_ours > n_theirs:
            leader = "FedDiff"
        elif n_theirs > n_ours:
            leader = "LFighter"
        else:
            leader = "tie"
        wins[leader] += 1
        arrow = "higher is better" if higher_is_better else "lower is better"
        print(f"  {name:<13} FedDiff {fmt(float(np.nanmean(a)))} +- "
              f"{fmt(float(np.nanstd(a))).strip():<7} "
              f"LFighter {fmt(float(np.nanmean(b)))} +- "
              f"{fmt(float(np.nanstd(b))).strip():<7} "
              f"-> {leader:<9} ({n_ours}-{n_theirs}-{n_eq} by seed, {arrow})")

    print()
    print(f"  COLUMNS WON   FedDiff {wins['FedDiff']}   LFighter {wins['LFighter']}"
          f"   tied {wins['tie']}")
    print()
    print("  A win on P3 alone is not a win. A defense that discards forty clients a")
    print("  round catches every attacker and is still the wrong defense, which is why")
    print("  P1 and accuracy are counted on the same footing as detection.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
