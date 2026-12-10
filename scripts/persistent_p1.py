#!/usr/bin/env python
"""Which benign clients get excluded, how often, and why.

    python scripts/persistent_p1.py results/<run> [results/<run2> ...]
    python scripts/persistent_p1.py results/*cm_k5* --band 0.3386 --window 5

THE TWO QUESTIONS
-----------------
1. **Why is there a detection ceiling?** The joint sweep showed no band reaches 98 %
   detection without either ~11 % benign false exclusion or ~8 % false alarms on an
   attack-free federation. Averaging over a window removes clients that cross the band
   *occasionally*; it cannot remove clients that cross it *every round*. So a floor exists
   if and only if some benign clients are persistently in the suspicious cluster.

2. **Why does the result move between seeds?** Measured P1 false exclusion over three
   seeds: 0.3 %, 15.0 %, 5.0 %. That is not noise around a number, it is a different
   answer each time, and it has to be explained before any of it goes in a paper.

THE HYPOTHESIS
--------------
`cluster_margin` is built from the output-layer rows of the two most-moved classes. A
benign client holding almost no data on those two classes has nothing to push those rows
with, so its update there is drift rather than signal, and drift has no reason to sit on
the benign side of a k-means split. Such a client looks like an attacker for a reason that
has nothing to do with its behaviour.

If that is right:

* excluded benign clients should hold *less* data on the attacked pair than retained ones
* `exclusion rate` should correlate negatively with the client's share of that pair
* the Dirichlet partition is reseeded per run, so *which* clients are data-poor on those
  two classes changes with the seed — which would explain the variance directly

If it is wrong — if excluded benign clients hold as much attacked-class data as anyone —
then the floor is something else, and this file says so rather than confirming a story.

WHAT IT DOES NOT DO
-------------------
This is a diagnostic, not a defense. It reads the client registry, which is ground truth.
Nothing here is available to the aggregator, and no fix derived from it may use the
registry either.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_registry(run: str) -> tuple[dict[int, str], dict[int, dict[int, int]]]:
    """client_id -> profile, and client_id -> {class: count}."""
    with open(os.path.join(run, "client_registry.json"), "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    profiles, counts = {}, {}
    for row in payload["clients"]:
        cid = int(row["client_id"])
        profiles[cid] = str(row["profile"])
        counts[cid] = {int(k): int(v) for k, v in (row.get("class_counts") or {}).items()}
    return profiles, counts


def attack_pair(run: str) -> tuple[int | None, int | None]:
    path = os.path.join(run, "manifest.json")
    if not os.path.exists(path):
        return None, None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            attack = (json.load(handle).get("config") or {}).get("attack") or {}
        if attack.get("enabled", True) and attack.get("source_class") is not None:
            return int(attack["source_class"]), int(attack["target_class"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        pass
    return None, None


def margins(run: str, signal: str) -> dict[int, dict[int, float]]:
    """round -> {client_id: raw per-round margin}."""
    out: dict[int, dict[int, float]] = {}
    for path in sorted(glob.glob(os.path.join(run, "signals", "shape_*.json"))):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                rows = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        if not rows:
            continue
        rnd = int(rows[0].get("round", 0))
        scores = {}
        for row in rows:
            value = row.get(signal)
            if value is None:
                continue
            try:
                scores[int(row["client_id"])] = float(value)
            except (KeyError, TypeError, ValueError):
                continue
        if scores:
            out[rnd] = scores
    return out


def exclusion_rates(
    rounds: dict[int, dict[int, float]],
    band: float,
    window: int,
    from_round: int,
    min_observations: int = 5,
) -> dict[int, float]:
    """client_id -> fraction of scored rounds whose trailing mean crosses the band.

    The history accumulates from the first round, exactly as the live profiler does; only
    the counting starts at `from_round`.
    """
    history: dict[int, deque] = defaultdict(lambda: deque(maxlen=max(1, window)))
    crossed: dict[int, list[bool]] = defaultdict(list)
    for rnd in sorted(rounds):
        for cid, value in rounds[rnd].items():
            if not np.isfinite(value):
                continue
            history[cid].append(value)
            if rnd < from_round or len(history[cid]) < min(window, min_observations):
                continue
            crossed[cid].append(float(np.mean(history[cid])) >= band)
    return {cid: float(np.mean(v)) for cid, v in crossed.items() if v}


def pair_share(counts: dict[int, int], source: int, target: int) -> float:
    """What fraction of this client's data lies in the two attacked classes."""
    total = sum(counts.values())
    if total == 0:
        return float("nan")
    return (counts.get(source, 0) + counts.get(target, 0)) / total


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Rank correlation, without scipy. NaN when either side is constant."""
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    def rank(v):
        order = v.argsort()
        r = np.empty(len(v), dtype=np.float64)
        r[order] = np.arange(len(v), dtype=np.float64)
        _, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
        sums = np.zeros(len(counts))
        np.add.at(sums, inverse, r)
        return (sums / counts)[inverse]
    rx, ry = rank(x[ok]), rank(y[ok])
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--signal", default="cluster_margin")
    parser.add_argument("--band", type=float, default=0.3386)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--from-round", type=int, default=20)
    parser.add_argument("--often", type=float, default=0.5,
                        help="a client is PERSISTENT if it crosses in at least this "
                             "fraction of rounds")
    args = parser.parse_args()

    pooled_rate: list[float] = []
    pooled_share: list[float] = []
    flagged_sets: dict[str, set[int]] = {}

    for run in args.runs:
        run = run.rstrip("/\\")
        name = os.path.basename(run)
        try:
            profiles, counts = load_registry(run)
        except (OSError, KeyError, json.JSONDecodeError) as error:
            print(f"\n{name}: no usable registry ({error})")
            continue
        source, target = attack_pair(run)
        if source is None:
            print(f"\n{name}: no attack pair in the manifest; skipping")
            continue

        rates = exclusion_rates(margins(run, args.signal), args.band,
                                args.window, args.from_round)
        if not rates:
            print(f"\n{name}: no logged {args.signal!r}; skipping")
            continue

        p1 = [c for c in rates if profiles.get(c) == "p1_benign"]
        if not p1:
            print(f"\n{name}: no benign clients scored; skipping")
            continue

        rate = np.array([rates[c] for c in p1])
        share = np.array([pair_share(counts.get(c, {}), source, target) for c in p1])
        persistent = rate >= args.often
        never = rate == 0.0

        print(f"\n{'=' * 72}")
        print(f"{name}    attacked pair ({source}, {target})    "
              f"band {args.band}  K={args.window}")
        print(f"  benign clients scored        {len(p1)}")
        print(f"  mean exclusion rate          {100 * rate.mean():.1f}%")
        print(f"  never excluded               {int(never.sum())}")
        print(f"  PERSISTENT (>= {100 * args.often:.0f}% of rounds)  "
              f"{int(persistent.sum())}")

        if persistent.any() and (~persistent).any():
            print(f"\n  share of data in classes {source} and {target}:")
            print(f"    persistent benign clients  {100 * np.nanmean(share[persistent]):.2f}%"
                  f"   (n={int(persistent.sum())})")
            print(f"    the rest                   "
                  f"{100 * np.nanmean(share[~persistent]):.2f}%"
                  f"   (n={int((~persistent).sum())})")
            direction = ("LESS — consistent with the hypothesis"
                         if np.nanmean(share[persistent]) < np.nanmean(share[~persistent])
                         else "MORE — hypothesis NOT supported")
            print(f"    persistently-excluded clients hold {direction}")

        rho = spearman(rate, share)
        print(f"\n  rank correlation, exclusion rate vs attacked-pair share: {rho:+.3f}")
        print("    negative = data-poor clients are excluded more"
              " (the hypothesis)")

        flagged_sets[name] = {c for c, keep in zip(p1, persistent) if keep}
        pooled_rate.extend(rate.tolist())
        pooled_share.extend(share.tolist())

    if len(pooled_rate) >= 3:
        print(f"\n{'=' * 72}")
        print(f"POOLED over {len(args.runs)} run(s), {len(pooled_rate)} benign clients")
        print(f"  rank correlation: {spearman(np.array(pooled_rate), np.array(pooled_share)):+.3f}")

    if len(flagged_sets) > 1:
        print(f"\n  do the SAME benign clients get excluded across runs?")
        names = list(flagged_sets)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                sa, sb = flagged_sets[a], flagged_sets[b]
                union = sa | sb
                overlap = len(sa & sb) / len(union) if union else float("nan")
                print(f"    {a[-18:]} vs {b[-18:]}:  "
                      f"{len(sa & sb)} shared of {len(union)}  (Jaccard {overlap:.2f})")
        print("    LOW overlap across seeds means the partition decides who is excluded,")
        print("    which would explain why P1 moved 0.3% / 15.0% / 5.0% between seeds.")
    print()


if __name__ == "__main__":
    main()
