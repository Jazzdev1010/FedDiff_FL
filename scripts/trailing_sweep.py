#!/usr/bin/env python
"""Does averaging a signal over rounds separate detection from false alarms?

    python scripts/trailing_sweep.py --attacked results/<run> --control results/<run>
    python scripts/trailing_sweep.py --attacked ... --control ... --windows 1,5,10,20

THE PROBLEM THIS ANSWERS
------------------------
Banding `cluster_margin` one round at a time, measured on the live runs:

    band    clean FP   P1 excl   P2 excl   P3 caught
    0.2000    27.97 %    7.26 %    0.00 %    95.48 %
    0.4364     3.71 %    0.08 %    0.00 %    71.77 %
    0.4700     2.06 %    0.08 %    0.00 %    63.71 %

P2 is 0.00 % everywhere and P1 is inside budget almost everywhere, so neither is the
constraint. The constraint is that **false alarms on a clean federation and detection on
an attacked one move together**, and no single-round threshold separates them. P3 never
reaches 98 %.

THE HYPOTHESIS
--------------
The populations differ in CONSISTENCY, not only in level. An attacker sits in the
suspicious cluster nearly every round — that is what makes it an attacker. An honest
client lands there occasionally, by the luck of which way k-means split that round. If
those occasional crossings are scattered across different clients on different rounds,
averaging each client's margin over a window removes them while leaving an attacker's
average almost unchanged.

If true, the clean-federation false-positive rate should fall much faster with window
length than detection does. If false — if the same few honest clients cross every round —
averaging changes nothing, and the ceiling is real.

WHY MEASURE BEFORE IMPLEMENTING
-------------------------------
D-041 was implemented on an offline measurement taken from a run whose regime the change
itself destroyed, and it failed live at 0.0 % detection. Everything here is read from runs
that have already finished under the conditions being reported: the attacked run with the
defense live, and the no-attack control. No recomputation, no oracle.

GROUND TRUTH IS READ FOR SCORING ONLY, offline, after the fact.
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

PROFILES = ("p1_benign", "p2_noisy", "p3_attacker")


def read_rounds(run: str, signal: str) -> dict[int, dict[int, float]]:
    """round -> {client_id: value}, from what the run logged."""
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


def read_profiles(run: str) -> dict[int, str]:
    path = os.path.join(run, "client_registry.json")
    with open(path, "r", encoding="utf-8") as handle:
        registry = json.load(handle)
    return {int(c["client_id"]): str(c["profile"]) for c in registry["clients"]}


def trailing(
    rounds: dict[int, dict[int, float]],
    window: int,
    from_round: int,
    min_observations: int,
) -> list[tuple[int, float]]:
    """(client_id, trailing mean) for every scored client-round at or after from_round.

    The history accumulates from the FIRST round, not from `from_round`: that is what a
    live profiler would have. Only the reporting starts at `from_round`.

    A client with fewer than `min_observations` values has no score yet — the live rule
    abstains there, and under routing an abstaining authority excludes nobody.
    """
    history: dict[int, deque] = defaultdict(lambda: deque(maxlen=max(1, window)))
    out: list[tuple[int, float]] = []
    for rnd in sorted(rounds):
        for client_id, value in rounds[rnd].items():
            if not np.isfinite(value):
                continue
            history[client_id].append(value)
            if rnd < from_round:
                continue
            if len(history[client_id]) < min(window, min_observations):
                continue
            out.append((client_id, float(np.mean(history[client_id]))))
    return out


def by_profile(scored: list[tuple[int, float]],
               profiles: dict[int, str]) -> dict[str, np.ndarray]:
    bins: dict[str, list[float]] = {p: [] for p in PROFILES}
    for client_id, value in scored:
        profile = profiles.get(client_id)
        if profile in bins:
            bins[profile].append(value)
    return {p: np.array(v, dtype=np.float64) for p, v in bins.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--attacked", required=True, help="run directory with the attack")
    parser.add_argument("--control", required=True, help="no-attack control run directory")
    parser.add_argument("--signal", default="cluster_margin")
    parser.add_argument("--windows", default="1,3,5,10,20")
    parser.add_argument("--from-round", type=int, default=20)
    parser.add_argument("--min-observations", type=int, default=5)
    parser.add_argument("--goal-p3", type=float, default=0.98)
    parser.add_argument("--cap-clean", type=float, default=0.02,
                        help="acceptable false-positive rate on a clean federation")
    args = parser.parse_args()

    windows = [int(w) for w in args.windows.split(",") if w.strip()]
    attacked_rounds = read_rounds(args.attacked, args.signal)
    control_rounds = read_rounds(args.control, args.signal)
    if not attacked_rounds or not control_rounds:
        raise SystemExit(f"no logged {args.signal!r} in one of the runs")
    profiles = read_profiles(args.attacked)

    print(f"\nsignal      {args.signal}")
    print(f"attacked    {os.path.basename(args.attacked.rstrip('/'))}")
    print(f"control     {os.path.basename(args.control.rstrip('/'))}")
    print(f"rounds >=   {args.from_round}   min observations {args.min_observations}")

    best: dict | None = None

    for window in windows:
        scored = trailing(attacked_rounds, window, args.from_round, args.min_observations)
        groups = by_profile(scored, profiles)
        clean = np.array([v for _, v in trailing(
            control_rounds, window, args.from_round, args.min_observations)])
        p1, p2, p3 = groups["p1_benign"], groups["p2_noisy"], groups["p3_attacker"]
        if p3.size == 0 or clean.size == 0:
            continue

        # Sweep the band over the attacker range; the interesting region is where
        # detection is still high.
        bands = np.unique(np.quantile(p3, np.linspace(0.0, 0.6, 180)))
        print(f"\n{'=' * 66}\nK = {window}"
              f"    attacked client-rounds {len(scored)}, clean {clean.size}")
        print(f"{'band':>8} {'clean FP':>11} {'P1 excl':>9} {'P2 excl':>9} {'P3 caught':>10}")
        print("-" * 66)

        rows = []
        for band in bands:
            row = {
                "window": window,
                "band": float(band),
                "clean": float((clean >= band).mean()),
                "p1": float((p1 >= band).mean()),
                "p2": float((p2 >= band).mean()) if p2.size else float("nan"),
                "p3": float((p3 >= band).mean()),
            }
            rows.append(row)

        # Print a readable subset: the band meeting the detection goal, the band meeting
        # the clean-FP cap, and a few in between.
        show = []
        hit_p3 = [r for r in rows if r["p3"] >= args.goal_p3]
        if hit_p3:
            show.append(max(hit_p3, key=lambda r: r["band"]))
        hit_clean = [r for r in rows if r["clean"] <= args.cap_clean]
        if hit_clean:
            show.append(min(hit_clean, key=lambda r: r["band"]))
        step = max(1, len(rows) // 6)
        show += rows[::step]
        seen = set()
        for row in sorted(show, key=lambda r: r["band"]):
            key = round(row["band"], 4)
            if key in seen:
                continue
            seen.add(key)
            print(f"{row['band']:8.4f} {100 * row['clean']:10.2f}% "
                  f"{100 * row['p1']:8.2f}% {100 * row['p2']:8.2f}% "
                  f"{100 * row['p3']:9.2f}%")

        # The shipping candidate: highest detection among bands whose clean-federation
        # false-positive rate is acceptable.
        feasible = [r for r in rows if r["clean"] <= args.cap_clean
                    and r["p1"] <= args.cap_clean and r["p2"] <= args.cap_clean]
        if feasible:
            pick = max(feasible, key=lambda r: r["p3"])
            print(f"\n  best with clean FP, P1 and P2 all <= {100 * args.cap_clean:.0f}%:"
                  f"  band {pick['band']:.4f}  ->  P3 {100 * pick['p3']:.2f}%")
            if best is None or pick["p3"] > best["p3"]:
                best = pick
        else:
            print(f"\n  no band keeps clean FP, P1 and P2 all under "
                  f"{100 * args.cap_clean:.0f}% at this window")

    print(f"\n{'=' * 66}")
    if best:
        print(f"BEST OVERALL   K = {best['window']}   band {best['band']:.4f}")
        print(f"  clean FP {100 * best['clean']:.2f}%   P1 {100 * best['p1']:.2f}%"
              f"   P2 {100 * best['p2']:.2f}%   P3 caught {100 * best['p3']:.2f}%")
        print(f"  goal was P3 >= {100 * args.goal_p3:.0f}%: "
              + ("MET" if best["p3"] >= args.goal_p3 else "NOT MET"))
    else:
        print("No window and band satisfies the caps. The ceiling is real for this "
              "signal, and the paper should report the trade-off curve instead.")
    print()


if __name__ == "__main__":
    main()
