#!/usr/bin/env python
"""Who did each defense exclude? The P2 false-exclusion table, across runs.

    python scripts/exclusion_table.py results/*sweep_* results/*feddiff*
    python scripts/exclusion_table.py --from-round 20 results/A results/B

Reads `signals/weights_*.json`, which every strategy writes from D-038 onward. Runs made
before that change have no such files and are reported as such --- the information was
never recorded and cannot be reconstructed, because only the COUNT of rejected clients
was kept, never which ones.

The P2 column is the one this project exists to report. No published defense reports it,
and a count of rejections cannot substitute: FedNoRo discarding 41 of 100 clients when 20
are adversarial is either the strongest evidence in the paper or nothing at all, and only
the per-client record distinguishes those.

COLUMNS, and why the table is sorted the way it is
--------------------------------------------------
    P3-P2       detection MINUS honest-noisy false exclusion. THE CONTRIBUTION, as one
                number, and the sort key. Catching every attacker is trivial if you may
                discard half the federation; keeping every honest client is trivial if you
                discard nobody. Only the gap between the two is a claim.
    P3 caught   adversarial clients given zero weight
    P2 excl     honest-but-noisy clients given zero weight -- the error this work exists
                to avoid
    P1 excl     benign clients given zero weight
    excl/rd     how many of the 100 clients the defense discarded per round, in total
    P2 shr      a P2 client's mean aggregation share relative to a P1 client's. 1.00 means
                honest-noisy clients are treated exactly as benign ones.
    P3 shr      the same for attackers. Several defenses down-weight rather than reject,
                so a P3 never formally excluded can still be neutralised -- or, far more
                often, left at full strength while P2 absorbs the penalty. At or above
                1.00 the defense is not resisting the attack at all, whatever its
                exclusion count says.

A defense that cannot tell P2 from P3 scores near zero on P3-P2 however it is tuned, and
that is the point: the column is not a ranking of effort, it is a test of whether the
distinction is being made at all.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np


def summarise(run: str, from_round: int) -> dict | None:
    """Mean exclusion rates over the rounds at or after `from_round`."""
    paths = sorted(glob.glob(os.path.join(run, "signals", "weights_*.json")))
    if not paths:
        return None

    kept: dict[str, list[float]] = {k: [] for k in
                                    ("p1", "p2", "p3", "n_excl",
                                     "share_p1", "share_p2", "share_p3")}
    method, rounds = "?", 0
    for path in paths:
        rnd = int(os.path.basename(path).split("_")[1].split(".")[0])
        if rnd < from_round:
            continue
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        method = payload.get("method", method)
        scored = payload.get("scored")
        if not scored:
            continue
        rounds += 1
        kept["n_excl"].append(float(payload.get("n_excluded", 0)))
        for key, field in (("p1", "p1_false_exclusion_rate"),
                           ("p2", "p2_false_exclusion_rate"),
                           ("p3", "p3_detection_rate")):
            value = scored.get(field)
            if value is not None:
                kept[key].append(float(value))
        ms = scored.get("mean_share") or {}
        for key, prof in (("share_p1", "p1_benign"), ("share_p2", "p2_noisy"),
                          ("share_p3", "p3_attacker")):
            if ms.get(prof) is not None:
                kept[key].append(float(ms[prof]))

    if not rounds:
        return None

    # How far the run actually got, and how far it was configured to go. An UNFINISHED run
    # still produces a full-looking table, because the mean is taken over whatever rounds
    # exist -- a run stopped at round 31 silently reports a 12-round average as though it
    # were the 31-round one. That cost a wrong five-seed aggregate on 19 Nov 2026, so the
    # completeness is now printed on every row rather than left to be remembered.
    last = max(int(os.path.basename(x).split("_")[1].split(".")[0]) for x in paths)
    total = None
    manifest = os.path.join(run, "manifest.json")
    if os.path.exists(manifest):
        try:
            with open(manifest, encoding="utf-8") as fh:
                cfg = (json.load(fh).get("config") or {})
            total = int(((cfg.get("federation") or {}).get("num_rounds")))
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            total = None

    mean = lambda k: float(np.mean(kept[k])) if kept[k] else float("nan")  # noqa: E731
    return {
        "run": os.path.basename(os.path.normpath(run)),
        "method": method,
        "rounds": rounds,
        "last": last,
        "total": total,
        "done": total is None or last >= total,
        "p1": mean("p1"), "p2": mean("p2"), "p3": mean("p3"),
        "n_excl": mean("n_excl"),
        # How much weight a P2 client gets relative to a P1 client. Below 1 means the
        # defense penalises honest-noisy clients without formally excluding them.
        "p2_share_ratio": (mean("share_p2") / mean("share_p1")
                           if kept["share_p1"] and mean("share_p1") > 0 else float("nan")),
        # Several defenses down-weight instead of rejecting, so a P3 that is never
        # formally excluded can still be neutralised -- or, far more often, left at full
        # strength while the honest-noisy clients absorb the penalty. Below 1 means
        # attackers carry less weight than benign clients; at or above 1 the defense is
        # not resisting the attack at all, whatever its exclusion count says.
        "p3_share_ratio": (mean("share_p3") / mean("share_p1")
                           if kept["share_p1"] and mean("share_p1") > 0 else float("nan")),
        # THE CONTRIBUTION, as one number. Catching attackers is easy if you may discard
        # half the federation; retaining honest-noisy clients is easy if you discard
        # nobody. Only the GAP between the two is a claim, and it is the gap no published
        # defense reports. A method that cannot tell P2 from P3 scores near zero here
        # however it is tuned.
        "separation": mean("p3") - mean("p2"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--from-round", type=int, default=20,
                    help="ignore earlier rounds; before this the model is undertrained")
    args = ap.parse_args()

    rows, missing = [], []
    for run in args.runs:
        if not os.path.isdir(run):
            continue
        summary = summarise(run, args.from_round)
        (rows if summary else missing).append(summary or os.path.basename(run.rstrip("/")))

    if not rows and not missing:
        print("no runs matched", file=sys.stderr)
        return 1

    if rows:
        # Sorted by separation, not by detection: a defense that catches every attacker
        # by excluding everybody is not above one that catches 90 % and keeps the honest.
        rows.sort(key=lambda r: -(r["separation"] if np.isfinite(r["separation"]) else -9))
        print()
        print(f"Exclusion by true profile, mean over rounds >= {args.from_round}")
        print()
        print(f"{'method':<14} {'P3-P2':>8} {'P3 caught':>11} {'P2 excl':>9} {'P1 excl':>9} "
              f"{'excl/rd':>9} {'P2 shr':>8} {'P3 shr':>8} {'rounds':>9}  run")
        print("-" * 124)
        pct = lambda v: "   n/a" if not np.isfinite(v) else f"{100 * v:5.1f}%"  # noqa: E731
        for r in rows:
            rat = lambda k: ("  n/a" if not np.isfinite(r[k]) else f"{r[k]:5.2f}")  # noqa: E731
            span = f"{r['last']}/{r['total']}" if r["total"] else str(r["last"])
            mark = "" if r["done"] else "  ** UNFINISHED **"
            print(f"{r['method']:<14} {pct(r['separation']):>8} {pct(r['p3']):>11} "
                  f"{pct(r['p2']):>9} {pct(r['p1']):>9} "
                  f"{r['n_excl']:9.1f} {rat('p2_share_ratio'):>8} {rat('p3_share_ratio'):>8} "
                  f"{span:>9}  {r['run']}{mark}")
        print()
        print("  P2 excl    honest-but-noisy clients discarded   <- the headline metric, lower is better")
        print("  P1 excl    benign clients discarded             lower is better")
        print("  P3 caught  adversarial clients excluded         higher is better")
        print("  P2 share   P2's mean weight / P1's mean weight  1.00 = treated equally, below = penalised")
        print("  rounds     last round reached / configured       ** UNFINISHED ** means DO NOT QUOTE")
        print()
        if any(not r["done"] for r in rows):
            print("  One or more runs are still going. Their averages cover fewer rounds than a")
            print("  finished run and WILL move. Do not aggregate them with completed seeds.")
            print()

    if missing:
        print(f"No weights_*.json ({len(missing)} runs) --- made before D-038, so only the")
        print("COUNT of rejections was recorded. Re-run to measure these:")
        for name in sorted(missing):
            print(f"  {name}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
