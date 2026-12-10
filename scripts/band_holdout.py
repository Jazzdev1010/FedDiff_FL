#!/usr/bin/env python
"""Evaluate a FIXED band on runs that were NOT used to choose it.

    python scripts/band_holdout.py --band 0.3408 --window 40 \
        --attacked results/*a10_feddiff_s3* results/*a10_feddiff_s4* \
        --control  results/*a10_control*

WHY THIS EXISTS
---------------
`robust_band.py` searches bands over the runs you hand it and reports the winner's score
on those same runs. That is a fit, not a measurement: the number it prints is the best of
~200 candidates evaluated on the data that chose them, so it is optimistic by exactly the
amount a reviewer will ask about. LFighter has no tuned threshold at all, so the asymmetry
is a real objection rather than a technicality.

The fix costs nothing but discipline: choose the band on a subset of partitions, then
report on partitions the search never saw. This script does the second half. It takes a
band as a number and does no searching whatsoever -- there is nothing here to overfit.

Same signal, same trailing window, same crossing rule (`score >= band` excludes) as the
live aggregator, imported from the same helpers robust_band uses, so a number printed here
is the number the run would produce.

Read it as: if held-out P1/P2/P3 sit near the calibration figures, the band generalises and
the paper reports the held-out row. If they collapse, the band was fitted to the partitions
and the honest move is to report mean +- std over seeds instead of one operating point.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.robust_band import clean_scores, scored  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--band", type=float, required=True,
                        help="the band CHOSEN ELSEWHERE; nothing here searches")
    parser.add_argument("--attacked", nargs="+", required=True)
    parser.add_argument("--control", nargs="+", default=[])
    parser.add_argument("--signal", default="cluster_margin")
    parser.add_argument("--window", type=int, default=40)
    parser.add_argument("--from-round", type=int, default=20)
    parser.add_argument("--min-observations", type=int, default=5)
    parser.add_argument("--normalise", default="raw")
    args = parser.parse_args()

    print(f"\nband {args.band:.4f}  (fixed)   signal {args.signal}   K={args.window}"
          f"   rounds >= {args.from_round}")
    header = f"{'run':<42} {'P1 excl':>9} {'P2 excl':>9} {'P3 caught':>10}"
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    p1s, p2s, p3s = [], [], []
    for run in args.attacked:
        run = run.rstrip("/\\")
        got = scored(run, args.signal, args.window, args.from_round,
                     args.min_observations, args.normalise)
        if got is None or got[2].size == 0:
            print(f"{os.path.basename(run)[:42]:<42}   no attackers or no logged signal")
            continue
        p1 = float((got[0] >= args.band).mean())
        p2 = float((got[1] >= args.band).mean()) if got[1].size else float("nan")
        p3 = float((got[2] >= args.band).mean())
        p1s.append(p1); p2s.append(p2); p3s.append(p3)
        print(f"{os.path.basename(run)[:42]:<42} {100 * p1:8.2f}% {100 * p2:8.2f}% "
              f"{100 * p3:9.2f}%")

    for run in args.control:
        run = run.rstrip("/\\")
        got = clean_scores(run, args.signal, args.window, args.from_round,
                           args.min_observations, args.normalise)
        if got is None or got.size == 0:
            continue
        fp = float((got >= args.band).mean())
        print(f"{('[control] ' + os.path.basename(run))[:42]:<42} {100 * fp:8.2f}% "
              f"{'-':>9} {'-':>10}   <- every crossing is a false alarm")

    if p1s:
        print("-" * len(header))
        print(f"{'HELD-OUT mean':<42} {100 * np.mean(p1s):8.2f}% "
              f"{100 * np.nanmean(p2s):8.2f}% {100 * np.mean(p3s):9.2f}%")
        print(f"{'HELD-OUT worst':<42} {100 * np.max(p1s):8.2f}% "
              f"{100 * np.nanmax(p2s):8.2f}% {100 * np.min(p3s):9.2f}%")
    print()


if __name__ == "__main__":
    main()
