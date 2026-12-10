#!/usr/bin/env python
"""Is the seed variance the clustering, or the data partition?

    python scripts/kmeans_stability.py results/<run>
    python scripts/kmeans_stability.py results/<run> --seeds 20 --n-init 1,10,50

THE QUESTION
------------
P1 false exclusion measured 0.3 %, 15.0 % and 5.0 % over three seeds of an otherwise
identical configuration. Within each run the exclusions are stable — seed 1's 15.0 % is
six specific clients excluded in nearly every round, and 34 never excluded — but **no
client is excluded in more than one run**: Jaccard overlap 0.00 for all three pairs.

Data sparsity does not explain it. `persistent_p1.py` found the pooled rank correlation
between exclusion rate and a client's share of the attacked classes to be +0.051, and in
one seed the excluded clients held *more* attacked-class data than the rest.

So something else decides who crosses the band, and `cfg.seed` drives two things at once:

    the Dirichlet partition      which clients hold which data
    the k-means initialisation   where the k=2 split lands on that data

These have different fixes, so they have to be separated.

THE TEST
--------
Hold the data **completely fixed** — one round's dumped `output_blocks.npz`, the same
clients, the same updates — and vary only the k-means seed. `most_moved_classes` is
deterministic given the blocks, so the pair of classes never changes; the only thing
moving is where k-means starts.

    margins move a lot   -> clustering instability.  Raising `n_init` should shrink it,
                            which is a config change and costs no GPU time.
    margins barely move  -> the partition decides.  No number of restarts helps; the
                            paper reports mean +- std over seeds and states it as a
                            property of the method.

The decisive number is the **flip rate**: the fraction of clients whose band decision —
excluded or retained — changes when only the k-means seed changes. If that is near zero
while the live runs differ by 15 percentage points, the clustering is exonerated.

Reads dumped updates only. No ground truth is needed and none is used, except to label
the rows in the by-profile breakdown.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feddiff.federated.similarity import cluster_margin, most_moved_classes  # noqa: E402

PROFILES = ("p1_benign", "p2_noisy", "p3_attacker")


def block_paths(run: str) -> list[str]:
    return sorted(glob.glob(os.path.join(run, "updates", "round_*", "output_blocks.npz")))


def load_round(path: str) -> tuple[int, np.ndarray, np.ndarray]:
    rnd = int(os.path.basename(os.path.dirname(path)).split("_")[-1])
    with np.load(path) as data:
        return (rnd,
                np.asarray(data["client_ids"], dtype=np.int64),
                np.asarray(data["blocks"], dtype=np.float64))


def load_profiles(run: str) -> dict[int, str]:
    path = os.path.join(run, "client_registry.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {int(c["client_id"]): str(c["profile"]) for c in payload["clients"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run")
    parser.add_argument("--seeds", type=int, default=20,
                        help="how many k-means seeds to try per round")
    parser.add_argument("--n-init", default="1,10,50",
                        help="restart counts to compare; 10 is what the code ships")
    parser.add_argument("--rounds", type=int, default=5,
                        help="how many dumped rounds to sample, evenly spaced")
    parser.add_argument("--from-round", type=int, default=20)
    parser.add_argument("--band", type=float, default=0.3386)
    args = parser.parse_args()

    run = args.run.rstrip("/\\")
    inits = [int(x) for x in args.n_init.split(",") if x.strip()]
    paths = [p for p in block_paths(run)
             if int(os.path.basename(os.path.dirname(p)).split("_")[-1]) >= args.from_round]
    if not paths:
        raise SystemExit(f"no dumped output_blocks.npz at or after round {args.from_round} "
                         f"in {run}  (was dump.output_layer on?)")
    step = max(1, len(paths) // args.rounds)
    paths = paths[::step][:args.rounds]
    profiles = load_profiles(run)

    print(f"\nrun        {os.path.basename(run)}")
    print(f"rounds     {[int(os.path.basename(os.path.dirname(p)).split('_')[-1]) for p in paths]}")
    print(f"k-means    {args.seeds} seeds x n_init {inits}")
    print(f"band       {args.band}")

    for n_init in inits:
        per_round_spread, per_round_flip = [], []
        by_profile: dict[str, list[float]] = {p: [] for p in PROFILES}

        for path in paths:
            rnd, ids, blocks = load_round(path)
            pair = most_moved_classes(blocks)
            table = np.vstack([
                cluster_margin(blocks, n_init=n_init, seed=s)[0]
                for s in range(args.seeds)
            ])                                        # [seeds, clients]
            if not np.isfinite(table).any():
                continue

            # The pair must not move; if it does, this test is measuring two things.
            assert pair == most_moved_classes(blocks), "most_moved_classes is not deterministic"

            with np.errstate(invalid="ignore"):
                spread = np.nanstd(table, axis=0)      # per client, across seeds
                decisions = table >= args.band
                # fraction of clients whose decision is not unanimous across seeds
                flip = np.mean((decisions.sum(axis=0) % args.seeds) != 0)

            per_round_spread.append(float(np.nanmean(spread)))
            per_round_flip.append(float(flip))
            for i, cid in enumerate(ids.tolist()):
                profile = profiles.get(int(cid))
                if profile in by_profile and np.isfinite(spread[i]):
                    by_profile[profile].append(float(spread[i]))

        if not per_round_spread:
            print(f"\n  n_init {n_init}: every round degenerate; nothing to report")
            continue

        print(f"\n{'=' * 64}")
        print(f"n_init = {n_init}")
        print(f"  mean margin std across k-means seeds   {np.mean(per_round_spread):.4f}")
        print(f"  clients whose BAND DECISION flips      "
              f"{100 * np.mean(per_round_flip):.2f}%")
        for profile in PROFILES:
            values = by_profile[profile]
            if values:
                print(f"    {profile:<14} margin std {np.mean(values):.4f}")

    print(f"\n{'=' * 64}")
    print("READING IT")
    print("  flip rate near 0%   -> k-means is stable on fixed data. The 0.3/15.0/5.0")
    print("                         spread across runs comes from the PARTITION, and no")
    print("                         n_init fixes it. Report mean +- std over seeds.")
    print("  flip rate several % -> the clustering is unstable. Raising n_init in")
    print("                         similarity.cluster_margin should shrink both the")
    print("                         flip rate here and the variance across runs.")
    print("  std falling with n_init tells you whether more restarts would help at all.\n")


if __name__ == "__main__":
    main()
