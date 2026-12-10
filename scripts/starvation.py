#!/usr/bin/env python
"""Does LFighter exclude the clients holding the most data on the classes it picks?

    python scripts/starvation.py results/*a10_lfighter_control*
    python scripts/starvation.py results/*a10_lfighter_control* results/*a10_feddiff_control*

THE CLAIM THIS TESTS
--------------------
Measured on an attack-free federation at alpha = 1.0 (`a10_lfighter_control`, 50 rounds):

    source-class recall   0.4512 undefended  ->  0.0011 under LFighter
    dog -> cat rate       0.2119 undefended  ->  0.6487 under LFighter

which is indistinguishable from what the actual attack does to an undefended federation
(0.0008 and 0.6459). A defense reproducing the damage of the attack it prevents is worth a
paragraph -- but only with a MECHANISM, and the proposed one is this:

    1. `most_moved_classes` ranks classes by gradient magnitude. With no attack nothing is
       being pushed, so the ranking reflects which classes the model is most WRONG about --
       on CIFAR-10, reliably the confusable animals. The defense selects dog/cat for the
       same reason an attacker would.
    2. In that two-row space, what separates clients is how much data they hold on those
       classes. Under a Dirichlet partition a minority hold most of it, and they all push
       those rows the same way because they are all learning the same thing.
    3. The score `(n/m) * (1 - mean min cos)` rejects the SMALLER and TIGHTER cluster. The
       data-rich clients are fewer and mutually aligned, so both terms push them down.
       Their shared learning signal is read as coordination.
    4. Their updates are discarded, so those classes learn less, so next round the model is
       more wrong about them, so they move more and are selected again -- with the same
       clients rejected again. A positive feedback loop that starves the class of exactly
       the data that would teach it.

WHAT WOULD FALSIFY IT
---------------------
Any of these kills the story, and the script prints them either way:

    * excluded clients hold the SAME or LESS data on the selected pair than retained ones
    * the rank correlation between exclusion rate and pair share is near zero or negative
    * the selected pair wanders at random rather than locking onto a few classes
    * exclusions are spread evenly over clients rather than concentrated on a persistent few

If the numbers come back flat, the observed damage is real but this explanation is not, and
the paper reports the measurement without the mechanism. That is a worse paper, not a
reason to adjust the test.

HOW IT WORKS
------------
The selected pair is recomputed per round from the dumped `output_blocks.npz` with
`_lfighter_most_moved`, which is deterministic given the blocks, so it reproduces exactly
what the live run chose. Exclusions are read from `signals/weights_*.json`, which records
the decision the run actually made -- not a reconstruction of it. Per-client class counts
come from `client_registry.json`.

Ground truth is used only to label rows. Nothing here is available to an aggregator, and no
fix derived from it may use the registry either. Reads finished runs; touches nothing.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feddiff.federated.similarity import _lfighter_most_moved  # noqa: E402

PROFILES = ("p1_benign", "p2_noisy", "p3_attacker")


# --- loading ----------------------------------------------------------------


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


def round_of(path: str) -> int:
    return int(os.path.basename(os.path.dirname(path)).split("_")[-1])


def exclusions(run: str) -> dict[int, dict[int, bool]]:
    """round -> {client_id: was this client excluded}, as the run actually decided."""
    out: dict[int, dict[int, bool]] = {}
    for path in sorted(glob.glob(os.path.join(run, "signals", "weights_*.json"))):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        rnd = int(payload.get("round", 0))
        out[rnd] = {int(c["client_id"]): bool(c["excluded"]) for c in payload["clients"]}
    return out


def selected_pairs(run: str, from_round: int, has_bias: bool = True) -> dict[int, tuple[int, int]]:
    """round -> the two classes the defense keyed on that round.

    Recomputed from the dump rather than read from a log, because `_lfighter_most_moved` is
    deterministic given the blocks: this IS what the live run selected, not an estimate.
    """
    out: dict[int, tuple[int, int]] = {}
    for path in sorted(glob.glob(os.path.join(run, "updates", "round_*", "output_blocks.npz"))):
        rnd = round_of(path)
        if rnd < from_round:
            continue
        with np.load(path) as data:
            blocks = np.asarray(data["blocks"], dtype=np.float64)
        out[rnd] = _lfighter_most_moved(blocks, has_bias)
    return out


# --- statistics -------------------------------------------------------------


def pair_share(counts: dict[int, int], a: int, b: int) -> float:
    """Fraction of this client's data lying in the two selected classes."""
    total = sum(counts.values())
    if total == 0:
        return float("nan")
    return (counts.get(a, 0) + counts.get(b, 0)) / total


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


def gini(values: np.ndarray) -> float:
    """Concentration of exclusions over clients. 0 = everyone equally, 1 = all on one.

    The feedback-loop claim needs exclusions landing on the SAME clients round after round.
    A defense rejecting 39 % of clients uniformly at random would starve nobody in
    particular; one rejecting the same 39 clients every round starves exactly them.
    """
    v = np.sort(np.asarray(values, dtype=np.float64))
    n = len(v)
    if n == 0 or v.sum() <= 0:
        return float("nan")
    index = np.arange(1, n + 1)
    return float((2 * (index * v).sum()) / (n * v.sum()) - (n + 1) / n)


# --- report -----------------------------------------------------------------


def analyse(run: str, from_round: int, has_bias: bool) -> None:
    name = os.path.basename(run.rstrip("/\\"))
    try:
        profiles, counts = load_registry(run)
    except (OSError, KeyError, json.JSONDecodeError) as error:
        print(f"\n{name}: no usable client_registry.json ({error})")
        return

    pairs = selected_pairs(run, from_round, has_bias)
    excluded = exclusions(run)
    rounds = sorted(set(pairs) & set(excluded))
    if not rounds:
        print(f"\n{name}: no round has BOTH a dump and a weights file at or after "
              f"round {from_round}  (was dump.output_layer on?)")
        return

    header = f"{name}   rounds {rounds[0]}-{rounds[-1]}   n={len(rounds)}"
    print(f"\n{'=' * len(header)}")
    print(header)
    print("=" * len(header))

    # 1. which classes does the defense key on?
    chosen = Counter()
    for rnd in rounds:
        chosen.update(pairs[rnd])
    total_slots = 2 * len(rounds)
    print("\n  CLASSES SELECTED  (which rows the defense clustered on)")
    for cls, hits in chosen.most_common(5):
        print(f"    class {cls:<3} {hits:4d} / {total_slots}  ({100 * hits / total_slots:5.1f}% of slots)")
    top_two = [c for c, _ in chosen.most_common(2)]
    lock_in = sum(chosen[c] for c in top_two) / total_slots
    print(f"    the top two classes take {100 * lock_in:.1f}% of all selections")

    # 2. do the excluded hold more of the selected pair's data?
    share_excluded, share_retained = [], []
    per_client_excl: dict[int, list[float]] = defaultdict(list)
    for rnd in rounds:
        a, b = pairs[rnd]
        for cid, was_excluded in excluded[rnd].items():
            share = pair_share(counts.get(cid, {}), a, b)
            if not np.isfinite(share):
                continue
            (share_excluded if was_excluded else share_retained).append(share)
            per_client_excl[cid].append(1.0 if was_excluded else 0.0)

    print("\n  DATA ON THE SELECTED PAIR  (share of each client's own samples)")
    if share_excluded and share_retained:
        me, mr = float(np.mean(share_excluded)), float(np.mean(share_retained))
        print(f"    EXCLUDED client-rounds   {100 * me:6.2f}%   (n={len(share_excluded)})")
        print(f"    retained client-rounds   {100 * mr:6.2f}%   (n={len(share_retained)})")
        verdict = ("MORE  -> consistent with starvation" if me > mr
                   else "LESS or equal  -> starvation NOT supported")
        print(f"    excluded clients hold {verdict}")
        if mr > 0:
            print(f"    ratio {me / mr:.2f}x")
    else:
        print("    one side is empty; nothing excluded, or nothing retained")

    # 3. rank correlation over clients
    cids = sorted(per_client_excl)
    rate = np.array([float(np.mean(per_client_excl[c])) for c in cids])
    mean_share = np.array([
        float(np.nanmean([pair_share(counts.get(c, {}), *pairs[r]) for r in rounds]))
        for c in cids
    ])
    rho = spearman(rate, mean_share)
    print(f"\n  RANK CORRELATION  exclusion rate vs pair-data share:  {rho:+.3f}")
    print("    positive = data-rich clients are excluded more (the starvation mechanism)")

    # 4. is it the same clients every round?
    print(f"\n  CONCENTRATION  (does it hit the SAME clients repeatedly?)")
    print(f"    mean exclusion rate      {100 * rate.mean():6.2f}%")
    print(f"    never excluded           {int((rate == 0).sum())} of {len(cids)} clients")
    print(f"    excluded in >=90% rounds {int((rate >= 0.9).sum())} of {len(cids)} clients")
    print(f"    Gini over clients        {gini(rate):.3f}"
          "   (0 = spread evenly, 1 = always the same clients)")

    # 5. by true profile, for context only
    print("\n  BY TRUE PROFILE  (labelling only; no decision uses this)")
    for profile in PROFILES:
        rates = [float(np.mean(per_client_excl[c])) for c in cids
                 if profiles.get(c) == profile]
        if rates:
            print(f"    {profile:<14} excluded {100 * float(np.mean(rates)):6.2f}% of rounds"
                  f"   (n={len(rates)})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--from-round", type=int, default=20,
                        help="ignore warm-up and early rounds")
    parser.add_argument("--no-bias", action="store_true",
                        help="the dumped blocks carry no bias column")
    args = parser.parse_args()

    for run in args.runs:
        analyse(run.rstrip("/\\"), args.from_round, not args.no_bias)

    print(f"\n{'=' * 78}")
    print("READING IT")
    print("  The mechanism is supported only if ALL FOUR hold:")
    print("    * excluded client-rounds hold MORE data on the selected pair")
    print("    * the rank correlation is clearly positive")
    print("    * the top two classes dominate the selections (lock-in, not wandering)")
    print("    * the Gini is high -- the same clients, not a different 39% each round")
    print()
    print("  Run FedDiff's own control through this too. If FedDiff shows a flat")
    print("  correlation and a low exclusion rate on the same federation, that is the")
    print("  contrast the paper needs: same data, same partition, one defense starves")
    print("  the class and the other does not.")
    print()


if __name__ == "__main__":
    main()
