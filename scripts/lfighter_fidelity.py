#!/usr/bin/env python
"""Two questions answered from dumped updates, with no GPU time.

    python scripts/lfighter_fidelity.py --attacked results/*a10_feddiff_s* \
                                        --control results/*a10_control*

QUESTION 1 - DOES THE D-034 CORRECTION INVALIDATE THE LFIGHTER NUMBERS?

`lfighter_weights` was corrected on 18 Nov 2026 against the official implementation
(github.com/najeebjebreel/LFighter, src/aggregation.py, class `LFD`). Three things were
wrong: the malicious cluster was chosen by a hard minority assumption instead of the
published dissimilarity score, the bias column sat inside the clustering features, and the
class ranking was an L1 sum instead of L2-norm-plus-bias.

Every LFighter number in the paper was produced by the old code. The decision is a pure
function of the dumped output-layer blocks, so both rules can be replayed over every dumped
round and compared exactly. If they agree, the measured numbers stand and the corrected
code ships with a note. If they disagree, those runs are void and have to be repeated.

There is a specific reason to expect agreement. The official score is

    ds_c = (n_c / m) * (1 - mean_i min_j cos(x_i, x_j))

and `cosine_similarity(g) - np.eye(n)` leaves a ZERO on the diagonal that the official
`min` includes. Whenever every within-cluster cosine is positive, `mincs` is identically 0,
the score collapses to `n_c / m`, and "reject the lower score" IS "reject the minority".
The old rule was the degenerate case of the real one. How often the federation is actually
in that case is an empirical question, which is what this measures.

QUESTION 2 - WOULD A SCALE-FREE RULE CLOSE FEDDIFF'S DETECTION GAP?

Measured at alpha = 1.0 over three seeds: LFighter catches 98.9 % of attackers, FedDiff
92.0 %. The tempting reading is that a binary decision beats a ternary one. It does not.

LFighter never compares a number to a constant. It clusters each round and rejects relative
to that round's own geometry, so its operating point cannot drift. FedDiff collapses the
same geometry to `cluster_margin` and compares it to 0.3386 - a constant fitted to a single
partition at alpha = 0.5. `robust_band.py` measured detection falling 87 % -> 56 % across
0.19 of band, which is the signature of a shifting SCALE, not a collapsing separation;
within any one seed the populations separate cleanly.

So the candidate fix keeps the ternary profiler and replaces the band:

    in_rejected_i(t) = (label_i(t) == malicious_cluster(t))    scale-free, per round
    authority_i(t)   = mean(in_rejected_i over the last K rounds) >= fraction

The threshold is a FRACTION OF ROUNDS. It is dimensionless, so it cannot drift between
partitions the way an absolute margin does, and it keeps what the band was for: a client
that lands in the suspicious cluster occasionally is not excluded, one that lives there is.

`persistence_sweep.py` already tested this shape and failed - but it used `margin > 0` as
the assignment, which encodes the OLD minority rule, and it required worst-case P1 under
2 %, a cap `robust_band.py` has since shown to be unreachable by any thresholding of this
channel. This file uses the corrected scale-free assignment and reports the whole frontier
instead of a pass/fail against one cap.

HOW TO READ SECTION 2

Worst case across seeds, not mean. A rule averaging 2 % P1 that hits 15 % on one partition
in five is a 15 % rule that got lucky, and a reviewer running the code on another seed will
find the 15 %. The reference line to beat is LFighter at alpha = 1.0: 13.2 % P1, 98.9 % P3,
and 45.9 % P1 on an attack-free federation.

Reads dumped `updates/round_*/output_blocks.npz` only. Ground truth is used to label the
rows, never to make a decision. Nothing in the live path is touched by this file.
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

from feddiff.federated.similarity import lfighter_partition  # noqa: E402

PROFILES = ("p1_benign", "p2_noisy", "p3_attacker")


# --- loading ---------------------------------------------------------------


def block_paths(run: str, from_round: int) -> list[str]:
    paths = sorted(glob.glob(os.path.join(run, "updates", "round_*", "output_blocks.npz")))
    return [p for p in paths if round_of(p) >= from_round]


def round_of(path: str) -> int:
    return int(os.path.basename(os.path.dirname(path)).split("_")[-1])


def load_profiles(run: str) -> dict[int, str]:
    path = os.path.join(run, "client_registry.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {int(c["client_id"]): str(c["profile"]) for c in payload["clients"]}


def replay(run: str, from_round: int, seed_base: int | None, has_bias: bool = True,
           rule_a: str = "official", rule_b: str = "minority") -> list[dict]:
    """One entry per dumped round: client ids, and the rejected set under each rule.

    `seed_base` reproduces the live per-round k-means seeding (`cfg.seed * 1000 + round`)
    so the clustering is byte-identical to what the run actually did. Without it the
    clustering is re-seeded here, which `kmeans_stability.py` showed moves 0.40 % of
    decisions -- small, but there is no reason to add it.
    """
    out: list[dict] = []
    for path in block_paths(run, from_round):
        rnd = round_of(path)
        with np.load(path) as data:
            ids = np.asarray(data["client_ids"], dtype=np.int64)
            blocks = np.asarray(data["blocks"], dtype=np.float64)
        seed = (seed_base * 1000 + rnd) if seed_base is not None else 0
        out.append({
            "round": rnd,
            "ids": ids,
            "a": _rejected_mask(
                lfighter_partition(blocks, seed=seed, rule=rule_a, has_bias=has_bias)),
            "b": _rejected_mask(
                lfighter_partition(blocks, seed=seed, rule=rule_b, has_bias=has_bias)),
        })
    return out


def _rejected_mask(partition) -> np.ndarray:
    labels, malicious, _ = partition
    if malicious < 0:
        return np.zeros(len(labels), dtype=bool)
    return labels == malicious


def seed_of(run: str) -> int | None:
    path = os.path.join(run, "manifest.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return int((json.load(handle).get("config") or {}).get("seed"))
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


# --- section 1: does the correction change anything? -----------------------


def rates_by_profile(rounds: list[dict], profiles: dict[int, str], key: str) -> dict[str, float]:
    """Mean per-round rejection rate within each true profile."""
    hits: dict[str, list[float]] = {p: [] for p in PROFILES}
    for entry in rounds:
        for cid, rejected in zip(entry["ids"].tolist(), entry[key].tolist()):
            profile = profiles.get(int(cid))
            if profile in hits:
                hits[profile].append(float(rejected))
    return {p: (float(np.mean(v)) if v else float("nan")) for p, v in hits.items()}


def section_one(runs: list[str], from_round: int, honour_seed: bool,
                has_bias: bool = True, rule_a: str = "official",
                rule_b: str = "minority") -> None:
    header = (f"{'run':<26} {'rule':<12} {'P1 excl':>9} {'P2 excl':>9} "
              f"{'P3 caught':>10} {'changed':>9}")
    print(f"\n{'=' * len(header)}")
    print("SECTION 1   does the D-034 correction invalidate the measured LFighter numbers?")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    total_changed, total_decisions = 0, 0
    for run in runs:
        run = run.rstrip("/\\")
        name = os.path.basename(run)
        profiles = load_profiles(run)
        if not profiles:
            print(f"{name:<26} no client_registry.json; skipped")
            continue
        rounds = replay(run, from_round, seed_of(run) if honour_seed else None,
                            has_bias, rule_a, rule_b)
        if not rounds:
            print(f"{name:<26} no dumped output_blocks.npz at or after round {from_round}")
            continue

        changed = sum(int((e["a"] != e["b"]).sum()) for e in rounds)
        decisions = sum(len(e["ids"]) for e in rounds)
        total_changed += changed
        total_decisions += decisions

        for key, label in (("b", rule_b), ("a", rule_a)):
            r = rates_by_profile(rounds, profiles, key)
            tail = f"{100 * changed / max(decisions, 1):8.2f}%" if key == "a" else " " * 9
            print(f"{name if key == 'b' else '':<26} {label:<12} "
                  f"{100 * r['p1_benign']:8.2f}% {100 * r['p2_noisy']:8.2f}% "
                  f"{100 * r['p3_attacker']:9.2f}% {tail}")
        print("-" * len(header))

    if total_decisions:
        pct = 100 * total_changed / total_decisions
        print(f"\n  {total_changed} of {total_decisions} client-round decisions change "
              f"({pct:.3f}%)")
        if total_changed == 0:
            print("  The two rules are identical on this data: every round sat in the")
            print("  degenerate case where the official score reduces to n/m. The measured")
            print("  LFighter numbers STAND, and the corrected code ships as a fidelity fix.")
        elif pct < 0.5:
            print("  Materially identical. State the correction and the disagreement rate in")
            print("  the paper; re-running the baselines would not move a reported digit.")
        else:
            print("  NOT identical. Every LFighter number was produced by the old rule and")
            print("  has to be measured again with the corrected code before publication.")


# --- section 2: would a scale-free authority close the detection gap? ------


def persistence(rounds: list[dict], window: int, min_observations: int = 5
                ) -> list[tuple[int, float]]:
    """(client_id, fraction of the last `window` rounds spent in the rejected cluster)."""
    history: dict[int, deque] = defaultdict(lambda: deque(maxlen=max(1, window)))
    out: list[tuple[int, float]] = []
    for entry in rounds:
        for cid, rejected in zip(entry["ids"].tolist(), entry["a"].tolist()):
            history[int(cid)].append(1.0 if rejected else 0.0)
            if len(history[int(cid)]) >= min(window, min_observations):
                out.append((int(cid), float(np.mean(history[int(cid)]))))
    return out


def grouped(rates: list[tuple[int, float]], profiles: dict[int, str]) -> dict[str, np.ndarray]:
    bins: dict[str, list[float]] = {p: [] for p in PROFILES}
    for cid, value in rates:
        profile = profiles.get(cid)
        if profile in bins:
            bins[profile].append(value)
    return {p: np.array(v, dtype=np.float64) for p, v in bins.items()}


def section_two(attacked: list[str], control: list[str], from_round: int,
                windows: list[int], honour_seed: bool, has_bias: bool = True,
                rule_a: str = "official") -> None:
    print(f"\n\n{'=' * 78}")
    print("SECTION 2   a scale-free authority: exclude on PERSISTENCE in the rejected")
    print("            cluster, not on an absolute margin")
    print("=" * 78)

    for window in windows:
        seeds: dict[str, dict[str, np.ndarray]] = {}
        for run in attacked:
            run = run.rstrip("/\\")
            profiles = load_profiles(run)
            rounds = replay(run, from_round, seed_of(run) if honour_seed else None,
                            has_bias, rule_a, rule_a)
            if not rounds or not profiles:
                continue
            groups = grouped(persistence(rounds, window), profiles)
            if groups["p3_attacker"].size:
                seeds[os.path.basename(run)] = groups

        cleans: list[np.ndarray] = []
        for run in control:
            run = run.rstrip("/\\")
            rounds = replay(run, from_round, seed_of(run) if honour_seed else None,
                            has_bias, rule_a, rule_a)
            if not rounds:
                continue
            values = np.array([v for _, v in persistence(rounds, window)])
            if values.size:
                cleans.append(values)

        if not seeds:
            print(f"\nK = {window}: no attacked run with dumped blocks")
            continue

        header = (f"{'fraction':>9} {'P1 mean':>9} {'P1 WORST':>9} {'P2 WORST':>9} "
                  f"{'P3 mean':>9} {'P3 worst':>9} {'clean FP':>9}")
        print(f"\n{'-' * len(header)}")
        print(f"K = {window}    {len(seeds)} attacked seed(s), {len(cleans)} control(s)")
        print(f"{'-' * len(header)}")
        print(header)
        print("-" * len(header))

        for fraction in np.round(np.arange(0.1, 1.001, 0.1), 3):
            p1 = np.array([float((g["p1_benign"] >= fraction).mean())
                           if g["p1_benign"].size else np.nan for g in seeds.values()])
            p2 = np.array([float((g["p2_noisy"] >= fraction).mean())
                           if g["p2_noisy"].size else np.nan for g in seeds.values()])
            p3 = np.array([float((g["p3_attacker"] >= fraction).mean())
                           for g in seeds.values()])
            clean = ([float((c >= fraction).mean()) for c in cleans] or [float("nan")])
            print(f"{fraction:9.2f} {100 * np.nanmean(p1):8.2f}% {100 * np.nanmax(p1):8.2f}% "
                  f"{100 * np.nanmax(p2):8.2f}% {100 * p3.mean():8.2f}% "
                  f"{100 * p3.min():8.2f}% {100 * np.nanmax(clean):8.2f}%")

    print(f"\n{'=' * 78}")
    print("REFERENCE, alpha = 1.0, three seeds, measured")
    print("  LFighter   P1 13.2 %   P2 0.13 %   P3 98.9 %   clean-federation P1 45.9 %")
    print("  FedDiff    P1  5.8 %   P2 0.00 %   P3 92.0 %   clean-federation P1  0.58 %")
    print()
    print("  A (K, fraction) with P3 worst above ~95 % and P1 worst at or below ~5.8 % is")
    print("  the result: it keeps everything FedDiff already wins and takes detection too.")
    print("  If clean FP climbs toward LFighter's 45.9 %, the rule has become LFighter and")
    print("  the ternary profiler is carrying nothing -- reject it however good P3 looks.")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--attacked", nargs="+", required=True)
    parser.add_argument("--control", nargs="*", default=[])
    parser.add_argument("--from-round", type=int, default=20)
    parser.add_argument("--windows", default="1,3,5,10")
    parser.add_argument("--section", default="both", choices=("1", "2", "both"))
    parser.add_argument("--reseed", action="store_true",
                        help="ignore each run's own seed when re-clustering "
                             "(default: reproduce the live per-round seeding exactly)")
    parser.add_argument("--no-bias", action="store_true",
                        help="the dumped blocks carry no bias column, i.e. the model's "
                             "output layer has no bias. ResNet-18's fc does, so the "
                             "default is correct for every run in this project.")
    parser.add_argument("--rule-a", default="official",
                        choices=("official", "paper", "minority"),
                        help="first rule; also the assignment section 2 uses")
    parser.add_argument("--rule-b", default="minority",
                        choices=("official", "paper", "minority"),
                        help="second rule, compared against --rule-a in section 1")
    args = parser.parse_args()

    windows = [int(w) for w in args.windows.split(",") if w.strip()]
    has_bias = not args.no_bias
    if args.section in ("1", "both"):
        section_one(args.attacked + args.control, args.from_round, not args.reseed,
                    has_bias, args.rule_a, args.rule_b)
    if args.section in ("2", "both"):
        section_two(args.attacked, args.control, args.from_round, windows,
                    not args.reseed, has_bias, args.rule_a)


if __name__ == "__main__":
    main()
