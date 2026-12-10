#!/usr/bin/env python
"""D-051. Does reading more than two output-layer classes recover the missed pairs?

    python scripts/multipair_margin.py \
        --attacked results/*a10_mf3_feddiff_s0 \
        --control  results/*a10_control \
        --classes 2 4 6 8 10

WHY THIS EXISTS
---------------
Under the three-pair attack, measured live over 50 rounds:

    LFighter   40.6 % of attackers caught,  0.6 % P2 excluded,  14.7 % P1 excluded
    FedDiff    31.0 % of attackers caught,  0.0 % P2 excluded,  10.2 % P1 excluded

Twenty attackers split across three pairs is 7 / 7 / 6, so one pair is 30-35 %. Both
methods are catching approximately ONE PAIR and are blind to the other two.

The cause is not the threshold. `scripts/gap_rule.py` replayed the same run at min-gap
0.00 through 0.08: the rule fired 100.0 % of rounds at every setting and detection was
identical at 30.97 % throughout. A rule that never abstains and still finds 31 % is not
being held back by where it cuts.

The cause is the projection. `similarity.cluster_margin` built its features from the two
most-moved classes -- LFighter's selection, inherited verbatim (arXiv:2207.01982 Sec 5.2:
"the TWO neurons with the highest gradient magnitudes"). With pairs (5,3), (9,1) and
(4,7), six rows carry attack signal and two are read.

WHAT IS COMPARED
----------------
Each row of the table is the SAME pipeline -- trailing mean over `--window` rounds, then
the per-round gap rule (D-049) -- fed by a different projection:

    concat / 2    the shipped signal, and LFighter's. Baseline row.
    max / K       one k = 2 split per class over the top K moved classes, each client
                  scored by its most incriminating class.

`cluster_margin` is imported from the live module, not reimplemented. D-041 was caused by
a replay that recomputed a signal slightly differently from the aggregator; importing the
function is how that is prevented rather than promised.

THE KILL CRITERION, STATED BEFORE THE NUMBERS
---------------------------------------------
A maximum over K classes is the maximum of K draws, so benign scores rise with K whether
or not any attack is present. Contribution 4 -- ZERO exclusions on an attack-free
federation, against LFighter's 39 per round -- is what that breaks first, and it is worth
more than any multi-pair detection number.

    SHIP a K only if   clean-control exclusion stays at 0.00 %
                 and   P2 excluded stays at 0.00 %
                 and   P3 caught beats the concat/2 baseline by a real margin

A row that lifts detection while the control column leaves zero has bought multi-pair
detection with the contribution that makes this paper worth submitting. Report it as a
measured negative and keep the default at concat/2.

Reads only `updates/` and `client_registry.json`. Runs nothing, writes nothing, touches
no GPU. To revoke it, delete this file.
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

from feddiff.federated.similarity import (  # noqa: E402
    cluster_margin, pair_margins, top_moved_classes)
from feddiff.updates import available_rounds, load_round_blocks  # noqa: E402

PROFILES = ("p1_benign", "p2_noisy", "p3_attacker")


def read_truth(run: str) -> dict[int, str]:
    """client id -> true profile. Diagnostic only; never reaches a decision."""
    with open(os.path.join(run, "client_registry.json"), encoding="utf-8") as handle:
        payload = json.load(handle)
    entries = payload["clients"] if isinstance(payload, dict) and "clients" in payload else payload
    out: dict[int, str] = {}
    if isinstance(entries, dict):
        for key, value in entries.items():
            profile = value.get("profile") if isinstance(value, dict) else value
            out[int(key)] = str(profile)
    else:
        for entry in entries:
            out[int(entry["client_id"])] = str(entry["profile"])
    return out


def margins_by_round(
    run: str,
    margin_classes: int,
    margin_aggregate: str,
    seed: int,
    max_k: int = 4,
) -> dict[int, dict[int, float]]:
    """round -> {client: raw margin}, recomputed from the dumped output blocks."""
    out: dict[int, dict[int, float]] = {}
    for rnd in available_rounds(run):
        try:
            client_ids, blocks = load_round_blocks(run, rnd)
        except (OSError, KeyError, ValueError):
            continue
        margins, _ = cluster_margin(
            blocks,
            seed=seed,
            margin_classes=margin_classes,
            margin_aggregate=margin_aggregate,
            margin_max_k=max_k,
        )
        out[rnd] = {
            int(cid): float(margins[i])
            for i, cid in enumerate(client_ids)
            if i < len(margins) and np.isfinite(margins[i])
        }
    return out



def perpair_trailing(
    run: str,
    margin_classes: int,
    seed: int,
    window: int,
    from_round: int,
    min_obs: int,
) -> dict[int, dict[int, float]]:
    """D-055. Average per (client, PAIR) first, then take the max. Order matters.

    The shipped pipeline collapses each client to one scalar per round -- the max over
    pairs -- and only then averages over rounds. That discards WHICH pair incriminated
    the client, and the discarded axis is the attacker's one unavoidable tell: they flip
    the same pair in all fifty rounds, while a benign client is flagged by a different
    arbitrary pair each time. Max-then-average lets that benign client's unrelated spikes
    accumulate exactly like an attacker's consistent one.

    Averaging first keeps each pair's history separate, so only a pair that fires
    CONSISTENTLY for a given client builds a high trailing mean. Taking the max afterwards
    then asks the right question: is there some pair this client has been suspicious on,
    round after round?

    History is keyed by the (source, target) tuple, so a pair that drops out of the
    top-moved set for some rounds simply accumulates fewer observations rather than
    corrupting another pair's series.
    """
    history: dict[tuple[int, int, int], deque] = defaultdict(
        lambda: deque(maxlen=max(1, window)))
    out: dict[int, dict[int, float]] = {}

    for rnd in available_rounds(run):
        try:
            client_ids, blocks = load_round_blocks(run, rnd)
        except (OSError, KeyError, ValueError):
            continue
        classes = top_moved_classes(blocks, margin_classes)
        stacked, pairs, quals = pair_margins(blocks, classes, n_init=10, seed=seed)
        if stacked is None:
            continue

        weights = np.asarray(quals, dtype=np.float64)
        peak = float(weights.max())
        weights = weights / peak if peak > 1e-12 else np.ones_like(weights)
        # Same [0, 1] shift as "qmax": weighting a negative margin toward zero would raise
        # it, so an uninformative pair would read as an acquittal instead of as silence.
        weighted = ((stacked + 1.0) / 2.0) * weights[:, None]

        for pi, (src, tgt) in enumerate(pairs):
            for ci, cid in enumerate(client_ids):
                value = float(weighted[pi, ci])
                if np.isfinite(value):
                    history[(int(cid), src, tgt)].append(value)

        if rnd < from_round:
            continue
        best: dict[int, float] = {}
        for (cid, _src, _tgt), series in history.items():
            if len(series) < min_obs:
                continue
            mean = float(np.mean(series))
            if mean > best.get(cid, -np.inf):
                best[cid] = mean
        if best:
            # Back to [-1, 1] so the gap rule sees the scale it was calibrated on.
            out[rnd] = {cid: v * 2.0 - 1.0 for cid, v in best.items()}
    return out


def trailing_by_round(
    rounds: dict[int, dict[int, float]],
    window: int,
    from_round: int,
    min_obs: int,
) -> dict[int, dict[int, float]]:
    """Same semantics as the live `AnchorTrailingMean`, keeping the round grouping.

    Duplicated from `scripts/gap_rule.py` deliberately: that copy reads a LOGGED signal
    from rounds.csv, this one reads a RECOMPUTED one from updates/, and sharing the reader
    would couple two scripts that must be able to disagree.
    """
    history: dict[int, deque] = defaultdict(lambda: deque(maxlen=max(1, window)))
    out: dict[int, dict[int, float]] = {}
    for rnd in sorted(rounds):
        for client_id, value in rounds[rnd].items():
            if np.isfinite(value):
                history[client_id].append(float(value))
        if rnd < from_round:
            continue
        scores = {c: float(np.mean(h)) for c, h in history.items() if len(h) >= min_obs}
        if scores:
            out[rnd] = scores
    return out


def gap_threshold(
    scores: dict[int, float],
    min_gap: float,
    max_frac: float,
    pick: str = "largest",
    gate_gap: float | None = None,
) -> tuple[float | None, float, float]:
    """D-049, unchanged: cut at this round's own largest gap above the median, or abstain.

    Returns (cut, largest_gap, spread). The second and third are reported WHETHER OR NOT
    the rule fires, because an all-zero result is ambiguous without them: a detector that
    found nothing and a detector that was never allowed to speak look identical in the
    outcome columns. `largest_gap` against `min_gap` says which one happened, and `spread`
    (p95 - p50) says whether the score itself collapsed.
    """
    values = np.sort(np.asarray(list(scores.values()), dtype=np.float64))
    n = values.size
    spread = float(np.percentile(values, 95) - np.percentile(values, 50)) if n else 0.0
    if n < 4:
        return None, 0.0, spread
    start = n // 2
    gaps = values[start + 1:] - values[start:-1]
    if gaps.size == 0:
        return None, 0.0, spread
    largest = float(gaps.max())

    # D-053. Two decisions, two numbers.
    #
    # `min_gap` was carrying both "is anything happening at all" and "where do I cut".
    # Those pull in opposite directions and the measurement shows the cost exactly:
    # qmax/6 + lowest reaches 38.55 % detection at min_gap 0.08 with 0.00 % clean false
    # alarms, and 85.00 % at 0.04 with 1.85 % -- the same constant that unlocks the lower
    # subgroups also opens the rule on a federation with no attacker in it.
    #
    # `gate_gap` is the ABSTENTION test and stays strict: the largest gap present must
    # clear it or the round is skipped outright. On an attack-free federation the largest
    # gap measures 0.009 - 0.014 against a gate of 0.08, so the gate never opens and
    # contribution 4 holds BY CONSTRUCTION rather than by a threshold that happens to sit
    # in the right place.
    #
    # `min_gap` then only decides which boundary is real, inside rounds the gate already
    # admitted. It can be loose because nothing reaches it on a clean run.
    #
    # gate_gap = min_gap reproduces the single-number rule exactly, which is the default.
    gate = min_gap if gate_gap is None else gate_gap
    if largest < gate:
        return None, largest, spread

    if pick == "lowest":
        # D-052. The MOST INCLUSIVE qualifying cut, not the widest one.
        #
        # Under a single flip pair the attackers form one group and "largest gap" finds
        # the boundary between them and everyone else. Under THREE pairs they form three
        # groups at three different score levels, and the largest gap falls BETWEEN two
        # of them -- so the rule isolates the topmost subgroup and leaves the rest inside.
        #
        # That is the one explanation consistent with every measurement taken: concat/2
        # 30.97 %, every min_gap from 0.00 to 0.08 identically 30.97 %, qmax/6 31.29 %,
        # qmax/10 31.29 %. Thirty-one per cent of twenty attackers is 6.2 clients and the
        # subgroups are 7 / 7 / 6. Each attempt recovered exactly ONE subgroup regardless
        # of how the evidence was projected, which is a property of the cut, not of the
        # features.
        #
        # Cutting at the lowest qualifying gap sweeps in every group above it. `max_frac`
        # is what stops that becoming "exclude everyone": a cut that would discard more
        # than that fraction is rejected and the next one up is tried.
        candidates = [i for i in range(gaps.size) if float(gaps[i]) >= min_gap]
        for i in candidates:
            cut_index = start + i + 1
            if (n - cut_index) / n <= max_frac:
                return float(values[cut_index]), largest, spread
        return None, largest, spread

    best = int(np.argmax(gaps))
    if float(gaps[best]) < min_gap:
        return None, largest, spread
    cut_index = start + best + 1
    if (n - cut_index) / n > max_frac:
        return None, largest, spread
    return float(values[cut_index]), largest, spread


_PREPARED: dict[tuple, tuple | None] = {}


def prepare(run: str, args, margin_classes: int, margin_aggregate: str):
    """(per-round trailing scores, truth) for one run under one projection.

    Cached: recomputing k-means over every dumped round for each candidate `min_gap`
    would multiply the cost of the table by the length of the sweep, and the margins do
    not depend on the threshold.
    """
    key = (run, margin_classes, margin_aggregate)
    if key in _PREPARED:
        return _PREPARED[key]

    result = None
    try:
        truth = read_truth(run)
    except (OSError, KeyError, ValueError):
        truth = None
    if truth:
        if margin_aggregate == 'perpair':
            per_round = perpair_trailing(
                run, margin_classes, args.seed, args.window, args.from_round,
                args.min_observations)
        else:
            raw = margins_by_round(
                run, margin_classes, margin_aggregate, args.seed, args.max_k)
            per_round = trailing_by_round(
                raw, args.window, args.from_round, args.min_observations) if raw else {}
        if per_round:
            result = (per_round, truth)
    _PREPARED[key] = result
    return result


def evaluate(run: str, args, margin_classes: int, margin_aggregate: str,
             min_gap: float, pick: str = "largest",
             gate_gap: float | None = None, n_pairs: int = 3) -> dict | None:
    ready = prepare(run, args, margin_classes, margin_aggregate)
    if ready is None:
        return None
    per_round, truth = ready

    hits: dict[str, list[float]] = {p: [] for p in PROFILES}
    fired = 0
    largest_gaps: list[float] = []
    spreads: list[float] = []
    last_cut: float | None = None
    cut_age = 0
    for scores in per_round.values():
        cut, largest, spread = gap_threshold(scores, min_gap, args.max_frac, pick, gate_gap)
        largest_gaps.append(largest)
        spreads.append(spread)
        # D-056. Reuse the last cut the gate licensed. On a clean federation the gate
        # never opens, so `last_cut` stays None and nothing is ever carried.
        if cut is None:
            if args.gap_hold > 0 and last_cut is not None and cut_age < args.gap_hold:
                cut = last_cut
                cut_age += 1
        else:
            last_cut = cut
            cut_age = 0
        if cut is not None:
            fired += 1
        for client_id, value in scores.items():
            profile = truth.get(client_id)
            if profile in hits:
                hits[profile].append(1.0 if (cut is not None and value >= cut) else 0.0)
    out = {p: (float(np.mean(v)) if v else float("nan")) for p, v in hits.items()}

    # D-057. Separation and per-subgroup recall, so "44 %" can be diagnosed instead of
    # only reported. Detection confounds two different failures: a ranking that cannot
    # separate the populations at all, and a ranking that can but is cut in the wrong
    # place. AUC distinguishes them, and the per-pair split says whether the misses are
    # spread evenly (a threshold problem) or concentrated in whole subgroups (a
    # projection problem). Ground truth, diagnostic only -- it never reaches a decision.
    pooled: dict[str, list[float]] = {p: [] for p in PROFILES}
    sub_hits: dict[int, list[float]] = {}
    attackers = sorted(c for c, p in truth.items() if p == "p3_attacker")
    subgroup = {c: i % max(1, n_pairs) for i, c in enumerate(attackers)}
    for scores in per_round.values():
        for client_id, value in scores.items():
            profile = truth.get(client_id)
            if profile in pooled:
                pooled[profile].append(value)
    out["auc_p1"] = _auc(pooled["p3_attacker"], pooled["p1_benign"])
    out["auc_p2"] = _auc(pooled["p3_attacker"], pooled["p2_noisy"])

    # per-subgroup recall, replaying the same cuts the loop above already applied
    last_cut, cut_age = None, 0
    for scores in per_round.values():
        cut, _, _ = gap_threshold(scores, min_gap, args.max_frac, pick, gate_gap)
        if cut is None:
            if args.gap_hold > 0 and last_cut is not None and cut_age < args.gap_hold:
                cut, cut_age = last_cut, cut_age + 1
        else:
            last_cut, cut_age = cut, 0
        for client_id, value in scores.items():
            if truth.get(client_id) == "p3_attacker":
                g = subgroup.get(client_id, 0)
                sub_hits.setdefault(g, []).append(
                    1.0 if (cut is not None and value >= cut) else 0.0)
    out["subgroups"] = [float(np.mean(sub_hits[g])) if sub_hits.get(g) else float("nan")
                        for g in range(max(1, n_pairs))]
    out["fired"] = fired / len(per_round)
    out["rounds"] = len(per_round)
    out["gap_p50"] = float(np.median(largest_gaps)) if largest_gaps else float("nan")
    out["spread_p50"] = float(np.median(spreads)) if spreads else float("nan")
    return out


def _subs(rows) -> str:
    """Per-subgroup recall as 'aa/bb/cc'. Evenly spread misses mean the CUT is wrong;
    a subgroup near zero while another is high means the PROJECTION never saw it."""
    mat = np.array([r["subgroups"] for r in rows], dtype=np.float64)
    return "/".join(f"{100 * v:.0f}" for v in np.nanmean(mat, axis=0))


def _auc(positive: list[float], negative: list[float]) -> float:
    """Rank AUC. 0.5 is no separation at all, 1.0 is a perfect ranking.

    This is the ceiling on detection: with AUC 0.99 a 90 % operating point exists and
    only has to be found, while with AUC 0.80 no threshold reaches it and more threshold
    work is wasted effort.
    """
    pos = np.asarray([v for v in positive if np.isfinite(v)], dtype=np.float64)
    neg = np.asarray([v for v in negative if np.isfinite(v)], dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = np.argsort(np.argsort(allv)) + 1.0
    rsum = ranks[:pos.size].sum()
    return float((rsum - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def _g(gate_gap, min_gap) -> str:
    """How the gate is displayed: its own value, or '=' when it reuses the cut."""
    return "=" if gate_gap is None else f"{gate_gap:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--attacked", nargs="+", required=True)
    parser.add_argument("--control", nargs="+", required=True,
                        help="attack-free runs. Any exclusion here is a false alarm "
                             "whatever the client's nominal profile.")
    parser.add_argument("--classes", type=int, nargs="+", default=[6, 10],
                        help="values of margin_classes to try")
    parser.add_argument("--aggregates", nargs="+", default=["max", "qmax", "multi"],
                        choices=["max", "qmax", "multi", "pairs", "perpair"],
                        help="concat/2 is always included as the baseline row")
    parser.add_argument("--max-k", type=int, default=4,
                        help="upper bound on k for 'multi'; k itself is chosen by "
                             "silhouette over 2..max_k, not fixed")
    parser.add_argument("--seed", type=int, default=0,
                        help="k-means seed; must match the run's seed to reproduce it")
    parser.add_argument("--window", type=int, default=40)
    parser.add_argument("--from-round", type=int, default=20)
    parser.add_argument("--min-observations", type=int, default=5)
    parser.add_argument("--min-gap", type=float, nargs="+", default=[0.08],
                        help="abstain when the largest gap is below this. The shipped "
                             "0.08 was calibrated on CONCAT margins and does not "
                             "transfer to a differently-shaped score; pass several.")
    parser.add_argument("--max-frac", type=float, default=0.35)
    parser.add_argument("--gate-gap", type=float, nargs="+", default=[None],
                        help="ABSTENTION gate: the largest gap present must clear "
                             "this or the round is skipped. Separate from --min-gap, "
                             "which only decides which boundary is real inside an "
                             "admitted round. Omit to reuse --min-gap for both, "
                             "which is the single-number rule.")
    parser.add_argument("--pairs", type=int, default=3,
                        help="attacker subgroups, assigned round-robin over "
                             "the attacker ordinal as the attack does")
    parser.add_argument("--gap-hold", type=int, default=0,
                        help="rounds a cut may be reused for after the gate declines "
                             "to open. The gate describes THIS round's geometry, not "
                             "whether an attacker is present. 0 is the shipped rule.")
    parser.add_argument("--gap-pick", nargs="+", default=["largest"],
                        choices=["largest", "lowest"],
                        help="which qualifying gap to cut at. 'largest' is the "
                             "shipped D-049 rule and isolates ONE group; 'lowest' "
                             "is the most inclusive cut and sweeps in every group "
                             "above it, bounded by --max-frac.")
    args = parser.parse_args()

    attacked = [d for p in args.attacked for d in sorted(glob.glob(p)) if os.path.isdir(d)]
    control = [d for p in args.control for d in sorted(glob.glob(p)) if os.path.isdir(d)]
    if not attacked or not control:
        print("need at least one attacked run and one control run", file=sys.stderr)
        return 1

    print()
    print(f"K={args.window}   rounds >= {args.from_round}   min-gap {args.min_gap}"
          f"   max-frac {args.max_frac}   kmeans seed {args.seed}")
    print(f"attacked {len(attacked)}: {', '.join(os.path.basename(r) for r in attacked)}")
    print(f"control  {len(control)}: {', '.join(os.path.basename(r) for r in control)}")
    print()
    print("  measured live on the same multi-pair run, for reference:")
    print("      FedDiff  concat/2   P3 31.0%   P2 0.0%   P1 10.2%")
    print("      LFighter            P3 40.6%   P2 0.6%   P1 14.7%")

    header = (f"  {'projection':>14} {'pick':>8} {'gate':>7} {'cut':>7} {'P3 caught':>10} "
              f"{'P2 excl':>9} {'P1 excl':>9} {'clean FP':>9} {'fires':>7} "
              f"{'AUC P1':>8} {'AUC P2':>8} {'per-subgroup':>22}")
    print()
    print("=" * len(header))
    print("  SHIP a row only if clean FP is 0.00% AND P2 is 0.00% AND P3 beats concat/2")
    print("  `gap p50` is the largest gap actually present, median over rounds. When it")
    print("  sits below min-gap the rule ABSTAINED -- an all-zero row then means the")
    print("  detector never spoke, NOT that it looked and found nothing.")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    settings = [(2, "concat")] + [(k, a) for a in args.aggregates for k in args.classes]
    for margin_classes, margin_aggregate in settings:
        label = f"{margin_aggregate}/{margin_classes}"
        for pick in args.gap_pick:
         for gate_gap in args.gate_gap:
          for min_gap in args.min_gap:
            if gate_gap is not None and gate_gap < min_gap:
                continue     # a gate below the cut is just the cut
            rows = [r for r in (evaluate(run, args, margin_classes, margin_aggregate,
                                         min_gap, pick, gate_gap, args.pairs) for run in attacked) if r]
            cleans = [r for r in (evaluate(run, args, margin_classes, margin_aggregate,
                                           min_gap, pick, gate_gap, args.pairs) for run in control) if r]
            if not rows or not cleans:
                print(f"  {label:>14} {pick:>8} {_g(gate_gap, min_gap):>7} {min_gap:7.3f}   no usable runs")
                continue

            p3 = np.array([r["p3_attacker"] for r in rows], dtype=np.float64)
            p2 = np.array([r["p2_noisy"] for r in rows], dtype=np.float64)
            p1 = np.array([r["p1_benign"] for r in rows], dtype=np.float64)
            clean = np.array([max(c["p1_benign"], c["p2_noisy"], c["p3_attacker"])
                              for c in cleans], dtype=np.float64)
            fires = float(np.mean([r["fired"] for r in rows]))
            gap_p50 = float(np.mean([r["gap_p50"] for r in rows]))
            spread = float(np.mean([r["spread_p50"] for r in rows]))
            print(f"  {label:>14} {pick:>8} {_g(gate_gap, min_gap):>7} {min_gap:7.3f} {100 * np.nanmean(p3):9.2f}% "
                  f"{100 * np.nanmax(p2):8.2f}% {100 * np.nanmax(p1):8.2f}% "
                  f"{100 * np.nanmax(clean):8.2f}% {100 * fires:6.1f}% "
                  f"{np.nanmean([r['auc_p1'] for r in rows]):8.4f} "
                  f"{np.nanmean([r['auc_p2'] for r in rows]):8.4f} "
                  f"{_subs(rows):>22}")
        print("-" * len(header))

    print()
    print("  READING IT")
    print("    concat/2 is the baseline: it should reproduce the 31.0% measured live.")
    print("    If it does not, this replay disagrees with the aggregator and NOTHING")
    print("    below it can be trusted -- fix that before reading any other row.")
    print()
    print("    `spread` is p95 - p50 of the scores themselves. A max over K classes is")
    print("    the maximum of K draws, so it pushes every client toward the top and the")
    print("    spread collapses. If spread falls with K, the projection may be finding")
    print("    the attackers while the SCALE makes them unseparable -- that is a")
    print("    different problem from not finding them, and needs a different fix.")
    print()
    print("    A K whose clean FP leaves 0.00% has bought multi-pair detection with")
    print("    contribution 4. Record it as a measured negative; do not ship it.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
