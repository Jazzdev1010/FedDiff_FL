#!/usr/bin/env python
"""Where does FedDiff's residual attack damage come from? The attackers it RETAINS.

    python scripts/missed_attackers.py results/*a10_feddiff_s0* --source-class 5

THE QUESTION
------------
Head to head at alpha = 1.0, LFighter reaches a lower dog->cat rate than FedDiff on every
seed (0.047-0.141 against 0.085-0.187) while losing every seed on accuracy. LFighter buys
that by excluding ~40 % of the federation every round -- the attackers land inside the
sweep. We exclude 1.25 % of P1 and catch 90-99.5 % of P3, so between 0.5 and 2 attackers
per round survive. The residual damage is theirs.

Catching them by lowering the band costs P1, and that frontier is already measured. The
other route is to keep them and neuter them, which is what per-class weighting is for:
`per_class[i, verdict.suspect_classes] = suspect_class_weight` scales only the flagged
output-layer rows and leaves the feature extractor alone.

But that line is guarded twice, and this script measures whether either guard is leaking:

    1. `if trust > 0 and verdict.suspect_classes` -- no suspect classes, no scaling.
    2. `suspect_classes(...) if verdict in (NOISY, AMBIGUOUS) else []` in ternary.py.
       **A retained attacker judged CLEAN gets an EMPTY list, hence full weight on every
       class, including the one it is attacking.**

So a missed attacker is harmless only if it is also judged noisy or ambiguous AND its
confidence drop on the source class clears that client's own 75th percentile. Each step
that fails is a full-strength attacker in the aggregate.

WHAT IT PRINTS
--------------
For every (round, client) where the client is truly P3 and was NOT excluded:

    * the verdict it received
    * whether the source class was in `suspect_classes`
    * the weight its source-class output row therefore carried

Read it as: `FULL WEIGHT` rows are the leak, and the fix depends on which guard let them
through. If most are CLEAN, the fix is to compute suspect classes for clean clients too,
with an absolute floor on the drop so benign clients keep full weight. If most are NOISY
but with the source class missing, the fix is the 0.75 quantile. If the leak is small,
the gap to LFighter is not here and this avenue closes.

Ground truth labels rows only; no aggregator sees it. Reads finished runs, writes nothing.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_truth(run: str) -> dict[int, str]:
    with open(os.path.join(run, "client_registry.json"), "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {int(c["client_id"]): str(c["profile"]) for c in payload["clients"]}


def load_rounds(run: str, kind: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for path in sorted(glob.glob(os.path.join(run, "signals", f"{kind}_*.json"))):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        out[int(payload.get("round", 0))] = payload
    return out


def analyse(run: str, source_class: int, from_round: int, weight: float) -> None:
    name = os.path.basename(run.rstrip("/\\"))
    try:
        truth = load_truth(run)
    except (OSError, KeyError, json.JSONDecodeError) as error:
        print(f"\n{name}: no usable client_registry.json ({error})")
        return

    verdicts = load_rounds(run, "verdicts")
    weights = load_rounds(run, "weights")
    rounds = sorted(r for r in (set(verdicts) & set(weights)) if r >= from_round)
    if not rounds:
        print(f"\n{name}: no round has both verdicts_*.json and weights_*.json "
              f"at or after round {from_round}")
        return

    header = f"{name}   rounds {rounds[0]}-{rounds[-1]}   source class {source_class}"
    print(f"\n{'=' * len(header)}")
    print(header)
    print("=" * len(header))

    attackers = {c for c, p in truth.items() if p == "p3_attacker"}
    excluded_n = retained_n = 0
    by_verdict: Counter = Counter()
    flagged = Counter()
    for rnd in rounds:
        excl = {int(c["client_id"]): bool(c["excluded"])
                for c in weights[rnd].get("clients", [])}
        for row in verdicts[rnd].get("clients", []):
            cid = int(row["client_id"])
            if cid not in attackers:
                continue
            if excl.get(cid, False):
                excluded_n += 1
                continue
            retained_n += 1
            verdict = str(row.get("verdict", "?"))
            by_verdict[verdict] += 1
            suspects = [int(c) for c in (row.get("suspect_classes") or [])]
            flagged[(verdict, source_class in suspects)] += 1

    total = excluded_n + retained_n
    if total == 0:
        print("  no attacker appears in both files; nothing to report")
        return

    print(f"\n  ATTACKER CLIENT-ROUNDS        {total}")
    print(f"    excluded                    {excluded_n:6d}  ({100 * excluded_n / total:5.2f}%)")
    print(f"    RETAINED  -> still aggregated {retained_n:5d}  ({100 * retained_n / total:5.2f}%)")

    if retained_n == 0:
        print("\n  Every attacker was excluded in every round. The residual damage is not here.")
        return

    print("\n  THE RETAINED ONES, BY VERDICT  (what per-class weighting did to them)")
    for verdict, count in by_verdict.most_common():
        hit = flagged[(verdict, True)]
        miss = flagged[(verdict, False)]
        print(f"    {verdict:<12} {count:5d}  "
              f"source class flagged {hit:5d}   NOT flagged {miss:5d}")

    leaked = sum(n for (v, hit), n in flagged.items() if not hit)
    damped = retained_n - leaked
    print(f"\n  SOURCE-CLASS OUTPUT ROW, over retained attacker client-rounds")
    print(f"    weight {weight:<5.2f}  (suspect class flagged) {damped:6d}  "
          f"({100 * damped / retained_n:5.2f}%)")
    print(f"    weight 1.00   FULL WEIGHT, no damping   {leaked:6d}  "
          f"({100 * leaked / retained_n:5.2f}%)   <- THE LEAK")

    clean_leak = flagged[("clean", False)]
    if clean_leak:
        print(f"\n    {clean_leak} of those are verdict CLEAN, where ternary.py returns an")
        print("    EMPTY suspect list by construction -- not a threshold that missed, a")
        print("    branch that never ran.")

    effective = (damped * weight + leaked * 1.0) / retained_n
    print(f"\n  MEAN SOURCE-ROW WEIGHT CARRIED BY A RETAINED ATTACKER  {effective:.3f}")
    print(f"    0.000 would mean the attackers we keep contribute nothing to the attacked")
    print(f"    class; 1.000 would mean per-class weighting is doing nothing for them.")


def rule_precision(run: str, source_class: int, from_round: int) -> None:
    """Does the quantile rule pick the ATTACKED class, or just any class?

    `suspect_classes` is dumped only where it ran -- on NOISY and AMBIGUOUS clients. That
    is enough to judge the rule itself, separately from the gate that stops it running on
    CLEAN ones. For every retained client where it DID run, this reports how many classes
    it flagged and how often the source class was among them, split by true profile.

    The rule is worth extending to CLEAN clients only if it discriminates here. Flagging
    classes at the 75th percentile of ten means ~2.5 classes by construction, so chance
    alone puts the source class in the list ~25 % of the time. A P3 rate near 100 % against
    a P1 rate near chance means the rule is reading the attack. Two rates both near chance
    mean it is reading nothing, and extending it would only shave benign weight.
    """
    try:
        truth = load_truth(run)
    except (OSError, KeyError, json.JSONDecodeError):
        return
    verdicts = load_rounds(run, "verdicts")
    weights = load_rounds(run, "weights")
    rounds = sorted(r for r in (set(verdicts) & set(weights)) if r >= from_round)
    if not rounds:
        return

    stats: dict[tuple[str, str], list[tuple[int, bool]]] = {}
    for rnd in rounds:
        excl = {int(c["client_id"]): bool(c["excluded"])
                for c in weights[rnd].get("clients", [])}
        for row in verdicts[rnd].get("clients", []):
            cid = int(row["client_id"])
            if excl.get(cid, False):
                continue
            verdict = str(row.get("verdict", "?"))
            suspects = [int(c) for c in (row.get("suspect_classes") or [])]
            if verdict == "clean":
                continue        # the gate blanked it; nothing to judge
            key = (truth.get(cid, "?"), verdict)
            stats.setdefault(key, []).append((len(suspects), source_class in suspects))

    if not stats:
        return
    print()
    print("  WHERE THE RULE DID RUN  (NOISY/AMBIGUOUS only -- CLEAN is blanked by the gate)")
    print(f"    {'profile':<14} {'verdict':<11} {'n':>6} {'classes flagged':>16} "
          f"{'source flagged':>15}")
    for (profile, verdict), rows in sorted(stats.items()):
        n = len(rows)
        mean_k = sum(k for k, _ in rows) / n
        hit = sum(1 for _, h in rows if h) / n
        print(f"    {profile:<14} {verdict:<11} {n:6d} {mean_k:16.2f} {100 * hit:14.1f}%")
    print("    chance, at the 0.75 quantile of 10 classes, is about 25 %")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--source-class", type=int, default=5, help="dog, under D-017")
    parser.add_argument("--from-round", type=int, default=20)
    parser.add_argument("--weight", type=float, default=0.25,
                        help="aggregation.suspect_class_weight used by the run")
    args = parser.parse_args()
    for run in args.runs:
        analyse(run.rstrip("/\\"), args.source_class, args.from_round, args.weight)
        rule_precision(run.rstrip("/\\"), args.source_class, args.from_round)
    print()


if __name__ == "__main__":
    main()
