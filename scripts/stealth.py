#!/usr/bin/env python
"""Is a stealthy attacker detectable at all, by anything we compute?

    python scripts/stealth.py \
        --attacked results/*a10_feddiff_fliprate* \
        --control  results/*a10_control*

    python scripts/stealth.py --attacked results/*a10_feddiff_s0 --control results/*a10_control*

THE MISTAKE THIS EXISTS TO PREVENT
----------------------------------
`mean_entropy` separates P3 from P2 at AUC 0.9585 on the stealthy-attack run. That looked
like the answer to our worst regime -- a signal already computed every round, discarding
at 0.96 where `cluster_margin` sits at 0.509, needing only a routing change to use.

It was wrong, and the way it was wrong is instructive. On `a10_control`, where P3 clients
have `flip_rate = 0.0` and therefore hold CLEAN labels, `mean_entropy` still "separates"
them at **0.9591** -- and at 0.91-0.95 on four more attack-free runs. It is not detecting
an attack. It is detecting LABEL NOISE: P2 carries 17.23 % human error, P3 on the control
carries none, and entropy ranks the clean client as the suspicious one.

Under the stealthy attack it scores well for exactly the same reason. An attacker at
rho = 0.1723 flips ~9 of its ~500 labels -- **1.8 % corruption against an honest-noisy
client's 17.23 %**. The attacker is CLEANER than the honest client, so any noise detector
ranks it high. Routing exclusion through it would have discarded honest-noisy clients on a
federation with no attacker in it, which is LFighter's exact failure, rebuilt by us.

THE METRIC THAT CATCHES THIS
----------------------------
Raw AUC on an attacked run cannot tell an attack detector from a noise detector. The
difference against an ATTACK-FREE control can:

    lift = AUC(p3 vs p2, attacked) - AUC(p3 vs p2, control)

On the control the P3 clients are honest by construction, so any separation there is the
signal reading something other than malice. Measured:

    cluster_margin   0.9999 - 0.4949 = +0.505   reads the attack
    mean_entropy     0.9585 - 0.9591 = -0.001   reads the noise

A signal is a candidate exclusion authority only if its lift is large AND its control AUC
is near 0.5. High AUC in both columns is disqualifying however good the attacked column
looks. Nothing in this file proposes a change; it decides whether one is worth proposing.

IS DETECTION EVEN POSSIBLE?
---------------------------
The report also prints the measurement resolution, because a signal can be absent for an
instrumental reason rather than a fundamental one. The probe evaluates each client on a
root set of `root_set.size` images -- 10 per class at the shipped size of 100. An attacker
flipping 17.23 % of its dog samples shifts the dog row by a fraction that, on ten images,
is under two images. If the shift is smaller than one image, no statistic computed from
that probe can see it, and the honest conclusion is "our instrument is too coarse", not
"the attacker is undetectable". Those are different papers.

Reads finished runs, writes nothing, and uses ground truth only to label rows.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def auc_by_signal(run: str, tail: int, pair: str = "p3_vs_p2") -> dict[str, float]:
    """signal -> mean AUC over the last `tail` logged rounds.

    `auc/BEST_p3_vs_p2` carries no slash before `p3_vs_p2`, so the suffix test below
    leaves it out of the per-signal list, which is what we want: BEST is a maximum over
    signals and would always look like the winner.
    """
    path = os.path.join(run, "separation_signals.csv")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))[-tail:]
    except OSError:
        return {}
    if not rows:
        return {}
    out: dict[str, float] = {}
    suffix = "/" + pair
    for column in rows[0]:
        if not (column.startswith("auc/") and column.endswith(suffix)):
            continue
        values = []
        for row in rows:
            raw = row.get(column)
            if raw in (None, ""):
                continue
            try:
                value = float(raw)
            except ValueError:
                continue
            if math.isfinite(value):
                values.append(value)
        if values:
            out[column[4:-len(suffix)]] = float(st.mean(values))
    return out


def pooled(runs: list[str], tail: int, pair: str) -> dict[str, list[float]]:
    """signal -> every run's mean AUC, so the spread across runs stays visible."""
    out: dict[str, list[float]] = {}
    for run in runs:
        for signal, value in auc_by_signal(run, tail, pair).items():
            out.setdefault(signal, []).append(value)
    return out


def resolution(run: str) -> dict:
    """What the probe can physically resolve on this run.

    A signal can be missing because the attack is invisible, or because the instrument is
    too coarse to see it. Only the second one has a fix, so the two must not be confused.
    """
    info: dict = {}
    manifest = os.path.join(run, "manifest.json")
    if os.path.exists(manifest):
        try:
            with open(manifest, encoding="utf-8") as handle:
                cfg = json.load(handle).get("config") or {}
            info["root_size"] = (cfg.get("root_set") or {}).get("size")
            info["num_classes"] = len((cfg.get("data") or {}).get("classes") or []) or 10
            attack = cfg.get("attack") or {}
            info["flip_rate"] = attack.get("flip_rate")
            info["source_class"] = attack.get("source_class")
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass

    registry = os.path.join(run, "client_registry.json")
    source = info.get("source_class")
    if os.path.exists(registry) and source is not None:
        try:
            with open(registry, encoding="utf-8") as handle:
                clients = json.load(handle)["clients"]
            held = [int((c.get("class_counts") or {}).get(str(source), 0))
                    for c in clients if str(c.get("profile")) == "p3_attacker"]
            held = [h for h in held if h > 0]
            if held:
                info["attacker_source_samples"] = float(st.mean(held))
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
    return info


def report_resolution(run: str) -> None:
    info = resolution(run)
    if not info:
        return
    root = info.get("root_size")
    classes = info.get("num_classes") or 10
    rate = info.get("flip_rate")
    held = info.get("attacker_source_samples")

    print("\n  MEASUREMENT RESOLUTION  (can the probe see this attack at all?)")
    if root:
        per_class = root / classes
        print(f"    root set {int(root)} images, {per_class:.0f} per class")
    if rate is not None and held:
        flipped = rate * held
        print(f"    each attacker holds ~{held:.0f} source-class samples and flips "
              f"{100 * rate:.2f}% of them -> ~{flipped:.1f} labels")
    if root and rate is not None:
        per_class = root / classes
        shift = rate * per_class
        print(f"    a {100 * rate:.2f}% shift on {per_class:.0f} root images of that class "
              f"is {shift:.2f} images")
        if shift < 1.0:
            print("    BELOW ONE IMAGE -- no statistic from this probe can resolve it.")
            print("    A flat signal here is an instrument limit, not proof the attacker")
            print("    is undetectable. Re-run with a larger root_set.size before")
            print("    concluding anything about the attack.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--attacked", nargs="+", required=True)
    parser.add_argument("--control", nargs="+", required=True,
                        help="attack-free run(s). P3 clients there are honest by "
                             "construction, so separation is the signal reading noise.")
    parser.add_argument("--tail", type=int, default=10,
                        help="rounds averaged at the end of each run")
    parser.add_argument("--pair", default="p3_vs_p2",
                        choices=["p3_vs_p2", "p3_vs_p1", "p2_vs_p1"])
    parser.add_argument("--control-cap", type=float, default=0.65,
                        help="a signal whose CONTROL auc exceeds this is a noise detector "
                             "and is disqualified however well it scores under attack")
    parser.add_argument("--min-lift", type=float, default=0.15,
                        help="smallest attack-specific lift worth investigating")
    args = parser.parse_args()

    attacked = [d for p in args.attacked for d in sorted(glob.glob(p)) if os.path.isdir(d)]
    control = [d for p in args.control for d in sorted(glob.glob(p)) if os.path.isdir(d)]
    if not attacked or not control:
        print("need at least one attacked run and one control run", file=sys.stderr)
        return 1

    a = pooled(attacked, args.tail, args.pair)
    c = pooled(control, args.tail, args.pair)
    if not a:
        print("no separation_signals.csv found in the attacked run(s)", file=sys.stderr)
        return 1

    print()
    print(f"attacked: {', '.join(os.path.basename(r) for r in attacked)}")
    print(f"control : {', '.join(os.path.basename(r) for r in control)}")
    print(f"pair {args.pair}   last {args.tail} rounds")

    rows = []
    for signal, values in a.items():
        attacked_auc = float(st.mean(values))
        control_values = c.get(signal)
        control_auc = float(st.mean(control_values)) if control_values else float("nan")
        lift = attacked_auc - control_auc if math.isfinite(control_auc) else float("nan")
        rows.append((lift, signal, attacked_auc, control_auc))
    rows.sort(key=lambda r: (-(r[0] if math.isfinite(r[0]) else -9)))

    header = f"  {'signal':<26} {'attacked':>9} {'control':>9} {'lift':>9}   verdict"
    print()
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    candidates = []
    for lift, signal, attacked_auc, control_auc in rows:
        if not math.isfinite(control_auc):
            verdict = "no control data"
        elif control_auc > args.control_cap:
            verdict = "NOISE DETECTOR - disqualified"
        elif lift >= args.min_lift:
            verdict = "candidate"
            candidates.append(signal)
        else:
            verdict = "no separation"
        print(f"  {signal:<26} {attacked_auc:9.4f} {control_auc:9.4f} {lift:+9.4f}   {verdict}")

    report_resolution(attacked[0])

    print()
    print("  READING IT")
    print(f"    A signal qualifies only if control AUC <= {args.control_cap:.2f} AND")
    print(f"    lift >= {args.min_lift:+.2f}. High AUC in BOTH columns means it reads")
    print("    label noise, not malice: on an attack-free run the P3 clients are honest,")
    print("    so anything separating them there is answering a different question.")
    print()
    if candidates:
        print(f"    CANDIDATES: {', '.join(candidates)}")
        print("    Next step is a band search on each -- a usable signal still has to")
        print("    hold a low false-alarm rate on the clean control before it may")
        print("    exclude anybody.")
    else:
        print("    NO CANDIDATE. Nothing we compute separates these populations by")
        print("    anything other than how noisy their labels are. If the resolution")
        print("    block above says the shift is under one image, raise root_set.size")
        print("    and measure again before concluding the attack is undetectable.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
