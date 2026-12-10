"""Step 10 — the characterisation study. Does any signal actually separate P1/P2/P3?

    python scripts/characterise.py results/<run>
    python scripts/characterise.py results/<run> --from-round 50
    python scripts/characterise.py results/<run> --json out.json

This is the study that turns a finished run into thresholds. It reads the per-round
signal files, groups every client by its TRUE profile from the registry, and reports how
well each signal tells the profiles apart.

WHY AUC RATHER THAN "THE MEANS LOOK DIFFERENT"
----------------------------------------------
Two distributions can have very different means and still overlap so much that no
threshold separates them. AUC is the probability that a randomly chosen P3 client scores
above a randomly chosen P2 client, so it answers exactly the question a threshold has to
answer, without needing a threshold first:

    0.50   the signal is noise for this comparison
    0.70   weak - usable only in combination
    0.85   good
    0.95+  strong; a clean band probably exists

THE COMPARISON THAT MATTERS IS P3 vs P2, NOT P3 vs EVERYONE
------------------------------------------------------------
Separating attackers from benign clients is easy and every published defense already does
it. The claim of this project is separating attackers from HONEST-NOISY clients, so
`AUC(P3 vs P2)` is the number the contribution rests on. A signal can score 0.99 against
P1 and 0.55 against P2 - that signal detects damage, not intent, and adding it would
reproduce LFighter rather than improve on it.

SUGGESTED BANDS ARE SUGGESTIONS
-------------------------------
The printed `hi`/`lo` are derived from the observed distributions - `hi` is the 95th
percentile of P2 (so at most ~5% of honest-noisy clients are wrongly called adversarial)
and `lo` is the 5th percentile of P3 (so at most ~5% of attackers are wrongly called
natural). They are a starting point for the researcher's decision, not a default to
apply. Nothing here writes a config.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = Path(__file__).resolve().parents[1]

PROFILES = ("p1_benign", "p2_noisy", "p3_attacker")

# Below this many rounds in the window the model is too undertrained for any signal to
# mean anything. 20 is the same fraction the default --from-round skips.
MIN_ROUNDS = 20

# signal -> (source file, human label, does HIGH mean adversarial?)
SIGNALS: dict[str, tuple[str, str, bool]] = {
    # Formulations 2, 3, 5
    "concentration_ratio": ("shape", "Conc(T)/mass  [F3]", True),
    "concentration":       ("shape", "Conc(T) peak  [F3]", True),
    "symmetry":            ("shape", "Sym(T)        [F2]", True),
    "offdiag_mass":        ("shape", "damage mass", True),
    "max_asymmetry":       ("shape", "max |Tjk-Tkj|", True),
    "tcs":                 ("shape", "TCS           [F5]", True),
    # D-037. The only CROSS-CLIENT statistic here: every other one scores a client in
    # isolation, and all of them stall near 0.77 separating adversarial from benign.
    "shared_damage":       ("shape", "shared x depth [D37]", True),
    # D-040. The only signal NOT derived from the probe: it reads the raw
    # output-layer gradient, which is the channel LFighter uses.
    "cluster_margin":      ("shape", "cluster margin [D40]", True),
    # D-043. The same margin averaged over a trailing window — and the value the band is
    # actually applied to, so this is the row that describes the live decision. The raw
    # one above is kept so a different window can be recalibrated from a finished run.
    "cluster_margin_smoothed": ("shape", "margin K=5    [D43]", True),
    # D-041. Damage to the class the output layer says is under attack, rescaled per
    # round and averaged over a window. This is the signal that decides exclusion, so it
    # must be registered here: `characterise.py` is what calibrates a band, and D-040 was
    # logged without being registered, which left it with no way to get a threshold.
    "anchor":              ("shape", "anchored dmg  [D41]", True),
    # FlipDiffer_V4 methods 1, 2, 3
    "wrong_confidence":    ("measures", "wrong-conf    [M1]", True),
    "wrong_entropy":       ("measures", "wrong-entropy [M1]", False),
    "strangeness":         ("measures", "1-Conf        [M1]", True),
    # An attacker is CONFIDENTLY wrong, so its entropy is LOW. This was declared the
    # other way round at first and scored AUC 0.176 - which is not "no signal", it is a
    # strong signal pointing the opposite way to the label on it. See the REVERSED
    # handling below: a badly sub-0.5 AUC is information, not failure.
    "mean_entropy":        ("measures", "H(x)          [M1]", False),
    "reliability":         ("measures", "R(x,y)        [M2]", False),
    "instability":         ("measures", "instability   [M2]", False),
    "systematic_error":    ("measures", "systematic    [M2]", True),
    "knn_agreement":       ("measures", "kNN agree     [M3]", False),
}


# `auc` lives in the package, not here: the live wandb curve logged during a run
# and this offline table must be the same statistic, and two copies drift.
from feddiff.signals.separation import auc  # noqa: E402


def load_registry(run_dir: Path) -> dict[int, str]:
    path = run_dir / "client_registry.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing - run `python scripts/backfill_registry.py` first. "
            f"Without ground truth there is nothing to characterise against."
        )
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return {int(c["client_id"]): str(c["profile"]) for c in payload["clients"]}


def load_signal_files(run_dir: Path, kind: str, from_round: int) -> dict[int, dict[int, dict[str, float]]]:
    """round -> client_id -> signal -> value, for rounds >= from_round.

    Keyed by ROUND first, because the per-round structure has to survive: the profiler
    classifies a client from one round's values, so any separation measured on values
    averaged across rounds is not the separation the profiler will get. See `analyse`.
    """
    out: dict[int, dict[int, dict[str, float]]] = {}
    for path in sorted((run_dir / "signals").glob(f"{kind}_*.json")):
        try:
            index = int(path.stem.split("_")[-1])
        except ValueError:
            continue
        if index < from_round:
            continue
        with path.open(encoding="utf-8") as handle:
            rows = json.load(handle)
        bucket = out.setdefault(index, {})
        for row in rows:
            cid = int(row["client_id"])
            client = bucket.setdefault(cid, {})
            for key, value in row.items():
                if key in ("client_id", "round"):
                    continue
                if isinstance(value, (int, float)) or value is None:
                    client[key] = np.nan if value is None else float(value)
    return out


def per_client_means(by_round: dict[int, dict[int, dict[str, float]]]) -> dict[int, dict[str, float]]:
    """Collapse each client's series to one number per signal.

    Reported as an UPPER BOUND only. Averaging n rounds shrinks independent noise by
    sqrt(n), so a signal whose populations differ by a hair can look perfectly separable
    once averaged - a synthetic check with a deliberately useless signal (P2 mean 0.09,
    P3 mean 0.10) scored AUC 0.994 this way. Real per-round values are also strongly
    autocorrelated within a client, so the true reduction is far less than sqrt(n) and
    the averaged number is optimistic twice over.
    """
    series: dict[int, dict[str, list]] = {}
    for clients in by_round.values():
        for cid, row in clients.items():
            bucket = series.setdefault(cid, {})
            for key, value in row.items():
                bucket.setdefault(key, []).append(value)

    out: dict[int, dict[str, float]] = {}
    for cid, signals in series.items():
        row = {}
        for key, values in signals.items():
            arr = np.asarray(values, dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            row[key] = float(arr.mean()) if arr.size else float("nan")
        out[cid] = row
    return out


def summarise(values: np.ndarray) -> dict:
    v = values[np.isfinite(values)]
    if not v.size:
        return {"n": 0, "mean": None, "std": None, "p05": None, "p50": None, "p95": None}
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std()),
        "p05": float(np.percentile(v, 5)),
        "p50": float(np.percentile(v, 50)),
        "p95": float(np.percentile(v, 95)),
    }


def analyse(run_dir: Path, from_round: int) -> dict:
    truth = load_registry(run_dir)

    by_round: dict[int, dict[int, dict[str, float]]] = {}
    kinds_found = []
    for kind in ("shape", "measures"):
        loaded = load_signal_files(run_dir, kind, from_round)
        if loaded:
            kinds_found.append(kind)
        for rnd, clients in loaded.items():
            target = by_round.setdefault(rnd, {})
            for cid, row in clients.items():
                target.setdefault(cid, {}).update(row)

    if not by_round:
        raise FileNotFoundError(
            f"no signal files in {run_dir / 'signals'} at or after round {from_round}"
        )

    averaged = per_client_means(by_round)
    ids = {p: [c for c, prof in truth.items() if prof == p and c in averaged] for p in PROFILES}

    def column(source: dict[int, dict[str, float]], name: str, profile: str) -> np.ndarray:
        return np.array(
            [source[c].get(name, np.nan) for c in ids[profile] if c in source],
            dtype=np.float64,
        )

    results = []
    for name, (kind, label, high_is_adv) in SIGNALS.items():
        if kind not in kinds_found:
            continue
        sign = 1.0 if high_is_adv else -1.0

        # --- the number that matters: separation WITHIN a single round -------
        # The profiler classifies a client from one round's values, so this is the
        # separation it will actually get. Computed per round and then averaged, rather
        # than pooling every client-round together, because pooling would let a signal
        # that merely drifts over the run look separable.
        per_round: dict[str, list[float]] = {"p3_p2": [], "p3_p1": [], "p2_p1": []}
        for clients in by_round.values():
            def col(profile: str) -> np.ndarray:
                return np.array(
                    [clients[c].get(name, np.nan) for c in ids[profile] if c in clients],
                    dtype=np.float64,
                )
            p1r, p2r, p3r = col("p1_benign"), col("p2_noisy"), col("p3_attacker")
            for key, (pos, neg) in {
                "p3_p2": (p3r, p2r), "p3_p1": (p3r, p1r), "p2_p1": (p2r, p1r),
            }.items():
                value = auc(sign * pos, sign * neg)
                if np.isfinite(value):
                    per_round[key].append(value)

        by_profile = {p: column(averaged, name, p) for p in PROFILES}
        if all(not np.isfinite(v).any() for v in by_profile.values()) and not per_round["p3_p2"]:
            continue

        def mean_or_nan(values: list[float]) -> float:
            return float(np.mean(values)) if values else float("nan")

        # Pooled per-round values, which is the distribution a threshold is applied to.
        pooled = {
            p: np.array(
                [clients[c].get(name, np.nan)
                 for clients in by_round.values() for c in ids[p] if c in clients],
                dtype=np.float64,
            )
            for p in PROFILES
        }

        results.append({
            "signal": name,
            "label": label,
            "high_is_adversarial": high_is_adv,
            # per-round: what the profiler faces
            "auc_p3_vs_p2": mean_or_nan(per_round["p3_p2"]),
            "auc_p3_vs_p1": mean_or_nan(per_round["p3_p1"]),
            "auc_p2_vs_p1": mean_or_nan(per_round["p2_p1"]),
            # round-averaged: an optimistic upper bound, reported for contrast
            "auc_p3_vs_p2_averaged": auc(
                sign * by_profile["p3_attacker"], sign * by_profile["p2_noisy"]
            ),
            "stats": {p: summarise(pooled[p]) for p in PROFILES},
            # Bands come from the POOLED per-round distribution, because that is what
            # gets thresholded - taking them from the averaged one would give bands far
            # tighter than any single round can satisfy.
            "suggested_hi": _pct(pooled["p2_noisy"], 95 if high_is_adv else 5),
            "suggested_lo": _pct(pooled["p3_attacker"], 5 if high_is_adv else 95),
        })

    # Sort by SEPARATION STRENGTH, |AUC - 0.5|, not by AUC. An AUC of 0.18 is not a weak
    # signal - it is a strong one whose declared direction is wrong, and sorting it to the
    # bottom hides exactly the finding worth having. `mean_entropy` sat there once.
    def strength(r):
        a = r["auc_p3_vs_p2"]
        return abs(a - 0.5) if np.isfinite(a) else -1.0
    results.sort(key=lambda r: -strength(r))
    return {
        "run": str(run_dir),
        "from_round": from_round,
        "n_rounds": len(by_round),
        "kinds": kinds_found,
        "n_clients": {p: len(v) for p, v in ids.items()},
        "signals": results,
    }


def progress(run_dir: Path) -> dict:
    """How far along is this run, and when will it finish?

    Estimated from the mtimes of the per-round signal files, which is the only clock the
    run leaves behind. Uses the LAST TEN rounds rather than the whole run, because the
    first round includes the dataset download and the federation build and would drag
    the average badly.
    """
    files = sorted((run_dir / "signals").glob("shape_*.json"))
    total = None
    resolved = run_dir / "config.resolved.yaml"
    if resolved.exists():
        for line in resolved.read_text(encoding="utf-8").splitlines():
            if "num_rounds:" in line:
                try:
                    total = int(line.split("num_rounds:")[1].split("#")[0].strip())
                except ValueError:
                    pass
                break

    out = {"done": len(files), "total": total, "seconds_per_round": None, "eta_hours": None}
    if len(files) >= 3:
        recent = files[-min(10, len(files)):]
        span = recent[-1].stat().st_mtime - recent[0].stat().st_mtime
        if span > 0:
            per = span / (len(recent) - 1)
            out["seconds_per_round"] = per
            if total:
                out["eta_hours"] = per * max(total - len(files), 0) / 3600.0
    return out


def combinations_report(run_dir: Path, from_round: int, top: int = 8) -> dict:
    """Do weak signals combine into a strong one?

    The single-signal table can say "nothing reaches 0.85" while a PAIR of signals does,
    provided they are weak for DIFFERENT reasons. Two signals at 0.70 that are 0.95
    correlated carry one signal's worth of information and combine to 0.70; two at 0.70
    that are uncorrelated can reach well past 0.85. Correlation is therefore reported
    beside every pair - a good pair AUC with a high correlation is usually an artefact.

    Combination is a sum of per-round z-scores, each oriented so that higher means more
    adversarial. Deliberately not a fitted classifier: fitting weights on the same clients
    the AUC is measured over would report the fit, not the separation, and there are only
    100 clients. A plain sum is what the profiler's vote approximates anyway.
    """
    truth = load_registry(run_dir)
    by_round: dict[int, dict[int, dict[str, float]]] = {}
    for kind in ("shape", "measures"):
        for rnd, clients in load_signal_files(run_dir, kind, from_round).items():
            target = by_round.setdefault(rnd, {})
            for cid, row in clients.items():
                target.setdefault(cid, {}).update(row)

    ids = {p: [c for c, prof in truth.items() if prof == p] for p in PROFILES}
    names = [n for n in SIGNALS if any(n in row for cl in by_round.values() for row in cl.values())]

    # per round: z-score every signal across the clients present, oriented adversarial-high
    z_by_round: list[dict[str, dict[int, float]]] = []
    for clients in by_round.values():
        table: dict[str, dict[int, float]] = {}
        for name in names:
            sign = 1.0 if SIGNALS[name][2] else -1.0
            cids = [c for c in clients if name in clients[c]]
            values = np.array([clients[c][name] for c in cids], dtype=np.float64) * sign
            finite = np.isfinite(values)
            if finite.sum() < 3:
                continue
            mu, sd = values[finite].mean(), values[finite].std()
            if sd < 1e-12:
                continue
            table[name] = {c: float((v - mu) / sd) for c, v in zip(cids, values)}
        z_by_round.append(table)

    def auc_of(combo: tuple[str, ...]) -> float:
        scores = []
        for table in z_by_round:
            if not all(n in table for n in combo):
                continue
            shared = set.intersection(*[set(table[n]) for n in combo])
            pos = np.array([sum(table[n][c] for n in combo)
                            for c in shared if c in ids["p3_attacker"]])
            neg = np.array([sum(table[n][c] for n in combo)
                            for c in shared if c in ids["p2_noisy"]])
            value = auc(pos, neg)
            if np.isfinite(value):
                scores.append(value)
        return float(np.mean(scores)) if scores else float("nan")

    def correlation(a: str, b: str) -> float:
        xs, ys = [], []
        for table in z_by_round:
            if a not in table or b not in table:
                continue
            for c in set(table[a]) & set(table[b]):
                xs.append(table[a][c]); ys.append(table[b][c])
        if len(xs) < 3:
            return float("nan")
        return float(np.corrcoef(xs, ys)[0, 1])

    singles = {n: auc_of((n,)) for n in names}
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs.append({
                "signals": [a, b],
                "auc": auc_of((a, b)),
                "corr": correlation(a, b),
                "best_single": max(singles.get(a, np.nan), singles.get(b, np.nan)),
            })
    pairs = [p for p in pairs if np.isfinite(p["auc"])]
    pairs.sort(key=lambda p: -p["auc"])

    return {
        "singles": singles,
        "pairs": pairs[:top],
        "all_signals": auc_of(tuple(names)),
        "n_signals": len(names),
    }


def print_combinations(combo: dict) -> None:
    print()
    print("=" * 88)
    print("SIGNAL COMBINATIONS - can weak signals add up?")
    print("  sum of oriented per-round z-scores; `gain` is over the better signal alone.")
    print("  A high pair AUC with |corr| near 1 is usually an artefact, not information.")
    print()
    print(f"  {'pair':<44}{'AUC':>7}{'best1':>8}{'gain':>8}{'corr':>8}")
    print("  " + "-" * 75)
    for p in combo["pairs"]:
        a, b = p["signals"]
        gain = p["auc"] - p["best_single"]
        print(f"  {a + ' + ' + b:<44}{p['auc']:>7.3f}{p['best_single']:>8.3f}"
              f"{gain:>+8.3f}{p['corr']:>8.2f}")
    print()
    print(f"  all {combo['n_signals']} signals together: AUC {combo['all_signals']:.3f}")
    best_pair = combo["pairs"][0]["auc"] if combo["pairs"] else float("nan")
    if np.isfinite(best_pair) and best_pair < 0.85 and combo["all_signals"] < 0.85:
        print("  No combination reaches 0.85 either.")
        corrs = [abs(p["corr"]) for p in combo["pairs"] if np.isfinite(p["corr"])]
        if corrs and np.median(corrs) > 0.6:
            print("  The signals are highly correlated, so they are weak for the SAME")
            print("  reason and more of them will not help. A genuinely different view")
            print("  is needed, not another variant of this one.")
        else:
            print("  They are largely uncorrelated, so they carry independent information")
            print("  and simply do not have enough of it. Combining more signals of this")
            print("  strength will keep improving slowly and will not reach a usable band.")


def _pct(values: np.ndarray, q: float) -> float | None:
    v = values[np.isfinite(values)]
    return float(np.percentile(v, q)) if v.size else None


def _fmt(x, spec=".3f"):
    return "  n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, spec)


def report(result: dict) -> None:
    print("=" * 88)
    print(f"CHARACTERISATION  {Path(result['run']).name}")
    print(f"  rounds >= {result['from_round']}   files: {', '.join(result['kinds'])}")
    counts = result["n_clients"]
    print(f"  clients: P1={counts['p1_benign']}  P2={counts['p2_noisy']}  P3={counts['p3_attacker']}")
    if not counts["p3_attacker"]:
        print("  NOTE: no P3 clients - this looks like the no-attack control. P3-vs-P2")
        print("        columns will be empty; use it to see what P2 looks like ALONE.")

    print("\n  ranked by the comparison the contribution rests on: P3 vs P2")
    print("  per-round AUC is what the profiler faces; 'avg' is the round-averaged")
    print("  upper bound, and a large gap between them means the signal only works")
    print("  when smoothed - which the profiler does not do except for TCS.")
    print(f"  {'signal':<22}{'P3vP2':>8}{'(avg)':>8}{'P3vP1':>8}{'P2vP1':>8}"
          f"{'P2 mean':>10}{'P3 mean':>10}   verdict")
    print("  " + "-" * 88)
    for row in result["signals"]:
        s = row["stats"]
        a = row["auc_p3_vs_p2"]
        if not np.isfinite(a):
            verdict = "no data"
        elif a < 0.5:
            # Separates, but P3 sits BELOW P2 - the opposite of the declared direction.
            flipped = 1.0 - a
            if flipped >= 0.70:
                verdict = f"REVERSED, separates at {flipped:.3f}"
            else:
                verdict = "unusable for P2/P3"
        elif a >= 0.95:
            verdict = "STRONG"
        elif a >= 0.85:
            verdict = "good"
        elif a >= 0.70:
            verdict = "weak"
        else:
            verdict = "unusable for P2/P3"
        print(
            f"  {row['label']:<22}{_fmt(a):>8}{_fmt(row['auc_p3_vs_p2_averaged']):>8}"
            f"{_fmt(row['auc_p3_vs_p1']):>8}{_fmt(row['auc_p2_vs_p1']):>8}"
            f"{_fmt(s['p2_noisy']['mean']):>10}"
            f"{_fmt(s['p3_attacker']['mean']):>10}   {verdict}"
        )

    reversed_strong = [
        r for r in result["signals"]
        if np.isfinite(r["auc_p3_vs_p2"]) and (1.0 - r["auc_p3_vs_p2"]) >= 0.70
    ]
    if reversed_strong:
        print()
        print("  REVERSED SIGNALS - these separate, but in the direction OPPOSITE to")
        print("  the one declared in SIGNALS. Either the theory about that signal is")
        print("  backwards, or the flag is. Resolve it before using them; a band applied")
        print("  with the wrong sign would systematically excuse attackers.")
        for r in reversed_strong:
            print(f"    {r['label']:<22} AUC {r['auc_p3_vs_p2']:.3f} "
                  f"-> {1 - r['auc_p3_vs_p2']:.3f} once flipped "
                  f"(P2 {_fmt(r['stats']['p2_noisy']['mean'])}, "
                  f"P3 {_fmt(r['stats']['p3_attacker']['mean'])})")

    usable = [r for r in result["signals"]
              if np.isfinite(r["auc_p3_vs_p2"]) and r["auc_p3_vs_p2"] >= 0.85]
    print("\n" + "=" * 88)
    if not usable:
        print("NO SIGNAL SEPARATES P3 FROM P2 AT AUC >= 0.85.")
        print("  This is the honest fork the project has been heading toward. Options:")
        print("   - combine weak signals (the vote may beat any single one)")
        print("   - the pivot recorded in docs/steps/STEPS-06-10.md step 7")
        print("  Do NOT set thresholds on a signal that does not separate.")
        return

    print("SUGGESTED BANDS - these are a starting point for YOUR decision, not defaults.")
    print("  hi = 95th percentile of P2  (at most ~5% of honest-noisy wrongly excluded)")
    print("  lo =  5th percentile of P3  (at most ~5% of attackers wrongly kept)")
    print()
    for row in usable:
        hi, lo = row["suggested_hi"], row["suggested_lo"]
        gap = ""
        if hi is not None and lo is not None and np.isfinite(hi) and np.isfinite(lo):
            clean = (hi < lo) if row["high_is_adversarial"] else (hi > lo)
            gap = "  <- clean gap between the populations" if clean else "  <- distributions overlap"
        print(f"  {row['label']:<22} hi={_fmt(hi):>9}  lo={_fmt(lo):>9}{gap}")
    print("\n  Record the values you choose in DECISIONS.md (O-012 / O-013) with the run")
    print("  name they came from, then set them in configs/cifar10n_feddiff.yaml.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--from-round", type=int, default=None,
                        help="ignore rounds before this (default: skip the first 20%%, "
                             "since early rounds measure initialisation, not data)")
    parser.add_argument("--json", type=Path, default=None, help="also write the full result here")
    parser.add_argument("--force", action="store_true",
                        help="characterise anyway when too few rounds are available")
    args = parser.parse_args(argv)

    run_dir = args.run if args.run.is_absolute() else Path.cwd() / args.run
    if not run_dir.exists():
        print(f"no such run: {run_dir}", file=sys.stderr)
        return 1

    from_round = args.from_round
    if from_round is None:
        n = len(list((run_dir / "signals").glob("shape_*.json")))
        from_round = max(1, int(n * 0.2))

    try:
        result = analyse(run_dir, from_round)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    # A run in its first rounds has a barely-trained model, so every signal is measuring
    # initialisation rather than data. Characterising rounds 1-2 of a fresh run produced
    # a full table of confident nonsense once; refuse to let that look like a result.
    if result["n_rounds"] < MIN_ROUNDS:
        prog = progress(run_dir)
        print("=" * 88)
        if prog["total"] and prog["done"] < prog["total"]:
            print(f"RUN STILL IN PROGRESS - round {prog['done']} of {prog['total']}.")
            print("  Nothing has failed. Characterising now would measure a model that is")
            print("  still near-random, so this stops rather than printing noise.")
            if prog["seconds_per_round"]:
                print(f"  Pace: {prog['seconds_per_round'] / 60:.1f} min/round"
                      f"   ETA: about {prog['eta_hours']:.1f} h left")
        else:
            print(f"TOO FEW ROUNDS: only {prog['done']} in the window "
                  f"(need {MIN_ROUNDS}).")
            print("  A model this early is near-random, so every signal measures noise.")
        print("  Re-run this command when it finishes; --force overrides.")
        print("=" * 88)
        if not args.force:
            return 2
        print("  --force given; the numbers below are NOT usable for threshold setting.")
        print()

    report(result)
    try:
        print_combinations(combinations_report(run_dir, from_round))
    except Exception as exc:                      # noqa: BLE001 - never lose the main table
        print()
        print(f"combination analysis unavailable: {type(exc).__name__}: {exc}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"\nfull result -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
