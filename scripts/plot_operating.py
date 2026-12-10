#!/usr/bin/env python
"""The operating-point figures: what a band actually costs, measured.

    python scripts/plot_operating.py <run_dir>
    python scripts/plot_operating.py <run_dir> --signal anchor_pair --window 30
    python scripts/plot_operating.py <run_dir> --text          # scorecard only, no plots

WHY THIS EXISTS
---------------
None of the exclusion numbers are in wandb. `strategies.py` sends per-signal separation
AUCs to the tracker and nothing else, so P1/P2/P3 exclusion has always been a post-hoc
read of `signals/weights_*.json`. The operating points are newer still — they exist only
in `offline_signals.py`. There is no panel to screenshot, hence this.

WHY AUC IS NOT THE FIGURE
-------------------------
AUC is a ranking statistic: at 0.997 it says 99.7 % of (attacker, benign) pairs are
ordered correctly. It does NOT say a threshold separates them. On the real run the
attacker scores sit in a 0.09-wide band while benign scores trail a long tail into it, so
converting that AUC to an operating point under the usual equal-variance normal
assumption predicted 3.0 % P1 false exclusion where the measured value is 9.5 % — wrong
by a factor of three, and in the optimistic direction. These figures plot the measured
trade-off instead, which is also the honest thing to put in front of a reviewer.

WHAT IT PRODUCES
----------------
  fig_operating_tradeoff      P1 false exclusion against P3 detection as the band sweeps,
                              with each baseline's single measured point marked. This
                              figure IS the argument: a binary defense is one dot, a
                              ternary one is a curve, and the curve reaches a region the
                              dots cannot.
  fig_operating_distribution  per-profile score distribution with the two quoted bands
                              drawn on it, so a reader can see WHERE the cost comes from.

Both as PDF, matching scripts/make_figures.py in colour, font and column width so the
manuscript's figures look like one set.

The scorecard prints to stdout either way, so this is useful on a machine without
matplotlib — which is how the computation gets tested before it reaches the server.

Ground truth is read for scoring only, after the fact, offline. Nothing here is reachable
from an aggregation decision.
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

from scripts.offline_signals import (  # noqa: E402
    PROFILES,
    build_signals,
    load_attack_pair,
    load_profiles,
    windowed,
)

LABEL = {"p1_benign": "P1 benign", "p2_noisy": "P2 honest-noisy",
         "p3_attacker": "P3 adversarial"}
COLOUR = {"p1_benign": "#2C7A7B", "p2_noisy": "#B7791F", "p3_attacker": "#9B2C2C"}

# IEEEtran single column is 3.5in; double is 7.16in. Same as make_figures.py.
COL, DBL = 3.5, 7.16

# The measured operating point of every baseline, from the alpha=0.5 / N=100 sweep.
# One dot each, because none of them exposes a threshold to sweep: that is the point the
# trade-off figure makes. Keep these in sync with docs/Oct-result.md.
BASELINES = {
    "LFighter":     (0.107, 0.974),
    "FoolsGold":    (0.099, 0.516),
    "FLTrust":      (0.106, 0.258),
    "Multi-Krum":   (0.235, 0.252),
    "FLDetector":   (0.255, 0.189),
    "FedCorr":      (0.413, 0.402),
    "FedNoRo":      (0.034, 0.035),
    "FedDiff (current)": (0.390, 0.668),
}

# What the paper has to hit.
GOALS = {"p1_excluded": 0.02, "p2_excluded": 0.02, "p3_caught": 0.98}


# -- measurement ------------------------------------------------------------


def load_logged_signal(run: str, name: str) -> dict[int, dict[int, float]]:
    """Read a signal the RUN ITSELF logged, from `signals/shape_*.json`.

    Different from `build_signals`, which recomputes candidates offline. This reads what
    the aggregator actually saw, which is the only thing a band can honestly be
    calibrated against.

    The distinction stopped being academic on 20261112-174131_feddiff_d041. The anchored
    signal was calibrated offline on an EARLIER run whose defense was removing attackers,
    so the global model stayed clean. With the band live the attackers were never
    excluded, the global model learned the flip itself, and the class estimator — which
    compares every client against that global model — selected the attack's TARGET class
    instead of its source in all 21 scored rounds. The signal measured on an old run did
    not survive the regime the new band created.

    A signal read from this file has no such gap: it is the number the profiler voted on.
    """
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
            value = row.get(name)
            if value is None:
                continue                      # NaN is written as null; it abstained
            try:
                scores[int(row["client_id"])] = float(value)
            except (KeyError, TypeError, ValueError):
                continue
        if scores:
            out[rnd] = scores
    return out


def pool(series: dict[int, dict[int, float]],
         profiles: dict[int, str],
         from_round: int) -> dict[str, np.ndarray]:
    """All (client, round) scores from `from_round` on, grouped by true profile."""
    bins: dict[str, list[float]] = {p: [] for p in PROFILES}
    for rnd, scores in series.items():
        if rnd < from_round:
            continue
        for client_id, value in scores.items():
            profile = profiles.get(int(client_id))
            if profile in bins and np.isfinite(value):
                bins[profile].append(value)
    return {p: np.array(v, dtype=np.float64) for p, v in bins.items()}


def sweep(pooled: dict[str, np.ndarray], steps: int = 400) -> dict[str, np.ndarray]:
    """Every achievable operating point, as one global band moves across the range.

    A single global threshold, because that is what a band in config.yaml is. A per-round
    quantile would score better and would not be deployable: it presumes the server
    already knows what fraction of the federation is hostile.
    """
    p3, p1, p2 = pooled["p3_attacker"], pooled["p1_benign"], pooled["p2_noisy"]
    if p3.size == 0 or p1.size == 0:
        return {}
    everything = np.concatenate([a for a in (p3, p1, p2) if a.size])
    bands = np.quantile(everything, np.linspace(0.0, 1.0, steps))
    bands = np.unique(np.concatenate([bands, [everything.min() - 1e-9,
                                              everything.max() + 1e-9]]))
    return {
        "band": bands,
        "p3_caught": np.array([(p3 >= b).mean() for b in bands]),
        "p1_excluded": np.array([(p1 >= b).mean() for b in bands]),
        "p2_excluded": np.array([(p2 >= b).mean() for b in bands])
        if p2.size else np.full(len(bands), np.nan),
    }


def point_at_detection(curve: dict[str, np.ndarray], want: float) -> dict:
    """The cheapest band that still catches `want` of the attackers."""
    usable = np.flatnonzero(curve["p3_caught"] >= want)
    index = int(usable[np.argmax(curve["band"][usable])]) if usable.size else 0
    return {k: float(v[index]) for k, v in curve.items()}


def point_at_exclusion(curve: dict[str, np.ndarray], cap: float) -> dict:
    """The most permissive band that keeps P1 false exclusion at or under `cap`."""
    usable = np.flatnonzero(curve["p1_excluded"] <= cap)
    index = int(usable[np.argmin(curve["band"][usable])]) if usable.size else -1
    return {k: float(v[index]) for k, v in curve.items()}


def scorecard(point: dict) -> list[tuple[str, str, float, float, bool]]:
    """One row per requirement: (name, direction, goal, measured, met)."""
    return [
        ("P2 excluded", "<", GOALS["p2_excluded"], point["p2_excluded"],
         point["p2_excluded"] <= GOALS["p2_excluded"]),
        ("P3 caught", ">=", GOALS["p3_caught"], point["p3_caught"],
         point["p3_caught"] >= GOALS["p3_caught"]),
        ("P1 excluded", "<", GOALS["p1_excluded"], point["p1_excluded"],
         point["p1_excluded"] <= GOALS["p1_excluded"]),
    ]


def print_scorecard(title: str, point: dict) -> None:
    print(f"\n{title}")
    print(f"  band {point['band']:.4f}")
    print("  " + "requirement".ljust(16) + "goal".rjust(8) + "measured".rjust(12)
          + "   verdict")
    print("  " + "-" * 50)
    for name, direction, goal, measured, met in scorecard(point):
        print("  " + name.ljust(16)
              + f"{direction} {100 * goal:.0f}%".rjust(8)
              + f"{100 * measured:.1f}%".rjust(12)
              + ("   MET" if met else "   NOT MET"))


# -- figures ----------------------------------------------------------------


def style(plt) -> None:
    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })


def figure_tradeoff(plt, curve: dict, points: dict, signal: str, out_dir: str) -> str:
    """P1 false exclusion against P3 detection, with the baselines as single points."""
    fig, ax = plt.subplots(figsize=(COL, COL * 0.82))

    ax.plot(100 * curve["p1_excluded"], 100 * curve["p3_caught"],
            color=COLOUR["p3_attacker"], lw=1.8, zorder=3,
            label=f"FedDiff + {signal}")

    for name, (p1, p3) in BASELINES.items():
        current = name.startswith("FedDiff")
        ax.scatter(100 * p1, 100 * p3, s=22, zorder=4,
                   marker="D" if current else "o",
                   color="#4A5568" if not current else COLOUR["p2_noisy"],
                   edgecolor="white", linewidth=0.5)
        ax.annotate(name, (100 * p1, 100 * p3), textcoords="offset points",
                    xytext=(4, -6), fontsize=6, color="#2D3748")

    # The target box: everything the paper asks for lives in its lower-left corner.
    ax.axvspan(0, 100 * GOALS["p1_excluded"], ymin=0, ymax=1,
               color=COLOUR["p1_benign"], alpha=0.07, zorder=0)
    ax.axhline(100 * GOALS["p3_caught"], color=COLOUR["p1_benign"],
               lw=0.8, ls="--", zorder=1)
    ax.annotate("target", (100 * GOALS["p1_excluded"], 100 * GOALS["p3_caught"]),
                textcoords="offset points", xytext=(3, 3), fontsize=6.5,
                color=COLOUR["p1_benign"])

    for label, point in points.items():
        ax.scatter(100 * point["p1_excluded"], 100 * point["p3_caught"],
                   s=30, marker="*", color=COLOUR["p3_attacker"], zorder=5)
        ax.annotate(label, (100 * point["p1_excluded"], 100 * point["p3_caught"]),
                    textcoords="offset points", xytext=(5, 2), fontsize=6.5,
                    color=COLOUR["p3_attacker"])

    ax.set_xlabel("P1 benign clients falsely excluded (%)")
    ax.set_ylabel("P3 attackers detected (%)")
    ax.set_xlim(-1, 45)
    ax.set_ylim(-2, 102)
    ax.legend(loc="lower right", frameon=False)
    path = os.path.join(out_dir, "fig_operating_tradeoff.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def figure_distribution(plt, pooled: dict, points: dict, signal: str,
                        out_dir: str) -> str:
    """Where the false exclusion comes from: the overlap, with the bands drawn on it."""
    fig, ax = plt.subplots(figsize=(COL, COL * 0.7))

    everything = np.concatenate([v for v in pooled.values() if v.size])
    low, high = np.percentile(everything, [0.5, 99.5])
    bins = np.linspace(low, high, 60)

    for profile in PROFILES:
        values = pooled[profile]
        if values.size == 0:
            continue
        ax.hist(values, bins=bins, density=True, histtype="stepfilled",
                color=COLOUR[profile], alpha=0.35, lw=0)
        ax.hist(values, bins=bins, density=True, histtype="step",
                color=COLOUR[profile], lw=1.3, label=LABEL[profile])

    for label, point in points.items():
        ax.axvline(point["band"], color="#2D3748", lw=0.9, ls="--")
        ax.annotate(label, (point["band"], ax.get_ylim()[1]),
                    textcoords="offset points", xytext=(2, -8),
                    fontsize=6.5, rotation=90, va="top", color="#2D3748")

    ax.set_xlabel(f"{signal} score (per-round normalised, windowed)")
    ax.set_ylabel("density")
    ax.set_yticks([])
    ax.legend(loc="upper left", frameon=False)
    path = os.path.join(out_dir, "fig_operating_distribution.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


# -- entry point ------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", help="one run directory under results/")
    parser.add_argument("--signal", default="anchor_pair",
                        help="which candidate to plot (default: anchor_pair)")
    parser.add_argument("--window", type=int, default=30,
                        help="trailing-mean window, in rounds")
    parser.add_argument("--normalise", default="mad",
                        help="per-round rescaling: raw, rank or mad")
    parser.add_argument("--from-round", type=int, default=20)
    parser.add_argument("--out", default="figures",
                        help="directory for the PDFs (never the run directory)")
    parser.add_argument("--from-log", action="store_true",
                        help="read the signal from signals/shape_*.json as the run "
                             "logged it, instead of recomputing it offline")
    parser.add_argument("--text", action="store_true",
                        help="scorecard only; skip the figures")
    parser.add_argument("--json", default=None, help="also write the curve here")
    args = parser.parse_args()

    run = args.run.rstrip("/\\")
    profiles = load_profiles(run)

    if args.from_log:
        # Calibrate against what the run logged, not against a recomputation.
        logged = load_logged_signal(run, args.signal)
        if not logged:
            raise SystemExit(
                f"no logged signal {args.signal!r} in {run}/signals/shape_*.json"
            )
        series = {args.signal: logged}
        # The profiler bands the RAW per-round value for every signal except the
        # anchored one. Calibrating a windowed or rescaled version would produce a
        # threshold the live code never applies, which is how D-041's band came to be
        # measured on something the aggregator does not compute.
        if args.window != 1 or args.normalise != "raw":
            print(f"  note: --from-log calibrates what the profiler applies"
                  f" (K=1, raw); ignoring --window {args.window}"
                  f" --normalise {args.normalise}")
            args.window, args.normalise = 1, "raw"
    else:
        series, _ = build_signals(run, load_attack_pair(run))

    if args.signal not in series:
        raise SystemExit(
            f"no signal {args.signal!r} in this run. Available: "
            + ", ".join(sorted(series))
        )

    smoothed = windowed(series[args.signal], args.window, args.normalise,
                        args.from_round)
    pooled = pool(smoothed, profiles, args.from_round)
    curve = sweep(pooled)
    if not curve:
        raise SystemExit("no attackers or no benign clients in this run; nothing to plot")

    points = {
        "A": point_at_detection(curve, GOALS["p3_caught"]),
        "B": point_at_exclusion(curve, GOALS["p1_excluded"]),
    }

    print(f"\nrun       {os.path.basename(run)}")
    print(f"signal    {args.signal}   normalise={args.normalise}  K={args.window}"
          f"  rounds >= {args.from_round}")
    print(f"clients   P1 {pooled['p1_benign'].size}   P2 {pooled['p2_noisy'].size}"
          f"   P3 {pooled['p3_attacker'].size}   (client-rounds)")

    print_scorecard("POINT A - band set to meet the detection goal", points["A"])
    print_scorecard("POINT B - band set to meet the false-exclusion goal", points["B"])

    met = sum(1 for *_, ok in scorecard(points["A"]) if ok)
    print(f"\n  point A meets {met} of 3 requirements;"
          f" point B meets {sum(1 for *_, ok in scorecard(points['B']) if ok)} of 3.")
    print("  No single band meets all three unless one of these rows says otherwise.\n")

    if args.json:
        parent = os.path.dirname(os.path.abspath(args.json))
        os.makedirs(parent, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump({"run": run, "signal": args.signal, "window": args.window,
                       "normalise": args.normalise, "from_round": args.from_round,
                       "points": points,
                       "curve": {k: v.tolist() for k, v in curve.items()}},
                      handle, indent=2)
        print(f"written {args.json}")

    if args.text:
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed here - scorecard printed, figures skipped.")
        print("Run with --text to make that explicit, or install matplotlib.")
        return

    style(plt)
    os.makedirs(args.out, exist_ok=True)
    for path in (figure_tradeoff(plt, curve, points, args.signal, args.out),
                 figure_distribution(plt, pooled, points, args.signal, args.out)):
        print(f"written {path}")
    print()


if __name__ == "__main__":
    main()
