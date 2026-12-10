#!/usr/bin/env python
"""Generate the four P1/P2/P3 comparison figures for the manuscript.

    python scripts/make_figures.py <run_dir> [--out figures/] [--from-round 20]

Reads what a run already writes --- `signals/verdicts_*.json`, `signals/shape_*.json`,
`signals/measures_*.json` and `client_registry.json` --- so no rerun is needed for any
run that has finished.

Produces, as PDF (vector, so it scales in a two-column layout):

  fig_exclusion_over_rounds   P1/P2/P3 exclusion and detection across training
  fig_signal_distributions    per-population violin for each decisive statistic
  fig_auc_by_pair             grouped bars: P3:P2 against P3:P1 for every statistic
  fig_confusion_by_profile    mean off-diagonal That, one heatmap per population

Colours are fixed per population and reused in every figure, so a reader learns the
mapping once. They are distinguishable in greyscale and under the common forms of
colour blindness.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PROFILES = ("p1_benign", "p2_noisy", "p3_attacker")
LABEL = {"p1_benign": "P1 benign", "p2_noisy": "P2 honest-noisy",
         "p3_attacker": "P3 adversarial"}
COLOUR = {"p1_benign": "#2C7A7B", "p2_noisy": "#B7791F", "p3_attacker": "#9B2C2C"}

# statistic -> (file it lives in, display label, does HIGH mean adversarial?)
STATS = {
    "mean_entropy":        ("measures", r"$H(x)$", False),
    "wrong_entropy":       ("measures", r"$\mathrm{WH}$", False),
    "wrong_confidence":    ("measures", r"$\mathrm{WC}$", True),
    "concentration":       ("shape",    r"$\mathrm{Conc}(\widehat{T})$", True),
    "symmetry":            ("shape",    r"$\mathrm{Sym}(\widehat{T})$", True),
    "tcs":                 ("shape",    r"$\mathrm{TCS}$", True),
}

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})

# IEEEtran single column is 3.5in; double is 7.16in.
COL, DBL = 3.5, 7.16


# ---------------------------------------------------------------- loading
def load_registry(run: str) -> dict[int, str]:
    with open(os.path.join(run, "client_registry.json"), encoding="utf-8") as fh:
        payload = json.load(fh)
    return {int(c["client_id"]): str(c["profile"]) for c in payload["clients"]}


def load_rounds(run: str, kind: str) -> dict[int, list[dict]]:
    """kind in {shape, measures, verdicts} -> {round: rows}."""
    out = {}
    for path in sorted(glob.glob(os.path.join(run, "signals", f"{kind}_*.json"))):
        rnd = int(os.path.basename(path).split("_")[1].split(".")[0])
        with open(path, encoding="utf-8") as fh:
            out[rnd] = json.load(fh)
    return out


def pooled_by_profile(run: str, truth: dict[int, str], from_round: int
                      ) -> dict[str, dict[str, list[float]]]:
    """{statistic: {profile: [values pooled over rounds and clients]}}."""
    cache = {k: load_rounds(run, k) for k in ("shape", "measures")}
    out = {s: {p: [] for p in PROFILES} for s in STATS}

    for stat, (kind, _label, _hi) in STATS.items():
        for rnd, rows in cache[kind].items():
            if rnd < from_round:
                continue
            # measures_*.json may be {client_id: {...}} or a list of row dicts
            items = rows.items() if isinstance(rows, dict) else (
                (r.get("client_id"), r) for r in rows)
            for cid, row in items:
                if cid is None or not isinstance(row, dict):
                    continue
                prof = truth.get(int(cid))
                val = row.get(stat)
                if prof in out[stat] and isinstance(val, (int, float)):
                    if np.isfinite(val):
                        out[stat][prof].append(float(val))
    return out


# ---------------------------------------------------------------- figures
def fig_exclusion(run: str, truth: dict[int, str], out_dir: str) -> None:
    """Exclusion and detection by true population, across rounds."""
    verdicts = load_rounds(run, "verdicts")
    rounds, p1, p2, p3 = [], [], [], []

    for rnd in sorted(verdicts):
        payload = verdicts[rnd]
        clients = payload.get("clients", payload if isinstance(payload, list) else [])
        tab = defaultdict(lambda: defaultdict(int))
        for c in clients:
            prof = truth.get(int(c["client_id"]))
            if prof:
                tab[prof][c["verdict"]] += 1
        if not tab:
            continue
        total = {p: sum(tab[p].values()) or 1 for p in PROFILES}
        rounds.append(rnd)
        p1.append(100 * tab["p1_benign"]["adversarial"] / total["p1_benign"])
        p2.append(100 * tab["p2_noisy"]["adversarial"] / total["p2_noisy"])
        p3.append(100 * tab["p3_attacker"]["adversarial"] / total["p3_attacker"])

    fig, ax = plt.subplots(figsize=(COL, 2.4))
    ax.plot(rounds, p3, color=COLOUR["p3_attacker"], lw=1.8,
            label="P3 detected (want high)")
    ax.plot(rounds, p1, color=COLOUR["p1_benign"], lw=1.8, ls="--",
            label="P1 wrongly excluded (want low)")
    ax.plot(rounds, p2, color=COLOUR["p2_noisy"], lw=1.8, ls=":",
            label="P2 wrongly excluded (want low)")

    ax.fill_between(rounds, p1, p2, color=COLOUR["p1_benign"], alpha=0.08)
    ax.set_xlabel("round")
    ax.set_ylabel("\\% of population excluded")
    ax.set_ylim(-3, 103)
    ax.legend(loc="center right", frameon=False)
    ax.grid(axis="y", lw=0.4, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "fig_exclusion_over_rounds.pdf"))
    plt.close(fig)
    print("  fig_exclusion_over_rounds.pdf")


def fig_distributions(pooled: dict, out_dir: str) -> None:
    """Violin per population, one panel per statistic."""
    stats = [s for s in STATS if any(pooled[s][p] for p in PROFILES)]
    n = len(stats)
    fig, axes = plt.subplots(1, n, figsize=(DBL, 2.1), sharey=False)
    axes = np.atleast_1d(axes)

    for ax, stat in zip(axes, stats):
        data = [pooled[stat][p] for p in PROFILES]
        parts = ax.violinplot(data, showmedians=True, widths=0.8)
        for body, prof in zip(parts["bodies"], PROFILES):
            body.set_facecolor(COLOUR[prof])
            body.set_alpha(0.65)
            body.set_edgecolor("none")
        for key in ("cmedians", "cmins", "cmaxes", "cbars"):
            if key in parts:
                parts[key].set_color("#333333")
                parts[key].set_linewidth(0.8)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["P1", "P2", "P3"])
        ax.set_title(STATS[stat][1])
        ax.grid(axis="y", lw=0.4, alpha=0.3)

    fig.savefig(os.path.join(out_dir, "fig_signal_distributions.pdf"))
    plt.close(fig)
    print("  fig_signal_distributions.pdf")


def auc(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) + 0.5 P(a == b), via Mann-Whitney U. NaN if either side is empty."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([a, b]))) + 1.0
    u = ranks[:a.size].sum() - a.size * (a.size + 1) / 2.0
    return float(u / (a.size * b.size))


def fig_auc(pooled: dict, out_dir: str) -> None:
    """Grouped bars: P3:P2 against P3:P1, the blind spot made visible."""
    rows = []
    for stat, (_k, label, high_is_adv) in STATS.items():
        sign = 1.0 if high_is_adv else -1.0
        p1 = sign * np.array(pooled[stat]["p1_benign"], float)
        p2 = sign * np.array(pooled[stat]["p2_noisy"], float)
        p3 = sign * np.array(pooled[stat]["p3_attacker"], float)
        rows.append((label, auc(p3, p2), auc(p3, p1)))
    rows.sort(key=lambda r: -(r[1] if np.isfinite(r[1]) else 0))

    labels = [r[0] for r in rows]
    v32 = [r[1] for r in rows]
    v31 = [r[2] for r in rows]
    y = np.arange(len(rows))

    fig, ax = plt.subplots(figsize=(COL, 0.34 * len(rows) + 0.9))
    ax.barh(y - 0.2, v32, height=0.38, color=COLOUR["p2_noisy"], label="P3 vs P2")
    ax.barh(y + 0.2, v31, height=0.38, color=COLOUR["p1_benign"], label="P3 vs P1")
    ax.axvline(0.5, color="#666666", lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("per-round AUC")
    ax.set_xlim(0.4, 1.02)
    ax.invert_yaxis()
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="x", lw=0.4, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "fig_auc_by_pair.pdf"))
    plt.close(fig)
    print("  fig_auc_by_pair.pdf")


def fig_confusion(run: str, truth: dict[int, str], out_dir: str,
                  from_round: int) -> None:
    """Mean off-diagonal That per population. Needs raw matrices on disk."""
    paths = sorted(glob.glob(os.path.join(run, "signals", "confusion_*.json")))
    if not paths:
        print("  fig_confusion_by_profile: SKIPPED "
              "(no signals/confusion_*.json - raw matrices are not persisted yet)")
        return

    acc = {p: [] for p in PROFILES}
    for path in paths:
        rnd = int(os.path.basename(path).split("_")[1].split(".")[0])
        if rnd < from_round:
            continue
        with open(path, encoding="utf-8") as fh:
            rows = json.load(fh)
        for cid, mat in rows.items():
            prof = truth.get(int(cid))
            if prof:
                acc[prof].append(np.asarray(mat, float))

    present = [p for p in PROFILES if acc[p]]
    if not present:
        print("  fig_confusion_by_profile: SKIPPED (no matrices matched the registry)")
        return

    means = {p: np.mean(acc[p], axis=0) for p in present}
    for m in means.values():
        np.fill_diagonal(m, 0.0)
    vmax = max(float(m.max()) for m in means.values()) or 1.0

    fig, axes = plt.subplots(1, len(present), figsize=(DBL, 2.5))
    axes = np.atleast_1d(axes)
    for ax, prof in zip(axes, present):
        im = ax.imshow(means[prof], cmap="magma_r", vmin=0, vmax=vmax)
        ax.set_title(LABEL[prof], color=COLOUR[prof])
        ax.set_xlabel("predicted")
        ax.set_xticks(range(means[prof].shape[0]))
        ax.set_yticks(range(means[prof].shape[0]))
        ax.tick_params(length=0)
    axes[0].set_ylabel("true class")
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02,
                 label="off-diagonal mass")
    fig.savefig(os.path.join(out_dir, "fig_confusion_by_profile.pdf"))
    plt.close(fig)
    print("  fig_confusion_by_profile.pdf")


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--from-round", type=int, default=20,
                    help="ignore earlier rounds; before this the model is undertrained")
    args = ap.parse_args()

    if not os.path.isdir(args.run):
        print(f"no such run: {args.run}", file=sys.stderr)
        return 1
    os.makedirs(args.out, exist_ok=True)

    truth = load_registry(args.run)
    counts = defaultdict(int)
    for p in truth.values():
        counts[p] += 1
    print(f"run: {os.path.basename(args.run)}")
    print("  populations: " + "  ".join(f"{LABEL[p]} {counts[p]}" for p in PROFILES))

    pooled = pooled_by_profile(args.run, truth, args.from_round)
    fig_exclusion(args.run, truth, args.out)
    fig_distributions(pooled, args.out)
    fig_auc(pooled, args.out)
    fig_confusion(args.run, truth, args.out, args.from_round)
    print(f"written to {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
