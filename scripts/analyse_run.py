"""Read a finished (or partial) run and draw the figures.

Runs on the laptop — it reads CSV and JSON only, needs no GPU and no torch. That is the
point of D-026's "CSV is the source of truth": pull a run down with scp and every figure
regenerates locally.

    scp -r suchi:~/FedDiff/results/20260901-120000_cifar10n_fedavg_baseline ./results/
    python scripts/analyse_run.py results/20260901-120000_cifar10n_fedavg_baseline

Produces, in <run>/figures/:

    accuracy.png      test accuracy and source-class recall against rounds
    separation.png    the P1/P2/P3 probe curves - the Phase 5 go/no-go figure
    probe_heatmap.png per-class confidence drop per client at the last probed round

The separation figure is the one to look at first. If the P2 and P3 curves for
`mean_concentration` never pull apart, the transition-shape hypothesis (plan.md 4.3) is not
holding on this setup, and that is worth knowing before building the profiler.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROFILE_COLOURS = {
    "p1_benign": "#22567F",
    "p2_noisy": "#8F6410",
    "p3_attacker": "#97302F",
}
PROFILE_LABELS = {
    "p1_benign": "P1 benign",
    "p2_noisy": "P2 honest-noisy",
    "p3_attacker": "P3 attacker",
}


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(value):
    if value in (None, "", "None"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def series(rows: list[dict], column: str) -> tuple[list[float], list[float]]:
    xs, ys = [], []
    for row in rows:
        y = as_float(row.get(column))
        if y is not None:
            xs.append(float(row["round"]))
            ys.append(y)
    return xs, ys


def plot_accuracy(run_dir: Path, rounds: list[dict], out: Path) -> Path | None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for column, label, colour in [
        ("test_accuracy", "test accuracy (clean labels)", "#22567F"),
        ("root_accuracy", "root-set accuracy", "#2C6047"),
        ("source_class_recall", "source-class recall", "#97302F"),
        ("source_to_target_rate", "source -> target rate", "#8F6410"),
    ]:
        xs, ys = series(rounds, column)
        if xs:
            ax.plot(xs, ys, label=label, color=colour, linewidth=1.6)

    ax.set_xlabel("round")
    ax.set_ylabel("value")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.set_title(f"Utility and attack metrics - {run_dir.name}", fontsize=10)
    ax.legend(fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_separation(run_dir: Path, sep_rows: list[dict], out: Path) -> Path | None:
    """The Phase 5 go/no-go figure: do the three profiles separate?"""
    import matplotlib.pyplot as plt

    if not sep_rows:
        return None

    metrics = [
        ("mean_concentration", "concentration  (max drop / total drop)"),
        ("mean_confidence_drop", "mean confidence drop"),
        ("mean_source_class_confidence_drop", "source-class confidence drop"),
    ]
    available = [
        (key, title) for key, title in metrics
        if any(as_float(r.get(f"{p}.{key}")) is not None for p in PROFILE_COLOURS for r in sep_rows)
    ]
    if not available:
        return None

    fig, axes = plt.subplots(len(available), 1, figsize=(8, 3.1 * len(available)), sharex=True)
    if len(available) == 1:
        axes = [axes]

    for ax, (key, title) in zip(axes, available):
        for profile, colour in PROFILE_COLOURS.items():
            xs, ys = series(sep_rows, f"{profile}.{key}")
            if xs:
                ax.plot(xs, ys, label=PROFILE_LABELS[profile], color=colour, linewidth=1.6)
        ax.set_ylabel(title, fontsize=8)
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.legend(fontsize=8, framealpha=0.9)

    axes[-1].set_xlabel("round")
    axes[0].set_title(
        f"Probe separation by TRUE profile - {run_dir.name}\n"
        f"P2 and P3 must pull apart on concentration for the hypothesis to hold",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_probe_heatmap(run_dir: Path, out: Path) -> Path | None:
    """Per-class confidence drop per client, at the last probed round."""
    import matplotlib.pyplot as plt
    import numpy as np

    probes = sorted((run_dir / "signals").glob("probe_*.json"))
    registry_path = run_dir / "client_registry.json"
    if not probes or not registry_path.exists():
        return None

    with probes[-1].open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    with registry_path.open("r", encoding="utf-8") as handle:
        registry = json.load(handle)

    profile_of = {c["client_id"]: c["profile"] for c in registry["clients"]}
    clients = payload["clients"]
    # sort by profile so the three populations form visible bands
    order = sorted(
        range(len(clients)),
        key=lambda i: (
            list(PROFILE_COLOURS).index(profile_of.get(clients[i]["client_id"], "p1_benign"))
            if profile_of.get(clients[i]["client_id"]) in PROFILE_COLOURS else 99,
            clients[i]["client_id"],
        ),
    )
    drops = np.array([clients[i]["confidence_drop"] for i in order])

    fig, ax = plt.subplots(figsize=(9, max(4, len(order) * 0.09)))
    limit = float(np.nanmax(np.abs(drops))) or 1.0
    im = ax.imshow(
        drops, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit,
        interpolation="nearest",
    )
    ax.set_xlabel("class")
    ax.set_ylabel("client (grouped by true profile)")
    ax.set_title(
        f"Per-class confidence drop, round {payload['global']['round']} - {run_dir.name}\n"
        f"an attacker should show one dark column at the source class",
        fontsize=10,
    )
    fig.colorbar(im, ax=ax, label="confidence drop (global - client)")

    for row, i in enumerate(order):
        profile = profile_of.get(clients[i]["client_id"])
        ax.plot(
            -0.8, row, marker="s", markersize=3, clip_on=False,
            color=PROFILE_COLOURS.get(profile, "#64707F"),
        )
    handles = [
        plt.Line2D([], [], marker="s", linestyle="", color=c, label=PROFILE_LABELS[p])
        for p, c in PROFILE_COLOURS.items()
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw figures from a FedDiff run directory.")
    parser.add_argument("run_dir", type=Path, help="e.g. results/20260901-120000_baseline")
    args = parser.parse_args(argv)

    run_dir: Path = args.run_dir
    if not run_dir.is_dir():
        print(f"error: not a directory: {run_dir}", file=sys.stderr)
        return 2

    try:
        import matplotlib

        matplotlib.use("Agg")
    except ImportError:
        print("error: matplotlib is required for this script", file=sys.stderr)
        return 2

    figures = run_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    rounds = read_csv(run_dir / "rounds.csv")
    sep_rows = read_csv(run_dir / "separation.csv")

    if not rounds:
        print(f"warning: no rounds.csv in {run_dir} - was the run started?", file=sys.stderr)

    written = []
    if rounds:
        written.append(plot_accuracy(run_dir, rounds, figures / "accuracy.png"))
    written.append(plot_separation(run_dir, sep_rows, figures / "separation.png"))
    written.append(plot_probe_heatmap(run_dir, figures / "probe_heatmap.png"))

    for path in written:
        if path:
            print(f"wrote {path}")
        else:
            print("skipped a figure (missing inputs)")

    registry = run_dir / "client_registry.json"
    if registry.exists():
        with registry.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)["summary"]
        print("\nclient populations:")
        for profile, stats in summary["by_profile"].items():
            if stats.get("count"):
                print(
                    f"  {profile:<12} n={stats['count']:<4} "
                    f"mean realised noise {stats['mean_realised_noise_rate']:.3f}"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
