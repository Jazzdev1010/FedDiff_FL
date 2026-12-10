"""Put finished runs side by side, and say what each one actually contains.

    python scripts/compare_runs.py                    # every cifar10n run
    python scripts/compare_runs.py results/A results/B

The inventory columns matter as much as the metrics. A run started before a signal
existed cannot have that signal's files, and several of the measures cannot be
reconstructed afterwards - `measures_*.json` needs a forward pass with each client's FULL
weights, and the dumps keep only the output-layer block (P-002). So "0 measures" means
"re-run required", not "look harder".

The Step 7 gate is the baseline/control comparison at the bottom. An absolute
source-class recall proves nothing on its own: an undertrained model has poor recall
everywhere, and dog->cat is the commonest natural confusion in CIFAR-10 while 40% of
clients carry human labels for it. The attack's effect is the DIFFERENCE.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

METRICS = [
    ("test_accuracy", "test acc"),
    ("root_accuracy", "root acc"),
    ("source_class_recall", "src recall"),
    ("source_to_target_rate", "src->tgt"),
    ("n_rejected", "rejected"),
]


def read_rounds(run_dir: Path) -> list[dict]:
    path = run_dir / "rounds.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def inventory(run_dir: Path) -> dict:
    signals = run_dir / "signals"
    return {
        "measures": len(list(signals.glob("measures_*.json"))) if signals.exists() else 0,
        "shape": len(list(signals.glob("shape_*.json"))) if signals.exists() else 0,
        "probe": len(list(signals.glob("probe_*.json"))) if signals.exists() else 0,
        "verdicts": len(list(signals.glob("verdicts_*.json"))) if signals.exists() else 0,
        "dumps": len(list((run_dir / "updates").glob("round_*"))) if (run_dir / "updates").exists() else 0,
        "registry": (run_dir / "client_registry.json").exists(),
        "failed": (run_dir / "FAILED").exists(),
    }


def pace(run_dir: Path) -> tuple[float | None, int]:
    """(seconds per round, rounds seen), from the mtimes of the per-round signal files.

    Uses the last ten rounds only: round 1 carries the dataset check and the federation
    build, and including it makes a short timing run look far slower than it is.
    """
    files = sorted((run_dir / "signals").glob("shape_*.json"))
    if len(files) < 3:
        return None, len(files)
    recent = files[-min(10, len(files)):]
    span = recent[-1].stat().st_mtime - recent[0].stat().st_mtime
    per_round = span / (len(recent) - 1)
    # Under a second a round is not a real federated run - it is files copied, restored
    # from a backup, or written by a fixture. Reporting it as a pace would be worse than
    # reporting nothing, because someone would plan a schedule around it.
    if per_round < 1.0:
        return None, len(files)
    return per_round, len(files)


def method_of(run_dir: Path) -> str:
    manifest = run_dir / "manifest.json"
    if not manifest.exists():
        return "?"
    try:
        with manifest.open(encoding="utf-8") as handle:
            cfg = json.load(handle).get("config", {})
        return str(cfg.get("aggregation", {}).get("method", "?"))
    except (OSError, json.JSONDecodeError):
        return "?"


def as_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def describe(run_dir: Path) -> dict | None:
    rounds = read_rounds(run_dir)
    inv = inventory(run_dir)
    final = rounds[-1] if rounds else {}
    return {
        "dir": run_dir,
        "method": method_of(run_dir),
        "n_rounds": len(rounds),
        "final": final,
        "inv": inv,
    }


def print_run(info: dict) -> None:
    inv = info["inv"]
    print("=" * 74)
    status = "FAILED" if inv["failed"] else f"{info['n_rounds']} rounds"
    print(f"{info['dir'].name}   [{info['method']}]   {status}")
    if not info["n_rounds"]:
        print("   no rounds.csv - the run never completed a round")
        return

    for key, label in METRICS:
        value = info["final"].get(key)
        number = as_float(value)
        shown = f"{number:.4f}" if number is not None else (value or "-")
        print(f"   {label:<12} {shown}")

    print(
        f"   files        probe {inv['probe']}  shape {inv['shape']}  "
        f"measures {inv['measures']}  verdicts {inv['verdicts']}  dumps {inv['dumps']}"
    )
    seconds, _ = pace(info["dir"])
    if seconds:
        print(
            f"   pace         {seconds / 60:.2f} min/round"
            f"   -> {seconds * 100 / 3600:.1f} h for a 100-round run"
        )
    if not inv["registry"]:
        print("   MISSING client_registry.json  ->  python scripts/backfill_registry.py")
    if inv["measures"] == 0:
        print("   no FlipDiffer measures (run predates them; cannot be backfilled)")


def gate(runs: list[dict]) -> None:
    """The Step 7 comparison: attacked run against the no-attack control."""
    candidates = [r for r in runs if "noattack" not in r["dir"].name and r["n_rounds"]]
    controls = [r for r in runs if "noattack" in r["dir"].name and r["n_rounds"]]
    control = max(controls, key=lambda r: r["dir"].name) if controls else None

    # Pick the attacked run that is actually COMPARABLE, not just the first one sorted.
    # The first version took `next(...)`, which picked a 96-round run over a finished
    # 100-round one purely because its timestamp sorted earlier - and then compared it
    # against a 100-round control, so part of every difference was four extra rounds of
    # training rather than the attack.
    attacked = None
    if candidates:
        target = control["n_rounds"] if control else None
        attacked = max(
            candidates,
            key=lambda r: (r["n_rounds"] == target, r["n_rounds"], r["dir"].name),
        )

    print("=" * 74)
    if not (attacked and control):
        print("STEP 7 GATE: need one attacked run AND one noattack_control run.")
        if not control:
            print("  missing the control - run configs/cifar10n_noattack_control.yaml")
        return

    print(f"STEP 7 GATE   attacked={attacked['dir'].name}")
    print(f"              control ={control['dir'].name}")
    if attacked["n_rounds"] != control["n_rounds"]:
        print(
            f"  WARNING: {attacked['n_rounds']} rounds vs {control['n_rounds']} - "
            f"compare at the same round or the difference is partly just training time"
        )

    print(f"\n  {'metric':<24}{'attacked':>12}{'control':>12}{'difference':>14}")
    for key, label in METRICS[:4]:
        a = as_float(attacked["final"].get(key))
        c = as_float(control["final"].get(key))
        if a is None or c is None:
            continue
        print(f"  {label:<24}{a:>12.4f}{c:>12.4f}{a - c:>+14.4f}")

    recall_a = as_float(attacked["final"].get("source_class_recall"))
    recall_c = as_float(control["final"].get("source_class_recall"))
    rate_a = as_float(attacked["final"].get("source_to_target_rate"))
    rate_c = as_float(control["final"].get("source_to_target_rate"))
    acc_a = as_float(attacked["final"].get("test_accuracy"))
    acc_c = as_float(control["final"].get("test_accuracy"))

    print("\n  reading:")
    if recall_a is not None and recall_c is not None:
        drop = recall_c - recall_a
        verdict = "ATTACK WORKS" if drop > 0.20 else "WEAK OR NO EFFECT"
        print(f"    source-class recall falls {drop:+.3f} because of the attack -> {verdict}")
        if drop <= 0.20:
            print("      the attack config is not doing what it should; every defense")
            print("      comparison downstream would be measuring nothing")
    if rate_a is not None and rate_c is not None:
        print(
            f"    of the {rate_a:.3f} source->target rate, {rate_c:.3f} is NATURAL "
            f"dog/cat confusion; {rate_a - rate_c:+.3f} is the attackers"
        )
    if acc_a is not None and acc_c is not None:
        if abs(acc_a - acc_c) < 0.05:
            print(f"    overall accuracy barely moves ({acc_a - acc_c:+.3f}) - correctly targeted")
        else:
            print(f"    overall accuracy moves {acc_a - acc_c:+.3f} - larger than a targeted")
            print("      attack should cause; check the attack is not degrading everything")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path, help="run directories (default: all cifar10n runs)")
    parser.add_argument("--results", type=Path, default=REPO / "results")
    args = parser.parse_args(argv)

    if args.runs:
        dirs = [d if d.is_absolute() else Path.cwd() / d for d in args.runs]
    else:
        dirs = sorted(d for d in args.results.glob("*cifar10n_*") if d.is_dir())

    if not dirs:
        print(f"no run directories found under {args.results}", file=sys.stderr)
        return 1

    runs = [describe(d) for d in dirs]
    for info in runs:
        print_run(info)
    gate([r for r in runs if r["n_rounds"]])
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
