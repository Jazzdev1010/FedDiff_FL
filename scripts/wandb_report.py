#!/usr/bin/env python
"""Push the paper's comparison tables to wandb as one report run.

    python scripts/wandb_report.py --dry-run          # print, log nothing
    python scripts/wandb_report.py                    # upload to wandb
    python scripts/wandb_report.py --name main_table_v1

WHY THIS EXISTS
---------------
Every training run already logs itself to wandb, but nothing logs the thing the paper is
actually made of: ONE table with every method side by side. That comparison has only ever
existed as terminal output from `exclusion_table.py` and a handful of one-off python -c
invocations, which cannot be shown to anybody.

This reads FINISHED run directories off disk and opens a SEPARATE wandb run -- job_type
"report", tagged `report` -- holding the tables and charts. It never touches an existing
wandb run, never writes into `results/`, and never imports the training code, so it is
safe to execute while runs are in progress.

WHAT IT UPLOADS
---------------
    tables/main        every method: utility, attack effect, and who it excluded
    tables/paired      FedDiff against LFighter, seed by seed, on shared seeds only
    tables/auc         threshold-free separation per signal, FedDiff runs only
    charts/*           bar charts of the three columns the contributions rest on

`% of ceiling` is accuracy relative to `a10_control` -- the same federation with the
attack switched off and no defense running. It is the honest denominator: no method can
beat it, and a method scoring high on it while catching nothing (FedNoRo: 98.4 % of
ceiling, 0.0 % detection) is preserving the model by letting the attack through. Accuracy
alone cannot show that; accuracy beside detection can.

AUC IS A FEDDIFF-ONLY COLUMN, AND DELIBERATELY SO
-------------------------------------------------
`separation_signals.csv` exists in every run, including the baselines, but it measures OUR
signals -- `FedDiffBase` computes them as a diagnostic whatever the aggregation method is.
`auc/cluster_margin/p3_vs_p2` on a FedNoRo run says how separable the populations were
under FedNoRo's training dynamics, NOT how well FedNoRo separates them. Putting that in a
cross-method column would be a misreading a reviewer would catch, so the AUC table is
restricted to our own runs and is labelled as a property of the signal.

Last-10-round means throughout, matching every other table in the project. `--at-round`
truncates each run to the same round first, so a 100-round run and a 50-round one are
measured on the same window rather than on rounds 91-100 against rounds 41-50.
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

from scripts.showdown import exclusion, quality, seed_of  # noqa: E402

METHOD_ORDER = ("feddiff", "lfighter", "foolsgold", "fltrust", "fedcorr", "fednoro",
                "fldetector", "trimmed_mean", "contra", "krum", "multikrum", "median",
                "fedavg")


def method_of(run: str) -> str:
    """The aggregation method the run actually used, from its own record.

    Read from `signals/weights_*.json`, which every strategy writes, rather than parsed
    out of the directory name -- a run tagged `a10_feddiff_control` was FedAvg, and that
    mismatch has already cost one wasted analysis.
    """
    for path in sorted(glob.glob(os.path.join(run, "signals", "weights_*.json")))[:1]:
        try:
            with open(path, encoding="utf-8") as handle:
                return str(json.load(handle).get("method", "?"))
        except (OSError, json.JSONDecodeError):
            pass
    return "?"


def rounds_done(run: str) -> int:
    path = os.path.join(run, "rounds.csv")
    if not os.path.exists(path):
        return 0
    try:
        with open(path, encoding="utf-8") as handle:
            return max(0, sum(1 for _ in handle) - 1)
    except OSError:
        return 0


def src_tgt_sd(run: str, tail: int = 10, at_round: int | None = None) -> float:
    """Round-to-round spread of the attack success rate — a defense that oscillates.

    LFighter under a stealthy attack measured sd 0.3099 against a mean of 0.3154: it was
    alternately recovering and deleting the attacked class. A mean alone hides that.
    """
    path = os.path.join(run, "rounds.csv")
    if not os.path.exists(path):
        return float("nan")
    try:
        with open(path, encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except OSError:
        return float("nan")
    if at_round is not None:
        kept = []
        for row in rows:
            try:
                if int(float(row.get("round", "nan"))) <= at_round:
                    kept.append(row)
            except (TypeError, ValueError):
                continue
        if len(kept) < tail:
            return float("nan")
        rows = kept
    values = []
    for row in rows[-tail:]:
        raw = row.get("source_to_target_rate")
        if raw in (None, ""):
            continue
        try:
            value = float(raw)
        except ValueError:
            continue
        if math.isfinite(value):
            values.append(value)
    return float(st.pstdev(values)) if len(values) > 1 else float("nan")


def auc_rows(run: str, tail: int = 10) -> list[tuple[str, float]]:
    """(signal, mean AUC for P3 vs P2) over the last `tail` logged rounds.

    `auc/BEST_p3_vs_p2` has no slash before `p3_vs_p2`, so the suffix filter below
    correctly leaves it out of the per-signal list; it is read separately by the caller.
    """
    path = os.path.join(run, "separation_signals.csv")
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))[-tail:]
    except OSError:
        return []
    if not rows:
        return []
    out = []
    for column in rows[0]:
        if not (column.startswith("auc/") and column.endswith("/p3_vs_p2")):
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
            out.append((column.split("/")[1], float(st.mean(values))))
    out.sort(key=lambda kv: -kv[1])
    return out


def fmt(value: float, places: int = 4) -> float | None:
    """None, never "", for a missing value.

    `wandb.Table` infers each column's type from the rows it is given and then rejects
    anything that does not fit. An empty string makes a numeric column String, and the
    first numeric row after it raises TypeError and takes the whole upload down. None is
    the only blank wandb accepts in a numeric column.
    """
    return None if value is None or not math.isfinite(value) else round(float(value), places)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", nargs="+", default=["results/*a10_*"],
                        help="glob(s) of finished run directories")
    parser.add_argument("--ceiling", default="results/*a10_control",
                        help="the no-attack, no-defense run that sets 100% of ceiling")
    parser.add_argument("--from-round", type=int, default=20)
    parser.add_argument("--min-rounds", type=int, default=25,
                        help="skip runs that never reached this round. An OOM-killed run "
                             "with one round has no data in the measurement window, and "
                             "including it both clutters the table and -- because the "
                             "paired table is keyed on (seed, method) -- can OVERWRITE a "
                             "good run of the same seed with a blank one.")
    parser.add_argument("--paired-feddiff", default="results/*a10_feddiff_s*",
                        help="which FedDiff runs form the paired table. Several runs can "
                             "share a seed at DIFFERENT operating points, and averaging "
                             "across them would compare two configurations rather than "
                             "two methods, so the set is named explicitly.")
    parser.add_argument("--paired-lfighter", default="results/*a10_lfighter_s*")
    parser.add_argument("--at-round", type=int, default=None,
                        help="truncate every run to this round before averaging")
    parser.add_argument("--name", default=None, help="wandb run name")
    parser.add_argument("--project", default=None)
    parser.add_argument("--entity", default=None)
    parser.add_argument("--mode", default=None, choices=["online", "offline", "disabled"])
    parser.add_argument("--dry-run", action="store_true",
                        help="print the tables and upload nothing")
    args = parser.parse_args()

    runs = []
    for pattern in args.runs:
        runs.extend(d for d in sorted(glob.glob(pattern)) if os.path.isdir(d))
    runs = sorted(set(runs))
    if not runs:
        print("no run directories matched", file=sys.stderr)
        return 1

    skipped = [r for r in runs if rounds_done(r) < args.min_rounds]
    runs = [r for r in runs if rounds_done(r) >= args.min_rounds]
    if skipped:
        print(f"skipped {len(skipped)} run(s) under {args.min_rounds} rounds:")
        for r in skipped:
            print(f"  {rounds_done(r):4d} rounds  {os.path.basename(r)}")
    if not runs:
        print("every run was skipped; lower --min-rounds", file=sys.stderr)
        return 1

    # The denominator. Without it "% of ceiling" is meaningless, so say so rather than
    # quietly printing accuracy against an invented 1.0.
    ceiling = float("nan")
    for d in sorted(glob.glob(args.ceiling)):
        value = quality(d, at_round=args.at_round).get("test_accuracy", float("nan"))
        if math.isfinite(value):
            ceiling = value
            break

    main_cols = ["run", "method", "rounds", "accuracy", "pct_of_ceiling",
                 "source_recall", "src_to_tgt", "src_to_tgt_sd",
                 "p3_caught", "p2_excluded", "p1_excluded", "excluded_per_round"]
    main_data = []
    for run in runs:
        q = quality(run, at_round=args.at_round)
        e = exclusion(run, args.from_round, args.at_round)
        acc = q.get("test_accuracy", float("nan"))
        main_data.append([
            os.path.basename(run),
            method_of(run),
            rounds_done(run),
            fmt(acc),
            fmt(100 * acc / ceiling, 1) if math.isfinite(ceiling) and ceiling > 0 else "",
            fmt(q.get("source_class_recall", float("nan"))),
            fmt(q.get("source_to_target_rate", float("nan"))),
            fmt(src_tgt_sd(run, at_round=args.at_round)),
            fmt(100 * e.get("p3", float("nan")), 2),
            fmt(100 * e.get("p2", float("nan")), 2),
            fmt(100 * e.get("p1", float("nan")), 2),
            fmt(e.get("n", float("nan")), 1),
        ])
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    main_data.sort(key=lambda r: (order.get(r[1], 99), r[0]))

    auc_cols = ["run", "signal", "auc_p3_vs_p2"]
    auc_data = []
    for run in runs:
        if method_of(run) != "feddiff":
            continue
        for signal, value in auc_rows(run)[:8]:
            auc_data.append([os.path.basename(run), signal, fmt(value)])

    paired_cols = ["seed", "method", "p3_caught", "p2_excluded", "p1_excluded",
                   "accuracy", "src_to_tgt"]
    by_seed: dict[int, dict[str, list]] = {}
    paired_runs = []
    for pattern in (args.paired_feddiff, args.paired_lfighter):
        paired_runs.extend(d for d in sorted(glob.glob(pattern))
                           if os.path.isdir(d) and rounds_done(d) >= args.min_rounds)
    for run in paired_runs:
        seed, method = seed_of(run), method_of(run)
        if seed is None or method not in ("feddiff", "lfighter"):
            continue
        q = quality(run, at_round=args.at_round)
        e = exclusion(run, args.from_round, args.at_round)
        by_seed.setdefault(seed, {})[method] = [
            seed, method,
            fmt(100 * e.get("p3", float("nan")), 2),
            fmt(100 * e.get("p2", float("nan")), 2),
            fmt(100 * e.get("p1", float("nan")), 2),
            fmt(q.get("test_accuracy", float("nan"))),
            fmt(q.get("source_to_target_rate", float("nan"))),
        ]
    paired_data = []
    for seed in sorted(by_seed):
        # Only seeds where BOTH methods ran: an unpaired seed compares two partitions,
        # not two methods, and with detection spanning 82.7-99.7 % across our own seeds
        # the partition is the dominant term.
        if len(by_seed[seed]) == 2:
            paired_data.extend(by_seed[seed][m] for m in ("feddiff", "lfighter"))

    def show(title: str, columns: list[str], data: list[list]) -> None:
        print(f"\n=== {title}  ({len(data)} rows) ===")
        print("  " + " | ".join(columns))
        for row in data:
            print("  " + " | ".join(str(c) for c in row))

    if args.dry_run:
        print(f"ceiling accuracy: {ceiling:.4f}" if math.isfinite(ceiling)
              else "ceiling accuracy: NOT FOUND -- pct_of_ceiling left blank")
        show("tables/main", main_cols, main_data)
        show("tables/paired", paired_cols, paired_data)
        show("tables/auc", auc_cols, auc_data)
        print("\n--dry-run: nothing uploaded.")
        return 0

    try:
        import wandb
    except ImportError:
        print("wandb is not installed; re-run with --dry-run", file=sys.stderr)
        return 1

    project, entity, mode = args.project, args.entity, args.mode
    if project is None or entity is None or mode is None:
        # Default to the same destination the training runs use, read from the config
        # rather than hardcoded here, so there is one place that owns it.
        try:
            from feddiff.config import load_config
            log_cfg = load_config(
                Path(__file__).resolve().parents[1] / "configs" / "cifar10n_feddiff.yaml"
            ).logging
            project = project or log_cfg.wandb_project
            entity = entity or log_cfg.wandb_entity
            mode = mode or log_cfg.wandb_mode
        except Exception as exc:  # noqa: BLE001 - a report must not need the training deps
            print(f"could not read wandb settings from the config ({type(exc).__name__}: "
                  f"{exc}); pass --project/--entity explicitly", file=sys.stderr)
            return 1

    run = wandb.init(
        entity=entity or None,
        project=project,
        name=args.name or "report",
        job_type="report",
        tags=["report", "paper-table"],
        mode=mode,
        reinit=True,
    )

    main_table = wandb.Table(columns=main_cols, data=main_data)
    payload = {
        "tables/main": main_table,
        "tables/paired": wandb.Table(columns=paired_cols, data=paired_data),
        "tables/auc": wandb.Table(columns=auc_cols, data=auc_data),
    }
    for column, title in (("p2_excluded", "Honest-noisy clients excluded (lower is better)"),
                          ("p3_caught", "Attackers excluded (higher is better)"),
                          ("p1_excluded", "Benign clients excluded (lower is better)"),
                          ("accuracy", "Test accuracy")):
        payload[f"charts/{column}"] = wandb.plot.bar(main_table, "run", column, title=title)
    wandb.log(payload)

    if math.isfinite(ceiling):
        run.summary["ceiling_accuracy"] = round(ceiling, 4)
    run.summary["n_runs"] = len(runs)
    run.summary["at_round"] = args.at_round or "last"
    url = getattr(run, "url", None)
    wandb.finish()
    print(f"\nuploaded {len(main_data)} rows to {url or project}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
