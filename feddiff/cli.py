"""Command-line entrypoint: `python -m feddiff --config configs/<name>.yaml`.

This is the only place the pieces are joined. Everything below it — config, federation,
model, strategy, simulation — is independently testable and knows nothing about argv.

Order matters here, and not arbitrarily:

1. **Load and validate the config before touching anything expensive.** A research config
   with an unresolved OPEN decision must fail in under a second, not after a 170 MB
   download and a partition.
2. **Seed before building the federation.** The Dirichlet partition, the profile
   assignment and the flip targets all draw from the global RNG. Seeding afterwards would
   give a different federation on every run while still reporting a fixed seed — the worst
   kind of irreproducibility, because the manifest would look correct.
3. **Create the run directory before the simulation.** The strategy writes into it as it
   goes, and a crash at round 40 should still leave 39 rounds of logs and a manifest
   saying what produced them.
4. **Write the registry ground truth immediately.** Which client is P1, P2 or P3 is the
   answer key for every detection metric. Persist it before the run, so a crashed run is
   still analysable.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from feddiff.config import Config, UnmadeDecisionError, load_config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m feddiff",
        description="Run one FedDiff federated-learning experiment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python -m feddiff --config configs/cifar10n_fedavg_baseline.yaml\n"
            "  python -m feddiff --config configs/cifar10n_lfighter.yaml --set seed=1\n"
            "  python -m feddiff --config configs/cifar10n_fedavg_baseline.yaml --dry-run\n"
        ),
    )
    parser.add_argument("--config", required=True, help="path to a YAML config")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="a.b=value",
        help="override one config field, e.g. --set seed=1 --set federation.num_rounds=5. "
             "Repeatable. Recorded in the manifest.",
    )
    parser.add_argument(
        "--tag", default=None,
        help="suffix for the run directory name (default: experiment.name)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="build config, federation and model, then stop before the simulation. "
             "Catches config and data errors in seconds instead of after the first round.",
    )
    parser.add_argument(
        "--no-download", action="store_true",
        help="fail rather than download the dataset (use once the data is on disk)",
    )
    parser.add_argument(
        "--no-deterministic", action="store_true",
        help="allow cuDNN autotuning on the server side (faster, not bit-reproducible). "
             "Clients are unaffected - they hardcode deterministic=True.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Overrides
# ---------------------------------------------------------------------------


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    """Apply `--set a.b=value` to a loaded config.

    Values are parsed as YAML, so `--set seed=1` gives an int and `--set device=cpu` a
    string. The target field must already exist: a typo like `--set sead=1` raises rather
    than silently attaching an ignored attribute, which would run the wrong experiment and
    record a manifest that looks right.
    """
    if not overrides:
        return cfg

    import yaml

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set expects a.b=value, got {item!r}")
        path, _, raw = item.partition("=")
        parts = path.strip().split(".")
        target: Any = cfg
        for part in parts[:-1]:
            if not hasattr(target, part):
                raise ValueError(f"--set {path}: no config section {part!r}")
            target = getattr(target, part)
        leaf = parts[-1]
        if not hasattr(target, leaf):
            raise ValueError(f"--set {path}: no config field {leaf!r}")
        setattr(target, leaf, yaml.safe_load(raw))
    return cfg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # --- config, before anything expensive ---------------------------------
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"config not found: {config_path}", file=sys.stderr)
        return 2

    try:
        cfg = apply_overrides(load_config(config_path), args.overrides)
        cfg.validate()
    except UnmadeDecisionError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except ValueError as exc:
        print(f"invalid config: {exc}", file=sys.stderr)
        return 3

    # Imported here, not at module scope, so `--help` and a bad config path do not pay
    # for a torch import.
    from feddiff.data.federation import build_federation, save_partition_plot
    from feddiff.federated import app
    from feddiff.models import build_model, count_parameters, output_layer_name
    from feddiff.run import create_run
    from feddiff.seeding import seed_everything
    from feddiff.tracking import Tracker, run_name
    from feddiff.updates import projected_dump_size

    # --- seed BEFORE the federation is built -------------------------------
    # Determinism is a FLAG, not a config field - there is no cfg.simulation.deterministic
    # (assuming there was cost an evening). It only affects the server: every client
    # hardcodes deterministic=True in client.py, so --no-deterministic buys back cuDNN
    # autotuning for server-side evaluation and probing, not for local training.
    seed_everything(cfg.seed, deterministic=not args.no_deterministic)
    if args.no_deterministic:
        log_note = "cuDNN autotuning ON (server side) - this run is not bit-reproducible"
    else:
        log_note = None

    ctx = create_run(cfg, tag=args.tag)
    log = ctx.logger
    log.info("Config: %s", config_path)
    if log_note:
        log.warning(log_note)
    if args.overrides:
        log.info("Overrides: %s", " ".join(args.overrides))
    ctx.write("overrides.json", {"config": str(config_path), "set": args.overrides})

    history: list[dict[str, Any]] = []
    try:
        # --- federation ----------------------------------------------------
        log.info("Building federation (this downloads the dataset on first run)...")
        federation = build_federation(cfg, download=not args.no_download)
        log.info(
            "%d clients, %d classes, root set %d samples",
            federation.num_clients, federation.num_classes, len(federation.root_indices),
        )
        for line in json.dumps(federation.registry.summary(), indent=2).splitlines():
            log.info("  %s", line)

        # The answer key for every detection metric. Written before the run, so a crash
        # still leaves an analysable directory.
        #
        # The name is load-bearing: FedDiff's scorer and scripts/analyse_run.py both look
        # for "client_registry.json" specifically, and both fail SILENTLY if it is absent
        # (an `if path.exists()` guard and a try/except). Writing it as "registry.json"
        # cost the headline P2 false-exclusion metric without a single error message.
        federation.registry.to_json(ctx.run_dir / "client_registry.json")
        save_partition_plot(federation, ctx.run_dir / "partition.png")

        # --- model ---------------------------------------------------------
        model = build_model(cfg)
        # NB the second return value is the OUTPUT-LAYER size, not a trainable count.
        # Nothing in this project is frozen; total is trainable.
        total, output_layer = count_parameters(model)
        classifier = getattr(model, output_layer_name())
        log.info(
            "Model %s: %.2f M parameters, output-layer block %d (%d x %d + bias)",
            cfg.model.arch, total / 1e6, output_layer,
            classifier.in_features, classifier.out_features,
        )

        # Step 7 exit criterion: ~205 MB, not 450 GB (P-002). Worth knowing before a
        # twelve-hour job fills a shared disk, and cheap enough to print every time.
        size = projected_dump_size(
            model,
            num_clients=federation.num_clients,
            num_rounds=cfg.federation.num_rounds or 1,
            output_layer_only=not cfg.dump.full_update,
        )
        log.info(
            "Projected update dump: %.1f GB  (%d clients x %d rounds x %.1f KB, uncompressed)",
            size["gb_total"], federation.num_clients, cfg.federation.num_rounds or 1,
            size["mb_per_update"] * 1024,
        )
        if size["gb_total"] > 50:
            log.warning(
                "Dump exceeds 50 GB. dump.full_update=%s. See DECISIONS.md P-002 - the "
                "output-layer block is 5130 numbers against 11.2 M for the full delta.",
                cfg.dump.full_update,
            )

        if args.dry_run:
            log.info("--dry-run: everything built, stopping before the simulation.")
            log.info("Run directory: %s", ctx.run_dir)
            return 0

        # --- run -----------------------------------------------------------
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        tracker = Tracker(cfg, ctx.run_dir, log)
        tracker.start(run_name(cfg, stamp), extra_config=federation.registry.summary())

        try:
            history = app.run(cfg, model, federation, ctx.run_dir, log, tracker)
        finally:
            tracker.finish(summary=_final_summary(history))

        ctx.write("history.json", history)
        _report(log, history, ctx.run_dir, ctx.scientific)
        return 0

    except KeyboardInterrupt:
        log.warning("Interrupted. Partial results are in %s", ctx.run_dir)
        return 130
    except Exception:
        log.error("Run FAILED:\n%s", traceback.format_exc())
        (ctx.run_dir / "FAILED").write_text(traceback.format_exc(), encoding="utf-8")
        return 1


def _final_summary(history: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not history:
        return None
    last = history[-1]
    return {f"final/{k}": v for k, v in last.items() if isinstance(v, (int, float))}


def _report(log, history: list[dict[str, Any]], run_dir: Path, scientific: bool) -> None:
    if not history:
        log.warning("No rounds completed - nothing to report.")
        return

    last = history[-1]
    log.info("=" * 68)
    log.info("Completed %d round(s). Final round metrics:", len(history))
    for key in sorted(last):
        value = last[key]
        if isinstance(value, float):
            log.info("  %-28s %.4f", key, value)
        elif isinstance(value, (int, str, bool)):
            log.info("  %-28s %s", key, value)
    log.info("Results: %s", run_dir)
    log.info("Figures: python scripts/analyse_run.py %s", run_dir)
    if not scientific:
        log.warning("experiment.kind != research - these numbers are a plumbing test only.")
    log.info("=" * 68)


if __name__ == "__main__":
    raise SystemExit(main())
