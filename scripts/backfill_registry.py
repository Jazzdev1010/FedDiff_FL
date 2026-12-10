"""Write client_registry.json into runs that are missing it.

    python scripts/backfill_registry.py              # every run that needs it
    python scripts/backfill_registry.py results/A    # just this one

WHY THIS EXISTS
---------------
Two entry points once disagreed about the filename: `main.py` wrote
`client_registry.json`, `feddiff/cli.py` wrote `registry.json`. FedDiff's scorer and
`scripts/analyse_run.py` both read the former, both behind `exists()` guards - so runs
launched through the newer path lost the P2 false-exclusion rate silently. Fixed in the
code; this repairs the runs made before the fix.

HOW IT IS SAFE
--------------
The registry is rebuilt from the run's OWN `config.resolved.yaml` at the run's own seed,
and `build_federation` is deterministic given both. So the reconstruction is the exact
federation that ran, not an approximation of it. If the config or the seed is missing the
run is skipped rather than guessed at.

An existing `client_registry.json` is never overwritten. The whole value of this file is
that it is the answer key, and silently replacing one would be the worst possible failure
mode - every detection metric would still compute, against the wrong truth.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def needs_backfill(run_dir: Path) -> bool:
    return (
        (run_dir / "config.resolved.yaml").exists()
        and not (run_dir / "client_registry.json").exists()
    )


def backfill(run_dir: Path) -> bool:
    from feddiff.config import load_config
    from feddiff.data.federation import build_federation

    cfg = load_config(run_dir / "config.resolved.yaml")
    # download=False: the data is already on disk, and a backfill must never reach the
    # network - a silent re-download would also silently change nothing, but it would
    # make a repair look like a fetch failure on a machine without outbound access.
    federation = build_federation(cfg, download=False)
    federation.registry.to_json(run_dir / "client_registry.json")

    summary = federation.registry.summary()
    counts = {p: s["count"] for p, s in summary["by_profile"].items() if s["count"]}
    print(f"  wrote {run_dir / 'client_registry.json'}")
    print(f"        seed={cfg.seed}  clients={federation.num_clients}  {counts}")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--results", type=Path, default=REPO / "results")
    args = parser.parse_args(argv)

    if args.runs:
        dirs = [d if d.is_absolute() else Path.cwd() / d for d in args.runs]
    else:
        dirs = sorted(d for d in args.results.glob("*") if d.is_dir())

    todo = [d for d in dirs if needs_backfill(d)]
    skipped = [d for d in dirs if (d / "client_registry.json").exists()]

    if skipped:
        print(f"{len(skipped)} run(s) already have a registry - left untouched")
    if not todo:
        print("nothing to backfill")
        return 0

    print(f"{len(todo)} run(s) need a registry:")
    failures = 0
    for run_dir in todo:
        print(f"- {run_dir.name}")
        try:
            backfill(run_dir)
        except Exception as exc:                     # noqa: BLE001 - report and continue
            failures += 1
            print(f"  FAILED: {type(exc).__name__}: {exc}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
