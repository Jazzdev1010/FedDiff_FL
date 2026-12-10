"""Run directory, manifest and logging.

Every run gets its own directory under `results/`. The manifest records enough to
reconstruct exactly what produced the numbers: the fully resolved config, the git commit,
the machine, the library versions and the seed.

If the working tree is dirty, that is recorded too — a result produced from uncommitted
code is not reproducible, and the manifest should say so rather than imply otherwise.
"""

from __future__ import annotations

import json
import logging
import platform
import socket
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from feddiff.config import Config, format_config

LOGGER_NAME = "feddiff"


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


def git_provenance() -> dict[str, Any]:
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return {"available": False}
    status = _git("status", "--porcelain")
    return {
        "available": True,
        "commit": commit,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status),
        "dirty_files": status.splitlines() if status else [],
    }


def environment_provenance() -> dict[str, Any]:
    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_version"] = torch.version.cuda
            info["gpu_count"] = torch.cuda.device_count()
            info["gpu_names"] = [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
    except ImportError:
        info["torch"] = None

    try:
        import numpy

        info["numpy"] = numpy.__version__
    except ImportError:
        info["numpy"] = None

    return info


# ---------------------------------------------------------------------------
# Run context
# ---------------------------------------------------------------------------


@dataclass
class RunContext:
    run_dir: Path
    manifest_path: Path
    logger: logging.Logger
    scientific: bool

    def write(self, name: str, payload: Any) -> Path:
        """Write a JSON artefact into the run directory."""
        path = self.run_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)
        return path


def _setup_logger(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    file_handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")
    )
    logger.addHandler(file_handler)

    return logger


def create_run(cfg: Config, tag: str | None = None) -> RunContext:
    """Create the run directory, set up logging, and write the manifest."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    slug = tag or cfg.experiment.name
    run_dir = Path(cfg.logging.results_dir) / f"{stamp}_{slug}"
    run_dir.mkdir(parents=True, exist_ok=True)

    logger = _setup_logger(run_dir)
    scientific = cfg.experiment.kind == "research"

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "scientific": scientific,
        "seed": cfg.seed,
        "config": cfg.to_dict(),
        "git": git_provenance(),
        "environment": environment_provenance(),
    }

    manifest_path = run_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, default=str)

    (run_dir / "config.resolved.yaml").write_text(format_config(cfg), encoding="utf-8")

    logger.info("Run directory: %s", run_dir)

    if not scientific:
        logger.warning(
            "experiment.kind=%s - this run is a PLUMBING TEST. Its numbers are not "
            "scientific and must never appear in the paper.",
            cfg.experiment.kind,
        )

    git = manifest["git"]
    if git.get("available") and git.get("dirty"):
        logger.warning(
            "Working tree is DIRTY (%d uncommitted file(s)). This run is not "
            "reproducible from git alone. Commit before producing paper results.",
            len(git["dirty_files"]),
        )
    elif not git.get("available"):
        logger.warning("No git repository detected - provenance will be incomplete.")

    env = manifest["environment"]
    if cfg.device.startswith("cuda") and not env.get("cuda_available"):
        logger.warning(
            "config requests device=%s but torch.cuda.is_available() is False. "
            "On the DILab server this means the CPU-only PyTorch build is installed.",
            cfg.device,
        )

    if cfg.dump.full_update:
        logger.warning(
            "dump.full_update=true — full model updates will be persisted. Expect tens "
            "to hundreds of GB (see DECISIONS.md P-002). Use only for a short diagnostic run."
        )

    return RunContext(
        run_dir=run_dir,
        manifest_path=manifest_path,
        logger=logger,
        scientific=scientific,
    )


if __name__ == "__main__":
    # `python -m feddiff.run` used to import this module, do nothing and exit 0 — which
    # looks exactly like a successful run that printed no output. This module owns run
    # directories and manifests; it is not the entrypoint.
    raise SystemExit(
        "feddiff.run is the run-directory and manifest module, not the entrypoint.\n"
        "Use:  python -m feddiff --config configs/<name>.yaml"
    )
