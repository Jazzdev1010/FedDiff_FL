"""Experiment tracking: CSV always, Weights & Biases optionally.

DECISIONS.md D-026 (supersedes D-024).

Design rule: **CSV is the source of truth, wandb is a view.** Every number that reaches the
paper is written to disk first. wandb is for watching a run and drawing graphs, and it is
never allowed to affect whether a run completes — a twelve-hour job must not die because a
network call failed. Every wandb call is therefore wrapped, and the first failure disables
the integration for the rest of the run with one warning.

Server outbound internet is unverified as of writing. `logging.wandb_mode: "offline"` writes
to a local `wandb/` directory that can be synced later from a machine with connectivity:

    wandb sync results/<run>/wandb/offline-run-*

What gets logged where:

  per-round scalars      -> CSV + wandb   (accuracy, loss, source-class recall, ...)
  per-profile separation -> CSV + wandb   (the P1/P2/P3 curves — the graphs that matter)
  per-client probe rows  -> JSON on disk; wandb Tables only every `wandb_table_every`
                            rounds, because 100 clients x 100 rounds of C-vectors is a lot
                            of payload for very little visual value.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from feddiff.config import Config


class Tracker:
    """CSV + optional wandb. Safe to use unconditionally."""

    def __init__(self, cfg: Config, run_dir: Path, logger) -> None:
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.logger = logger
        self._wandb = None
        self._wandb_run = None
        self._wandb_failed = False
        self._rounds_csv = self.run_dir / "rounds.csv"
        self._separation_csv = self.run_dir / "separation.csv"

    # -- lifecycle -------------------------------------------------------

    @property
    def wandb_enabled(self) -> bool:
        return self.cfg.logging.backend in ("wandb", "both")

    def start(self, run_name: str, extra_config: dict[str, Any] | None = None) -> None:
        if not self.wandb_enabled:
            self.logger.info("Tracking: CSV only")
            return

        try:
            import wandb
        except ImportError:
            self.logger.warning(
                "logging.backend=%s but wandb is not installed. Falling back to CSV. "
                "Add `wandb` to environment.yml, or set backend: csv.",
                self.cfg.logging.backend,
            )
            self._wandb_failed = True
            return

        cfg = self.cfg.logging
        payload = self.cfg.to_dict()
        if extra_config:
            payload.update(extra_config)

        try:
            self._wandb = wandb
            self._wandb_run = wandb.init(
                entity=cfg.wandb_entity or None,
                project=cfg.wandb_project,
                name=run_name,
                # Group replicates of the same experiment so seeds sit together.
                group=self.cfg.experiment.name,
                # job_type is the aggregation method, so defenses are easy to compare.
                job_type=self.cfg.aggregation.method,
                tags=self._tags(),
                notes=self.cfg.experiment.notes or None,
                config=payload,
                mode=cfg.wandb_mode,
                dir=str(self.run_dir),
                reinit=True,
            )
            url = getattr(self._wandb_run, "url", None)
            self.logger.info(
                "Tracking: CSV + wandb (%s) %s",
                cfg.wandb_mode,
                url or f"entity={cfg.wandb_entity} project={cfg.wandb_project}",
            )
            if self.cfg.experiment.kind != "research":
                # A smoke run's numbers must never be mistaken for results, including in
                # the wandb UI where they sit next to real ones.
                self.logger.warning(
                    "wandb run tagged NON-SCIENTIFIC (experiment.kind=%s)",
                    self.cfg.experiment.kind,
                )
        except Exception as exc:  # noqa: BLE001 - tracking must never break a run
            self.logger.warning(
                "wandb init failed (%s: %s). Continuing with CSV only. "
                "If the server has no outbound internet, set logging.wandb_mode: offline "
                "and `wandb sync` the run later.",
                type(exc).__name__,
                exc,
            )
            self._wandb = None
            self._wandb_run = None
            self._wandb_failed = True

    def finish(self, summary: dict[str, Any] | None = None) -> None:
        if summary:
            path = self.run_dir / "summary.json"
            with path.open("w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2, default=str)
        if self._wandb_run is None:
            return
        try:
            if summary:
                for key, value in _flatten(summary, prefix="final").items():
                    self._wandb_run.summary[key] = value
            self._wandb_run.finish()
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("wandb finish failed (%s). Results on disk are unaffected.", exc)
        finally:
            self._wandb_run = None

    # -- logging ---------------------------------------------------------

    def log_round(self, round_idx: int, metrics: dict[str, Any]) -> None:
        """Per-round scalars. CSV first, then wandb."""
        row = {"round": round_idx, **metrics}
        _append_csv(self._rounds_csv, row)
        self._to_wandb({k: v for k, v in metrics.items() if _numeric(v)}, round_idx)

    def log_metrics(self, round_idx: int, metrics: dict[str, Any]) -> None:
        """Scalars for wandb ONLY. Nothing here reaches rounds.csv.

        rounds.csv is the source of truth (D-026) and every downstream reader assumes
        one row per round with a stable schema. A caller that wants a CSV writes its
        own; it does not borrow this one. Adding a second writer with different columns
        cost a whole sweep - the first row written fixed the header, and every real
        metrics row afterwards had all of its keys dropped.
        """
        self._to_wandb({k: v for k, v in metrics.items() if _numeric(v)}, round_idx)

    def log_separation(self, round_idx: int, report: dict[str, Any]) -> None:
        """Per-profile separation statistics — the P1/P2/P3 comparison curves.

        Flattened as `sep/<profile>/<metric>` so wandb draws all three profiles on one
        chart. This is the plot that answers the Phase 5 go/no-go question.
        """
        flat: dict[str, float] = {}
        row: dict[str, Any] = {"round": round_idx}
        for profile, stats in report.get("by_profile", {}).items():
            for key, value in stats.items():
                column = f"{profile}.{key}"
                row[column] = value
                if _numeric(value):
                    flat[f"sep/{profile}/{key}"] = float(value)
        _append_csv(self._separation_csv, row)
        self._to_wandb(flat, round_idx)

    def log_probe_table(self, round_idx: int, probe) -> None:
        """Per-client probe vectors as a wandb Table, on a slow cadence.

        The per-client detail always lives in `<run>/signals/probe_*.json`; this is only for
        eyeballing it in the UI. `logging.wandb_table_every: 0` disables it.
        """
        every = self.cfg.logging.wandb_table_every
        if self._wandb_run is None or every <= 0 or round_idx % every != 0:
            return
        try:
            columns = [
                "client_id", "worst_class", "concentration",
                "mean_conf_drop", "source_class_conf_drop",
            ]
            source = self.cfg.attack.source_class if self.cfg.attack.enabled else None
            data = []
            conc = probe.concentration()
            for i, client_id in enumerate(probe.client_ids):
                data.append([
                    int(client_id),
                    int(probe.confidence_drop[i].argmax()),
                    None if conc[i] != conc[i] else float(conc[i]),  # NaN check
                    float(probe.confidence_drop[i].mean()),
                    float(probe.confidence_drop[i][source]) if source is not None else None,
                ])
            table = self._wandb.Table(columns=columns, data=data)
            self._wandb_run.log({"probe/clients": table}, step=round_idx)
        except Exception as exc:  # noqa: BLE001
            self._disable_wandb("probe table", exc)

    def log_artifact(self, path: Path, name: str, artifact_type: str = "figure") -> None:
        """Attach a file (e.g. the partition heatmap) to the wandb run."""
        if self._wandb_run is None or not Path(path).exists():
            return
        try:
            self._wandb_run.log({name: self._wandb.Image(str(path))})
        except Exception as exc:  # noqa: BLE001
            self._disable_wandb(f"artifact {name}", exc)

    # -- internals -------------------------------------------------------

    def _to_wandb(self, metrics: dict[str, float], step: int) -> None:
        if self._wandb_run is None or not metrics:
            return
        try:
            self._wandb_run.log(metrics, step=step)
        except Exception as exc:  # noqa: BLE001
            self._disable_wandb("log", exc)

    def _disable_wandb(self, what: str, exc: Exception) -> None:
        self.logger.warning(
            "wandb %s failed (%s: %s). Disabling wandb for the rest of this run; "
            "CSV and JSON on disk are unaffected.",
            what, type(exc).__name__, exc,
        )
        self._wandb_run = None
        self._wandb_failed = True

    def _tags(self) -> list[str]:
        """Tags that make a large experiment grid searchable in the UI."""
        cfg = self.cfg
        tags = [
            f"dataset:{cfg.data.dataset}",
            f"agg:{cfg.aggregation.method}",
            f"seed:{cfg.seed}",
            f"clients:{cfg.federation.num_clients}",
        ]
        if cfg.partition.alpha is not None:
            tags.append(f"alpha:{cfg.partition.alpha}")
        if cfg.data.cifar_n_variant:
            tags.append(f"noise:{cfg.data.cifar_n_variant}")
        if cfg.populations.p3_attacker is not None:
            tags.append(f"attackers:{cfg.populations.p3_attacker:g}")
        if cfg.model.arch:
            tags.append(f"model:{cfg.model.arch}")
        tags.append(f"norm:{cfg.model.norm_layer}")
        if cfg.experiment.kind != "research":
            tags.append("NON-SCIENTIFIC")
        return tags


def run_name(cfg: Config, stamp: str) -> str:
    """Readable, sortable run name: experiment + method + seed."""
    return f"{cfg.experiment.name}__{cfg.aggregation.method}__s{cfg.seed}__{stamp}"


def _numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _flatten(payload: dict, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in payload.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(_flatten(value, name))
        elif _numeric(value):
            out[name] = float(value)
    return out


def _append_csv(path: Path, row: dict[str, Any]) -> None:
    """Append a row, writing the header on first use.

    Columns are fixed by the first row, and a later row's extra keys are dropped rather
    than misaligning the file. That is correct for the normal case: per-round diagnostics
    genuinely vary, since a strategy reports "no_split" only in the rounds where it
    happens.

    It is NOT correct when every key is dropped. That means the writer and the file
    disagree entirely - two different writers sharing one path - and the row is lost in
    full. The docstring here used to claim such a case was "logged by the caller";
    nothing logged it, and a sweep produced rounds.csv files in which every real metric
    was blank. Now it raises.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    if exists:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
        fieldnames = header or list(row)
        known = set(fieldnames) & set(row)
        if row and not known:
            raise ValueError(
                f"{path.name}: none of this row's columns {sorted(row)[:4]}... appear in "
                f"the header {fieldnames[:4]}... - two writers are sharing one file and "
                f"the row would be silently lost. Give the second writer its own file."
            )
    else:
        fieldnames = list(row)

    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)
