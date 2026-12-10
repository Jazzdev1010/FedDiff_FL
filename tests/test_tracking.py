"""Tests for the tracking layer.

The property that matters most: **tracking must never break a run.** A twelve-hour job on a
shared GPU cannot die because a network call failed, so every wandb path is exercised here
in its broken state as well as its working one.

wandb itself is not installed on the laptop, so these tests use a stub. That is deliberate —
they test *our* error handling, not wandb's behaviour.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import pytest

from feddiff.config import Config, load_config
from feddiff.tracking import Tracker, run_name

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def logger():
    log = logging.getLogger("feddiff.test")
    log.handlers.clear()
    log.addHandler(logging.NullHandler())
    return log


def csv_cfg() -> Config:
    cfg = Config()
    cfg.logging.backend = "csv"
    cfg.experiment.name = "unit"
    return cfg


# --- CSV path --------------------------------------------------------------


def test_rounds_csv_gets_a_header_and_rows(tmp_path, logger):
    tracker = Tracker(csv_cfg(), tmp_path, logger)
    tracker.start(run_name(csv_cfg(), "20260901-000000"))
    tracker.log_round(0, {"test_accuracy": 0.1, "test_loss": 2.3})
    tracker.log_round(1, {"test_accuracy": 0.2, "test_loss": 2.0})

    rows = list(csv.DictReader((tmp_path / "rounds.csv").open(encoding="utf-8")))
    assert [r["round"] for r in rows] == ["0", "1"]
    assert rows[1]["test_accuracy"] == "0.2"


def test_csv_columns_are_fixed_by_the_first_row(tmp_path, logger):
    """A later round with extra keys must not corrupt the file."""
    tracker = Tracker(csv_cfg(), tmp_path, logger)
    tracker.log_round(0, {"a": 1.0})
    tracker.log_round(1, {"a": 2.0, "b": 3.0})   # 'b' has no column

    text = (tmp_path / "rounds.csv").read_text(encoding="utf-8")
    assert text.splitlines()[0] == "round,a"
    rows = list(csv.DictReader(text.splitlines()))
    assert len(rows) == 2
    assert rows[1]["a"] == "2.0"


def test_separation_csv_flattens_by_profile(tmp_path, logger):
    tracker = Tracker(csv_cfg(), tmp_path, logger)
    report = {
        "round": 3,
        "by_profile": {
            "p1_benign": {"count": 40, "mean_concentration": 0.18},
            "p3_attacker": {"count": 20, "mean_concentration": 0.81},
        },
    }
    tracker.log_separation(3, report)
    rows = list(csv.DictReader((tmp_path / "separation.csv").open(encoding="utf-8")))
    assert rows[0]["p1_benign.mean_concentration"] == "0.18"
    assert rows[0]["p3_attacker.mean_concentration"] == "0.81"


def test_none_values_survive_serialisation(tmp_path, logger):
    """separation_report returns None for an all-NaN group — it must not crash the CSV."""
    tracker = Tracker(csv_cfg(), tmp_path, logger)
    tracker.log_separation(0, {"by_profile": {"p1_benign": {"mean_concentration": None}}})
    text = (tmp_path / "separation.csv").read_text(encoding="utf-8")
    assert "p1_benign.mean_concentration" in text


def test_finish_writes_summary_json(tmp_path, logger):
    tracker = Tracker(csv_cfg(), tmp_path, logger)
    tracker.finish({"rounds_completed": 7, "test_accuracy": 0.55})
    payload = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert payload["rounds_completed"] == 7


# --- wandb is optional and must never be fatal -----------------------------


def test_missing_wandb_degrades_to_csv(tmp_path, logger, monkeypatch):
    """backend=both with wandb absent must warn and carry on, not raise."""
    import builtins

    real_import = builtins.__import__

    def no_wandb(name, *args, **kwargs):
        if name == "wandb":
            raise ImportError("no wandb")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_wandb)

    cfg = Config()
    cfg.logging.backend = "both"
    tracker = Tracker(cfg, tmp_path, logger)
    tracker.start("run")                       # must not raise
    tracker.log_round(0, {"test_accuracy": 0.5})
    tracker.finish({"rounds_completed": 1})

    assert (tmp_path / "rounds.csv").exists()  # CSV still worked


def test_a_failing_wandb_log_disables_itself_and_keeps_the_csv(tmp_path, logger):
    """First failure disables wandb for the run; CSV is unaffected."""

    class Exploding:
        url = "http://example.invalid/run"
        summary: dict = {}

        def log(self, *args, **kwargs):
            raise RuntimeError("network down")

        def finish(self):
            pass

    cfg = Config()
    cfg.logging.backend = "both"
    tracker = Tracker(cfg, tmp_path, logger)
    tracker._wandb_run = Exploding()           # simulate a live run that then breaks

    tracker.log_round(0, {"test_accuracy": 0.5})
    assert tracker._wandb_run is None          # disabled after the first failure

    tracker.log_round(1, {"test_accuracy": 0.6})   # must not raise
    rows = list(csv.DictReader((tmp_path / "rounds.csv").open(encoding="utf-8")))
    assert len(rows) == 2


def test_non_numeric_metrics_are_not_sent_to_wandb(tmp_path, logger):
    """wandb.log rejects arbitrary objects; strings like 'strategy' must be CSV-only."""

    class Recording:
        url = None
        summary: dict = {}

        def __init__(self):
            self.calls = []

        def log(self, metrics, step=None):
            self.calls.append(metrics)

        def finish(self):
            pass

    cfg = Config()
    cfg.logging.backend = "both"
    tracker = Tracker(cfg, tmp_path, logger)
    recorder = Recording()
    tracker._wandb_run = recorder

    tracker.log_round(0, {"test_accuracy": 0.5, "strategy": "fedavg", "flag": True})
    assert recorder.calls == [{"test_accuracy": 0.5}]


# --- naming and tags -------------------------------------------------------


def test_run_name_is_readable_and_sortable():
    cfg = load_config(REPO_ROOT / "configs" / "cifar10n_fedavg_baseline.yaml")
    name = run_name(cfg, "20260901-120000")
    assert name == "cifar10n_fedavg_baseline__fedavg__s0__20260901-120000"


def test_tags_capture_the_experiment_grid_axes():
    cfg = load_config(REPO_ROOT / "configs" / "cifar10n_fedavg_baseline.yaml")
    tags = Tracker(cfg, Path("."), logging.getLogger("x"))._tags()
    joined = " ".join(tags)
    for expected in ["dataset:cifar10", "agg:fedavg", "seed:0", "clients:100",
                     "alpha:0.5", "noise:random1", "model:resnet18", "norm:groupnorm"]:
        assert expected in joined
    assert "NON-SCIENTIFIC" not in joined


def test_smoke_runs_are_tagged_non_scientific():
    cfg = load_config(REPO_ROOT / "configs" / "smoke.yaml")
    tags = Tracker(cfg, Path("."), logging.getLogger("x"))._tags()
    assert "NON-SCIENTIFIC" in tags


# --- config validation -----------------------------------------------------


def smoke_config() -> Config:
    """kind=smoke so validate() skips the OPEN-decision check and reaches the
    coherence checks these tests are actually about."""
    cfg = Config()
    cfg.experiment.kind = "smoke"
    return cfg


def test_backend_is_validated(tmp_path):
    cfg = smoke_config()
    cfg.logging.backend = "mlflow"
    with pytest.raises(ValueError, match="logging.backend"):
        cfg.validate()


def test_wandb_mode_is_validated():
    cfg = smoke_config()
    cfg.logging.wandb_mode = "sometimes"
    with pytest.raises(ValueError, match="wandb_mode"):
        cfg.validate()


def test_empty_entity_is_legal_and_means_use_the_default():
    """An empty entity is valid: wandb.init(entity=None) resolves the default.

    This is the robust setting when an organisation entity exists - see D-026. Requiring a
    literal entity would have forced a value that may not exist, which is exactly the
    failure hit on 2026-09-01 (`entity suchismitamaharana2000 not found`).
    """
    cfg = smoke_config()
    cfg.logging.backend = "both"
    cfg.logging.wandb_entity = ""
    cfg.validate()   # must not raise


def test_smoke_config_keeps_wandb_off():
    """Smoke numbers are non-scientific and must not sit beside real runs in the UI."""
    cfg = load_config(REPO_ROOT / "configs" / "smoke.yaml")
    assert cfg.logging.backend == "csv"


def test_baseline_config_uses_both_backends():
    cfg = load_config(REPO_ROOT / "configs" / "cifar10n_fedavg_baseline.yaml")
    assert cfg.logging.backend == "both"
    # The ORGANISATION entity, not the username - see D-026.
    assert cfg.logging.wandb_entity == "suchismitamaharana2000-soongsil-university"


# --- rounds.csv must have exactly one writer -------------------------------
# A sweep produced rounds.csv files in which every real metric was blank, because a
# second writer with different columns went first and fixed the header. csv.DictWriter
# with extrasaction="ignore" then dropped every key of every later row, without error.


def test_append_csv_drops_a_varying_diagnostic_without_complaint(tmp_path):
    """Normal and intended: a strategy reports some diagnostics only in some rounds."""
    from feddiff.tracking import _append_csv

    path = tmp_path / "rounds.csv"
    _append_csv(path, {"round": 1, "test_accuracy": 0.4, "phase": "warmup"})
    _append_csv(path, {"round": 2, "test_accuracy": 0.5})
    _append_csv(path, {"round": 3, "test_accuracy": 0.6, "fednoro": "no_split"})

    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 3
    assert [r["test_accuracy"] for r in rows] == ["0.4", "0.5", "0.6"]


def test_append_csv_raises_when_a_row_shares_no_columns_with_the_header(tmp_path):
    """The bug, pinned. Two writers on one path lose every row the second writes."""
    from feddiff.tracking import _append_csv

    path = tmp_path / "rounds.csv"
    _append_csv(path, {"round": 1, "auc/entropy/p3_vs_p2": 0.95})
    with pytest.raises(ValueError, match="two writers are sharing one file"):
        _append_csv(path, {"test_accuracy": 0.63, "source_class_recall": 0.13})


def test_log_metrics_never_touches_rounds_csv(tmp_path):
    """The separation curves belong in wandb and in their own CSV, not in rounds.csv."""
    from feddiff.config import Config
    from feddiff.tracking import Tracker

    cfg = Config()
    cfg.logging.backend = "csv"          # wandb disabled; only the CSV path can act
    tracker = Tracker(cfg, tmp_path, logging.getLogger("test"))

    tracker.log_metrics(1, {"auc/entropy/p3_vs_p2": 0.95})
    assert not (tmp_path / "rounds.csv").exists(), "log_metrics wrote to rounds.csv"

    tracker.log_round(1, {"test_accuracy": 0.63})
    rows = list(csv.DictReader((tmp_path / "rounds.csv").open(encoding="utf-8")))
    assert rows[0]["test_accuracy"] == "0.63"
