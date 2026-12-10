"""Tests for the command-line entrypoint.

These exist because of a real failure: `python -m feddiff.run --config <file>` imported a
module with no `__main__` block, did nothing, and exited 0. It looked like a successful
run that happened to print nothing, and the first FL run of the project was silently
never executed.

So the load-bearing tests here are the ones that check a *wrong* invocation is loud:
`test_the_old_wrong_command_fails_loudly`, `test_missing_config_is_an_error`, and
`test_a_typo_in_set_is_rejected`.

All of this runs on the laptop: `cli.main` defers its torch imports until after config
validation, so the argument and config paths are testable without torch or Flower.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from feddiff.cli import apply_overrides, parse_args
from feddiff.config import load_config

REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / "configs" / "cifar10n_fedavg_baseline.yaml"


# --- argument parsing ------------------------------------------------------


def test_config_is_required():
    with pytest.raises(SystemExit):
        parse_args([])


def test_set_is_repeatable():
    args = parse_args(["--config", "x.yaml", "--set", "seed=1", "--set", "device=cpu"])
    assert args.overrides == ["seed=1", "device=cpu"]


def test_flags_default_off():
    args = parse_args(["--config", "x.yaml"])
    assert args.dry_run is False
    assert args.no_download is False
    assert args.overrides == []


# --- overrides -------------------------------------------------------------


def test_override_sets_a_top_level_field():
    cfg = apply_overrides(load_config(BASELINE), ["seed=7"])
    assert cfg.seed == 7


def test_override_sets_a_nested_field():
    cfg = apply_overrides(load_config(BASELINE), ["federation.num_rounds=3"])
    assert cfg.federation.num_rounds == 3


def test_override_parses_types_rather_than_storing_strings():
    """`--set seed=1` must give an int, or arithmetic on it silently misbehaves."""
    cfg = apply_overrides(load_config(BASELINE), ["seed=1", "device=cpu", "dump.full_update=true"])
    assert cfg.seed == 1 and isinstance(cfg.seed, int)
    assert cfg.device == "cpu"
    assert cfg.dump.full_update is True


def test_a_typo_in_set_is_rejected():
    """A silently-ignored override would run one experiment and record another."""
    with pytest.raises(ValueError, match="no config field 'sead'"):
        apply_overrides(load_config(BASELINE), ["sead=1"])


def test_a_typo_in_a_set_section_is_rejected():
    with pytest.raises(ValueError, match="no config section 'federatoin'"):
        apply_overrides(load_config(BASELINE), ["federatoin.num_rounds=3"])


def test_set_without_an_equals_sign_is_rejected():
    with pytest.raises(ValueError, match="expects a.b=value"):
        apply_overrides(load_config(BASELINE), ["seed 1"])


# --- exit codes ------------------------------------------------------------


def run_cli(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "feddiff", *argv],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )


def test_missing_config_is_an_error():
    result = run_cli("--config", "configs/does_not_exist.yaml")
    assert result.returncode == 2
    assert "config not found" in result.stderr


def test_an_unmade_decision_refuses_to_run(tmp_path):
    """The decision gate must hold at the CLI, not only in the library.

    The incomplete config is built here. This test used to point at
    `configs/cifar10n_feddiff.yaml` because that file had unset thresholds; D-036
    calibrated them, so the CLI stopped refusing and **started training instead** —
    the test ran a real federation for its full 120-second timeout, wrote a results
    directory, and failed on the timeout rather than on the assertion. A test that
    asserts a refusal must construct what is being refused, or it eventually asserts
    nothing and costs GPU time to do it.
    """
    raw = yaml.safe_load((REPO / "configs" / "cifar10n_feddiff.yaml").read_text())
    raw["aggregation"].pop("entropy_hi")      # `entropy` votes, so its band is required
    config = tmp_path / "incomplete.yaml"
    config.write_text(yaml.safe_dump(raw))

    result = run_cli("--config", str(config))
    assert result.returncode == 3
    assert "leaves decisions unmade" in result.stderr
    assert "entropy_hi" in result.stderr


def test_help_works_without_torch():
    """--help must not pay for a torch import, or it is useless on the laptop."""
    result = run_cli("--help")
    assert result.returncode == 0
    assert "--dry-run" in result.stdout


def test_the_old_wrong_command_fails_loudly():
    """`python -m feddiff.run` used to exit 0 having done nothing at all.

    That is the worst possible failure: it is indistinguishable from a run that
    succeeded quietly. It must now say what to type instead.
    """
    result = subprocess.run(
        [sys.executable, "-m", "feddiff.run", "--config", str(BASELINE)],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode != 0
    assert "not the entrypoint" in result.stderr
    assert "python -m feddiff --config" in result.stderr
