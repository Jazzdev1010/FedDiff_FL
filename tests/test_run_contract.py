"""Guards for the contracts that connect the entry point to everything downstream.

These are all silent-failure bugs found in one audit. None raised, none failed a test,
and each would have quietly degraded a real run:

* the run directory writes a file under one name and two readers look for another,
  both behind `if exists()` guards;
* a second entry point drifts from the first;
* stateful defenses miss the warm-up rounds because their state lives inside a call that
  warm-up skips.

The theme is that everything here fails by doing nothing, so nothing catches it except a
test that asserts the two halves agree.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def source(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


# --- the registry filename -------------------------------------------------


REGISTRY_READERS = ["feddiff/federated/feddiff.py", "scripts/analyse_run.py"]


def test_the_entrypoint_writes_the_registry_filename_the_readers_expect():
    """One name, or the headline metric vanishes without a word.

    FedDiff's scorer guards on `if registry_path.exists()` and swallows the miss; the
    analysis script does the same. Writing `registry.json` instead of
    `client_registry.json` cost the P2 false-exclusion rate on a live run and produced
    no error, no warning, and no empty file to notice.
    """
    # String CONSTANTS, not raw text - the comment above the call explains the old name
    # and would match a substring search.
    literals = {
        node.value for node in ast.walk(ast.parse(source("feddiff/cli.py")))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert "client_registry.json" in literals, "cli.py must write client_registry.json"
    assert "registry.json" not in literals, "the old name must not linger as a real path"

    for reader in REGISTRY_READERS:
        assert "client_registry.json" in source(reader), f"{reader} reads a different name"


# --- one entry point -------------------------------------------------------


def test_main_py_is_a_shim_and_does_not_duplicate_the_pipeline():
    """Two entry points drift. This one already had.

    main.py may forward to feddiff.cli. It must not build a federation or run the
    simulation itself, because the moment it does the two paths can disagree again.
    """
    tree = ast.parse(source("main.py"))
    called = {
        node.func.attr if isinstance(node.func, ast.Attribute) else
        node.func.id if isinstance(node.func, ast.Name) else ""
        for node in ast.walk(tree) if isinstance(node, ast.Call)
    }
    for forbidden in ("build_federation", "build_model", "create_run"):
        assert forbidden not in called, f"main.py still calls {forbidden}; it must delegate"


def test_the_shim_translates_the_old_seed_flag():
    from main import translate

    assert translate(["--config", "x", "--seed", "7"]) == ["--config", "x", "--set", "seed=7"]
    assert translate(["--seed=7"]) == ["--set", "seed=7"]
    assert translate(["--config", "x", "--dry-run"]) == ["--config", "x", "--dry-run"]


def test_the_shim_still_answers_help():
    result = subprocess.run(
        [sys.executable, "main.py", "--help"],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0
    assert "--set" in result.stdout


# --- warm-up must not starve stateful defenses -----------------------------


def test_select_and_weight_is_called_every_round_including_warmup():
    """FoolsGold, CONTRA and FLDetector keep their state inside select_and_weight.

    When warm-up skipped the call, they began accumulating at round 6 with the first five
    rounds missing - not the published method, and silent. Meanwhile TCS observed from
    round 1 via the probe, so the two halves of D-025 disagreed with each other.

    The fix is to always call it and discard the weights during warm-up. This pins the
    shape of that fix: the call must not sit inside the warm-up conditional.
    """
    tree = ast.parse(source("feddiff/federated/strategies.py"))
    aggregate = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "aggregate_fit"
    )

    calls_inside_an_if = {
        node.func.attr
        for branch in ast.walk(aggregate) if isinstance(branch, ast.If)
        for node in ast.walk(branch)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "select_and_weight" not in calls_inside_an_if, (
        "select_and_weight is inside a conditional in aggregate_fit - stateful defenses "
        "will miss the rounds that branch skips"
    )

    calls_anywhere = {
        node.func.attr
        for node in ast.walk(aggregate)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "select_and_weight" in calls_anywhere
    assert "discard_round_decision" in calls_anywhere, (
        "warm-up must clear per-round state stashed for combine()"
    )


def test_every_strategy_holding_per_round_state_clears_it():
    """A strategy that stashes state for combine() must override the hook.

    FedDiff keeps `_per_class` between select_and_weight and combine. During warm-up that
    matrix would otherwise be applied together with sample-count scalars - neither FedAvg
    nor FedDiff, and no error either way.
    """
    pytest.importorskip("torch", reason="laptop is edit-only")
    pytest.importorskip("flwr")
    from feddiff.federated.feddiff import FedDiff
    from feddiff.federated.strategies import FedDiffBase

    assert FedDiff.discard_round_decision is not FedDiffBase.discard_round_decision

    # and the base hook must be a harmless no-op
    assert FedDiffBase.discard_round_decision(object()) is None


def test_history_defenses_accumulate_inside_select_and_weight():
    """Documents WHY the call above must be unconditional.

    If this ever stops being true the coupling has moved, and the guard above is
    protecting nothing.
    """
    text = source("feddiff/federated/advanced.py")
    assert "self.accumulate(client_ids, blocks)" in text
    assert "_HistoryDefense" in text
