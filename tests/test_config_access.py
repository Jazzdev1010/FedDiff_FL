"""Every `cfg.<field>` the code reads must actually exist on Config.

This exists because of a real failure. `cli.py` read `cfg.simulation.deterministic`, which
was never a config field — invented while writing the entrypoint. Nothing caught it:

* the config dataclasses do not error on a missing attribute until it is read,
* the read happens after the torch imports, so the laptop skips that path entirely,
* and the CLI unit tests all return before reaching it (`--help`, bad path, unmade
  decision).

So the bug survived a green suite on two machines and surfaced only when the researcher
ran it on the server. It is a one-line typo class with a very long feedback loop, which is
exactly what a static check is for.

This walks the AST rather than executing anything, so it runs on the laptop and covers the
torch-only paths the laptop can never execute.

**Alias tracking is the part that makes it usable.** The codebase habitually writes
`cfg = self.cfg.aggregation` and then `cfg.damage_floor`. A checker that ignored the
rebinding reported 14 false positives on the first run — and a guard that cries wolf gets
switched off, so it follows the aliases instead.
"""

from __future__ import annotations

import ast
import dataclasses
import textwrap
from pathlib import Path

import pytest

from feddiff.config import Config

REPO = Path(__file__).resolve().parents[1]

# Modules that receive a Config and read fields off it.
MODULES = [
    "feddiff/cli.py",
    "feddiff/run.py",
    "feddiff/tracking.py",
    "feddiff/federated/app.py",
    "feddiff/federated/client.py",
    "feddiff/federated/feddiff.py",
    "feddiff/federated/strategies.py",
    "feddiff/federated/defenses.py",
    "feddiff/federated/advanced.py",
    "feddiff/data/federation.py",
    "feddiff/models/__init__.py",
]

# Names that are Config methods, not fields.
METHODS = {"cfg.to_dict", "cfg.validate"}


def _chain(node: ast.AST) -> tuple[str, list[str]] | None:
    """Unwind `a.b.c` into ("a", ["b", "c"]). None if not rooted at a plain name."""
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    return cur.id, list(reversed(parts))


def _rooted(root: str, parts: list[str], aliases: dict[str, str]) -> str | None:
    """Resolve a chain to a dotted path under `cfg.`, following aliases.

    Handles the three forms the codebase uses:
      cfg.a.b                -> cfg.a.b
      self.cfg.a.b           -> cfg.a.b
      local = self.cfg.x     -> local.b becomes cfg.x.b
    """
    if root in aliases:
        return ".".join([aliases[root], *parts]) if parts else aliases[root]
    if root == "self" and parts and parts[0] == "cfg":
        return ".".join(["cfg", *parts[1:]])
    return None


SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)


def _scope_nodes(scope: ast.AST):
    """Every node in this scope, NOT descending into nested function bodies.

    This matters. An earlier version used plain `ast.walk`, so the module-level pass
    reached inside every function and inherited their local `cfg = self.cfg.logging`
    rebindings. Two functions aliasing `cfg` to different sections then fought over one
    alias map, and whichever ast.walk visited last won — giving both false positives and,
    worse, false negatives.
    """
    stack = [scope]
    while stack:
        node = stack.pop()
        yield node
        for child in ast.iter_child_nodes(node):
            if isinstance(child, SCOPE_NODES) and child is not scope:
                continue                      # its own scope, handled separately
            stack.append(child)


def config_paths(tree: ast.AST) -> set[str]:
    """Every config field chain read anywhere in the module, alias-aware."""
    found: set[str] = set()

    # One alias map per scope, which is enough here because these modules never rebind
    # `cfg` to two different sections within one function.
    scopes: list[ast.AST] = [tree] + [
        n for n in ast.walk(tree) if isinstance(n, SCOPE_NODES)
    ]

    for scope in scopes:
        aliases: dict[str, str] = {"cfg": "cfg"}

        # first pass: learn the aliases
        for sub in _scope_nodes(scope):
            if not isinstance(sub, (ast.Assign, ast.AnnAssign)):
                continue
            targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
            if len(targets) != 1 or not isinstance(targets[0], ast.Name) or sub.value is None:
                continue
            chain = _chain(sub.value)
            if chain is None:
                continue
            resolved = _rooted(chain[0], chain[1], aliases)
            if resolved is not None:
                aliases[targets[0].id] = resolved

        # second pass: collect the reads
        for sub in _scope_nodes(scope):
            if not isinstance(sub, ast.Attribute):
                continue
            chain = _chain(sub)
            if chain is None:
                continue
            resolved = _rooted(chain[0], chain[1], aliases)
            if resolved and resolved != "cfg":
                found.add(resolved)

    # ast.walk visits inner nodes too, so `cfg.a.b` also yields `cfg.a`. Keep only maximal
    # chains: a prefix always resolves when the full path does, so reporting it is noise.
    return {p for p in found if not any(q != p and q.startswith(p + ".") for q in found)}


def resolves(dotted: str) -> bool:
    """Does `cfg.a.b` name a real attribute reachable from a default Config?"""
    target: object = Config()
    for part in dotted.split(".")[1:]:
        if not hasattr(target, part):
            return False
        target = getattr(target, part)
    return True


@pytest.mark.parametrize("module", MODULES)
def test_every_config_field_read_by_this_module_exists(module: str):
    path = REPO / module
    if not path.exists():
        pytest.skip(f"{module} not present")

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    missing = sorted(p for p in config_paths(tree) if p not in METHODS and not resolves(p))

    assert not missing, (
        f"{module} reads config fields that do not exist on Config:\n"
        + "\n".join(f"  {m}" for m in missing)
        + "\n\nEither add the field to feddiff/config.py (and record the decision in "
          "DECISIONS.md), or fix the reference. A missing field raises AttributeError at "
          "runtime, often only on the server."
    )


# --- the checker's own tests ----------------------------------------------
# A guard that always passes is worse than no guard.


def test_it_catches_the_bug_that_caused_this_file():
    tree = ast.parse("x = cfg.simulation.deterministic")
    assert config_paths(tree) == {"cfg.simulation.deterministic"}
    assert not resolves("cfg.simulation.deterministic")


def test_it_accepts_a_real_field():
    tree = ast.parse("x = cfg.simulation.num_gpus_per_client")
    assert all(resolves(p) for p in config_paths(tree))


def test_it_follows_a_rebound_alias():
    """`cfg = self.cfg.aggregation` then `cfg.method` is cfg.aggregation.method."""
    src = "def f(self):\n    cfg = self.cfg.aggregation\n    return cfg.method\n"
    assert "cfg.aggregation.method" in config_paths(ast.parse(src))


def test_it_still_catches_a_bad_field_behind_an_alias():
    src = "def f(self):\n    cfg = self.cfg.aggregation\n    return cfg.not_a_field\n"
    paths = config_paths(ast.parse(src))
    assert "cfg.aggregation.not_a_field" in paths
    assert not resolves("cfg.aggregation.not_a_field")


def test_it_reads_self_cfg_directly():
    src = "def f(self):\n    return self.cfg.experiment.name\n"
    assert "cfg.experiment.name" in config_paths(ast.parse(src))


def test_it_reports_only_maximal_chains():
    """`cfg.a.b` must not also be reported as `cfg.a`, or the output is unreadable."""
    paths = config_paths(ast.parse("x = cfg.logging.backend"))
    assert paths == {"cfg.logging.backend"}


def test_two_functions_with_different_aliases_do_not_contaminate_each_other():
    """The scoping bug this checker had on its second draft.

    With plain ast.walk, the module pass inherited both functions' rebindings and the
    last one visited won - so one function's fields were resolved against the other's
    section. That produces false NEGATIVES as well as false alarms.
    """
    src = textwrap.dedent(
        """
        def a(self):
            cfg = self.cfg.logging
            return cfg.backend

        def b(self):
            cfg = self.cfg.aggregation
            return cfg.method
        """
    )
    paths = config_paths(ast.parse(src))
    assert "cfg.logging.backend" in paths
    assert "cfg.aggregation.method" in paths
    assert all(resolves(p) for p in paths)


def test_config_is_constructible_with_no_arguments():
    """The checker instantiates Config(); if that ever needs arguments it silently dies."""
    assert dataclasses.is_dataclass(Config())
