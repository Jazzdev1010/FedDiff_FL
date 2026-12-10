"""Tests for the config layer.

The point of these is not coverage — it is to lock in the behaviour that stops an
unchosen hyperparameter reaching a result.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from feddiff.config import Config, UnmadeDecisionError, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


# --- the shipped configs ---------------------------------------------------


def test_smoke_config_loads_and_validates():
    cfg = load_config(REPO_ROOT / "configs" / "smoke.yaml")
    cfg.validate()
    assert cfg.experiment.kind == "smoke"
    assert cfg.device == "cpu"


def test_template_config_loads_but_refuses_to_run():
    """The template is deliberately full of nulls — it must not be runnable."""
    cfg = load_config(REPO_ROOT / "configs" / "_template.yaml")
    with pytest.raises(UnmadeDecisionError):
        cfg.validate()


# --- the guard rail --------------------------------------------------------


def test_research_config_rejects_unmade_decisions(tmp_path):
    path = write(tmp_path, """
        experiment:
          name: partial
          kind: research
        data:
          dataset: cifar10
    """)
    cfg = load_config(path)
    with pytest.raises(UnmadeDecisionError) as excinfo:
        cfg.validate()
    message = str(excinfo.value)
    # It must name the fields and point at DECISIONS.md.
    assert "model.arch" in message
    assert "O-001" in message
    assert "DECISIONS.md" in message


def test_smoke_config_skips_the_decision_check(tmp_path):
    path = write(tmp_path, """
        experiment:
          name: bare
          kind: smoke
        attack:
          enabled: false
    """)
    load_config(path).validate()  # must not raise


# --- coherence -------------------------------------------------------------


def test_populations_must_sum_to_one(tmp_path):
    path = write(tmp_path, """
        experiment: {name: bad, kind: smoke}
        populations: {p1_benign: 0.5, p2_noisy: 0.3, p3_attacker: 0.3}
    """)
    with pytest.raises(ValueError, match="must sum to 1.0"):
        load_config(path).validate()


def test_clients_per_round_cannot_exceed_num_clients(tmp_path):
    path = write(tmp_path, """
        experiment: {name: bad, kind: smoke}
        federation: {num_clients: 10, clients_per_round: 20, num_rounds: 5}
    """)
    with pytest.raises(ValueError, match="exceeds"):
        load_config(path).validate()


def test_source_and_target_class_must_differ(tmp_path):
    path = write(tmp_path, """
        experiment: {name: bad, kind: smoke}
        attack: {enabled: true, source_class: 3, target_class: 3, flip_rate: 1.0}
    """)
    with pytest.raises(ValueError, match="must differ"):
        load_config(path).validate()


def test_attack_classes_must_be_within_range(tmp_path):
    path = write(tmp_path, """
        experiment: {name: bad, kind: smoke}
        model: {arch: simple_cnn, num_classes: 10}
        attack: {enabled: true, source_class: 5, target_class: 42, flip_rate: 1.0}
    """)
    with pytest.raises(ValueError, match="outside"):
        load_config(path).validate()


def test_cifar10_with_p2_clients_requires_an_annotator_set(tmp_path):
    """O-010: the CIFAR-10N variant is the P2 natural noise level, so it must be chosen."""
    path = write(tmp_path, """
        experiment: {name: needs-variant, kind: research}
        data: {dataset: cifar10}
        populations: {p1_benign: 0.4, p2_noisy: 0.4, p3_attacker: 0.2}
    """)
    with pytest.raises(UnmadeDecisionError) as excinfo:
        load_config(path).validate()
    assert "data.cifar_n_variant" in str(excinfo.value)
    assert "O-010" in str(excinfo.value)


def test_baseline_research_config_is_fully_resolved():
    """The CIFAR-10N baseline must have every decision made — it is a real experiment."""
    cfg = load_config(REPO_ROOT / "configs" / "cifar10n_fedavg_baseline.yaml")
    cfg.validate()  # must not raise
    assert cfg.experiment.kind == "research"
    # D-019 / D-020 / D-021 — locked so a later edit cannot silently drift the baseline
    assert cfg.model.arch == "resnet18"
    assert cfg.model.norm_layer == "groupnorm"
    assert (cfg.train.optimizer, cfg.train.lr, cfg.train.momentum) == ("sgd", 0.01, 0.9)
    assert (cfg.train.batch_size, cfg.train.local_epochs) == (32, 3)
    # D-013 / D-014 / D-015 / D-016 / D-017 / D-018
    assert cfg.federation.num_clients == cfg.federation.clients_per_round == 100
    assert cfg.partition.alpha == 0.5
    assert cfg.data.cifar_n_variant == "random1"
    assert (cfg.attack.source_class, cfg.attack.target_class) == (5, 3)
    assert cfg.root_set.size == 100


def test_norm_layer_is_validated(tmp_path):
    path = write(tmp_path, """
        experiment: {name: bad, kind: smoke}
        model: {norm_layer: layernorm}
    """)
    with pytest.raises(ValueError, match="norm_layer"):
        load_config(path).validate()


def test_arch_is_validated(tmp_path):
    path = write(tmp_path, """
        experiment: {name: bad, kind: smoke}
        model: {arch: vgg16}
    """)
    with pytest.raises(ValueError, match="arch"):
        load_config(path).validate()


def test_optimizer_is_validated(tmp_path):
    path = write(tmp_path, """
        experiment: {name: bad, kind: smoke}
        train: {optimizer: rmsprop}
    """)
    with pytest.raises(ValueError, match="optimizer"):
        load_config(path).validate()


def test_groupnorm_is_the_default(tmp_path):
    """D-021: BatchNorm must be opted into, never inherited by accident."""
    assert Config().model.norm_layer == "groupnorm"


def test_cifar_n_variant_is_checked(tmp_path):
    path = write(tmp_path, """
        experiment: {name: bad, kind: smoke}
        data: {dataset: cifar10, cifar_n_variant: nonsense}
    """)
    with pytest.raises(ValueError, match="cifar_n_variant"):
        load_config(path).validate()


# --- typo protection -------------------------------------------------------


def test_unknown_key_is_rejected(tmp_path):
    """A silently ignored typo in a config is a data-integrity bug."""
    path = write(tmp_path, """
        experiment: {name: typo, kind: smoke}
        train: {learning_rate: 0.01}
    """)
    with pytest.raises(ValueError, match="unknown key"):
        load_config(path)


def test_unknown_top_level_key_is_rejected(tmp_path):
    path = write(tmp_path, """
        experiment: {name: typo, kind: smoke}
        federatino: {num_clients: 10}
    """)
    with pytest.raises(ValueError, match="unknown top-level key"):
        load_config(path)


# --- defaults --------------------------------------------------------------


def test_dump_defaults_exclude_full_updates():
    """P-002: full update dumps would be 90-900 GB. They must be opt-in."""
    assert Config().dump.full_update is False
    assert Config().dump.output_layer is True


# --- the control run -------------------------------------------------------


REPO = Path(__file__).resolve().parents[1]


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in d.items():
        if isinstance(value, dict):
            out.update(_flatten(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def test_the_control_differs_from_the_baseline_in_exactly_one_field():
    """A control that has drifted is not a control.

    cifar10n_noattack_control exists so "the attack works" can be checked as a
    DIFFERENCE rather than asserted from an absolute number. Two confounds make the
    attacked run uninterpretable alone: an undertrained model has poor recall on every
    class, and dog->cat is also the commonest natural CIFAR-10 confusion while 40% of
    clients carry human CIFAR-10N labels.

    That comparison is only valid while the two configs are identical apart from the
    attack. Editing one and forgetting the other would break it silently - nothing would
    error, the numbers would just stop meaning what the paper says they mean.
    """
    baseline = load_config(REPO / "configs" / "cifar10n_fedavg_baseline.yaml")
    control = load_config(REPO / "configs" / "cifar10n_noattack_control.yaml")

    flat_baseline = _flatten(baseline.to_dict())
    flat_control = _flatten(control.to_dict())
    assert set(flat_baseline) == set(flat_control)

    differing = {
        key for key in flat_baseline
        if flat_baseline[key] != flat_control[key]
        # prose, not settings
        and key not in {"experiment.name", "experiment.notes"}
    }
    assert differing == {"attack.flip_rate"}, (
        f"control and baseline differ in {sorted(differing)}; expected only attack.flip_rate"
    )


def test_the_control_neutralises_the_attack_without_removing_the_attackers():
    """flip_rate 0.0, NOT enabled: false and NOT p3_attacker: 0.0.

    Both alternatives were tried and are wrong:

    * `enabled: false` passes attack=None into build_client_labels, whose P3 branch
      raises "P3 clients require an attack specification". The config validates
      cleanly and dies at federation-build time - a config-only test does not catch it.
    * `p3_attacker: 0.0` changes the population split, so the Dirichlet partition and
      every client's data change with it. That is exactly the confound a control is
      supposed to remove.
    """
    control = load_config(REPO / "configs" / "cifar10n_noattack_control.yaml")
    control.validate()
    baseline = load_config(REPO / "configs" / "cifar10n_fedavg_baseline.yaml")

    assert control.attack.flip_rate == 0.0
    assert control.attack.enabled is True, "enabled: false raises in the P3 branch"

    # the population split must NOT change - same clients, same partition
    assert control.populations.p1_benign == baseline.populations.p1_benign
    assert control.populations.p2_noisy == baseline.populations.p2_noisy
    assert control.populations.p3_attacker == baseline.populations.p3_attacker
    assert control.populations.p3_attacker > 0
    assert control.seed == baseline.seed


def test_feddiff_refuses_unmade_decisions_even_in_smoke_mode():
    """Smoke mode exists so a plumbing test can run before anything is calibrated, and
    it skips the OPEN-decision check to allow that.

    FedDiff has to be the exception. Its thresholds are not values that merely affect
    the science - the code cannot execute without them. A smoke sweep skipped this check
    and FedDiff died with "'<' not supported between instances of 'float' and
    'NoneType'", which is a confusing way to learn that a decision was unmade.

    The threshold is unset HERE rather than relying on the shipped config to be
    incomplete. It used to be, which is what this test was written against; D-036
    calibrated all fourteen thresholds and the config became complete, so the test
    silently stopped exercising the gate and nobody noticed until the suite was next
    run in full. A test of a refusal has to create the thing being refused.
    """
    cfg = load_config(REPO / "configs" / "cifar10n_feddiff.yaml")
    cfg.experiment.kind = "smoke"
    cfg.aggregation.entropy_hi = None        # `entropy` votes, so its band is required
    with pytest.raises(UnmadeDecisionError):
        cfg.validate()


def test_the_shipped_feddiff_config_is_complete():
    """The counterpart: every threshold the shipped config needs is actually set.

    Without this, the test above could be satisfied by a config that is broken for some
    unrelated reason, and the two together would still look green.
    """
    load_config(REPO / "configs" / "cifar10n_feddiff.yaml").validate()


def test_smoke_mode_still_waives_the_gate_for_every_other_method():
    """The exception is FedDiff specifically, not a removal of smoke mode."""
    cfg = load_config(REPO / "configs" / "cifar10n_feddiff.yaml")
    cfg.experiment.kind = "smoke"
    cfg.aggregation.method = "fedavg"
    cfg.validate()          # must not raise
