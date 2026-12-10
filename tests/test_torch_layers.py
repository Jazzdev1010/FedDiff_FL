"""Tests for the model, training, update-extraction and aggregation layers.

These need torch, which is not installed on the laptop (edit-only machine, WORKFLOW.md).
They skip cleanly there and run in full on the server. Run them there before the first
real experiment:

    ssh suchi
    cd ~/FedDiff && conda activate feddiff && pytest tests/ -q
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed (laptop is edit-only)")
pytest.importorskip("torchvision", reason="torchvision not installed")

from feddiff.config import load_config  # noqa: E402
from feddiff.models import build_model, count_parameters  # noqa: E402
from feddiff.models.resnet import group_norm_factory, resnet18  # noqa: E402
from feddiff.federated.params import (  # noqa: E402
    get_weights,
    output_layer_block,
    output_layer_indices,
    set_weights,
    weights_delta,
)
from feddiff.training.evaluate import evaluate  # noqa: E402
from feddiff.updates import projected_dump_size  # noqa: E402

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


@pytest.fixture
def baseline_cfg():
    return load_config(REPO_ROOT / "configs" / "cifar10n_fedavg_baseline.yaml")


# --- model -----------------------------------------------------------------


def test_resnet18_accepts_cifar_input():
    model = resnet18(num_classes=10)
    out = model(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)


def test_cifar_stem_preserves_resolution():
    """The ImageNet stem would downsample 32x32 to 8x8 before the first block."""
    model = resnet18(num_classes=10)
    assert model.conv1.kernel_size == (3, 3)
    assert model.conv1.stride == (1, 1)
    assert isinstance(model.maxpool, torch.nn.Identity)


def test_groupnorm_is_used_and_no_batchnorm_remains():
    """D-021: a stray BatchNorm would carry cross-client running statistics."""
    model = resnet18(num_classes=10, norm_layer="groupnorm")
    kinds = {type(m).__name__ for m in model.modules()}
    assert "GroupNorm" in kinds
    assert "BatchNorm2d" not in kinds


def test_batchnorm_variant_is_available_for_the_ablation():
    model = resnet18(num_classes=10, norm_layer="batchnorm")
    kinds = {type(m).__name__ for m in model.modules()}
    assert "BatchNorm2d" in kinds


def test_group_norm_factory_handles_awkward_widths():
    build = group_norm_factory(32)
    for channels in (3, 16, 64, 128, 512):
        norm = build(channels)
        assert channels % norm.num_groups == 0


# --- parameter round-trip --------------------------------------------------


def test_get_weights_returns_a_snapshot_not_a_view():
    """get_weights must COPY. Tensor.numpy() aliases, and .cpu() is a no-op on CPU.

    Without the copy, `self.previous` in the strategy is a live view of the model, and the
    probe signal's set_weights calls overwrite it — so round 1's deltas get computed
    against the last client's weights instead of the global ones. Device-dependent, too:
    invisible on CUDA, wrong on CPU.
    """
    model = resnet18(num_classes=10)
    snapshot = get_weights(model)

    with torch.no_grad():
        model.fc.weight.add_(1.0)

    after = get_weights(model)
    w_index, _ = output_layer_indices(model)
    # the snapshot must NOT have moved with the model
    assert not np.allclose(snapshot[w_index], after[w_index])


def test_set_weights_does_not_corrupt_a_previous_snapshot():
    """The exact sequence FedDiffBase performs every round."""
    model = resnet18(num_classes=10)
    previous = get_weights(model)          # what the strategy stores
    baseline = [w.copy() for w in previous]

    other = resnet18(num_classes=10)
    set_weights(model, get_weights(other))  # probe: load a client's weights in

    for a, b in zip(previous, baseline):
        np.testing.assert_array_equal(a, b)


def test_weights_round_trip_exactly():
    """A layout or dtype slip here would put weights in the wrong tensors silently."""
    model = resnet18(num_classes=10)
    original = get_weights(model)
    scrambled = resnet18(num_classes=10)
    set_weights(scrambled, original)
    for a, b in zip(original, get_weights(scrambled)):
        np.testing.assert_array_equal(a, b)


def test_set_weights_rejects_a_count_mismatch():
    model = resnet18(num_classes=10)
    with pytest.raises(ValueError, match="parameter count mismatch"):
        set_weights(model, get_weights(model)[:-1])


def test_batchnorm_integer_buffers_survive_the_round_trip():
    """num_batches_tracked is int64; passing it through float would corrupt it."""
    model = resnet18(num_classes=10, norm_layer="batchnorm")
    keys = list(model.state_dict().keys())
    assert any("num_batches_tracked" in k for k in keys)
    weights = get_weights(model)
    set_weights(model, weights)
    for key, tensor in model.state_dict().items():
        if "num_batches_tracked" in key:
            assert tensor.dtype == torch.int64


def test_weights_delta_zeroes_integer_entries():
    model = resnet18(num_classes=10, norm_layer="batchnorm")
    before = get_weights(model)
    after = [w.copy() for w in before]
    keys = list(model.state_dict().keys())
    for i, key in enumerate(keys):
        if "num_batches_tracked" in key:
            after[i] = after[i] + 5      # a counter advanced
    delta = weights_delta(before, after)
    for i, key in enumerate(keys):
        if "num_batches_tracked" in key:
            assert np.all(delta[i] == 0)  # counters are not averaged


# --- output-layer extraction ----------------------------------------------


def test_output_layer_indices_resolve_from_the_model():
    model = resnet18(num_classes=10)
    w_index, b_index = output_layer_indices(model)
    keys = list(model.state_dict().keys())
    assert keys[w_index] == "fc.weight"
    assert keys[b_index] == "fc.bias"


def test_output_layer_indices_fail_loudly_on_a_missing_classifier():
    class Headless(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 2)

    with pytest.raises(ValueError, match="fc.weight"):
        output_layer_indices(Headless())


def test_output_layer_block_shape_is_classes_by_features_plus_bias():
    model = resnet18(num_classes=10)
    w_index, b_index = output_layer_indices(model)
    block = output_layer_block(get_weights(model), w_index, b_index)
    assert block.shape == (10, 513)      # 512 features + 1 bias column


def test_targeted_push_shows_up_as_one_dominant_row():
    """The transition signal in miniature: a class-5 flip lights up row 5."""
    model = resnet18(num_classes=10)
    before = get_weights(model)
    with torch.no_grad():
        model.fc.weight[5].add_(1.0)
    delta = weights_delta(before, get_weights(model))

    w_index, b_index = output_layer_indices(model)
    block = output_layer_block(delta, w_index, b_index)
    rows = np.linalg.norm(block, axis=1)

    assert rows.argmax() == 5
    assert rows[5] > 5 * np.median(rows)


# --- storage accounting ---------------------------------------------------


def test_output_layer_size_matches_the_storage_claim(baseline_cfg):
    """D-019: 512*10 + 10 = 5130 params, ~20 KB per update."""
    model = build_model(baseline_cfg)
    total, out = count_parameters(model)
    assert out == 512 * 10 + 10
    assert 11_000_000 < total < 11_500_000

    projection = projected_dump_size(model, num_clients=100, num_rounds=100)
    assert projection["gb_total"] < 0.5          # ~0.2 GB
    full = projected_dump_size(model, 100, 100, output_layer_only=False)
    assert full["gb_total"] > 100                # ~450 GB - why P-002 exists


def test_nothing_is_frozen(baseline_cfg):
    """Every parameter must be trainable. No layer is frozen anywhere in FedDiff.

    Added after a startup line read "11.17 M parameters (0.01 M trainable)" and looked
    like a catastrophically frozen network. It was a mislabel in cli.py - the second
    return of count_parameters is the OUTPUT-LAYER size, not a trainable count - but the
    only reason that was quick to rule out was reading the source. Pin it, so the same
    scare resolves in one test run next time.
    """
    model = build_model(baseline_cfg)
    frozen = [name for name, p in model.named_parameters() if not p.requires_grad]
    assert not frozen, f"unexpectedly frozen: {frozen}"

    total, _ = count_parameters(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == total


def test_count_parameters_returns_total_and_output_layer_not_trainable(baseline_cfg):
    """Name the contract, because the call site got it wrong once.

    The two values are (total, output_layer). They are wildly different magnitudes, so
    swapping them at a call site produces a plausible-looking number rather than an error.
    """
    model = build_model(baseline_cfg)
    total, out = count_parameters(model)
    assert total > out * 1000                     # 11.2 M vs 5 130
    assert out == sum(p.numel() for p in model.fc.parameters())


# --- evaluation ------------------------------------------------------------


def test_evaluate_computes_attack_metrics():
    """A model that always predicts class 3 has zero recall on class 5 and rate 1.0."""

    class AlwaysCat(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros(x.shape[0], 10)
            out[:, 3] = 10.0
            return out

    images = torch.randn(40, 3, 32, 32)
    labels = torch.arange(40) % 10
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(images, labels), batch_size=8
    )
    result = evaluate(
        AlwaysCat(), loader, torch.device("cpu"), num_classes=10,
        source_class=5, target_class=3,
    )
    assert result.source_class_recall == 0.0
    assert result.source_to_target_rate == 1.0
    assert result.per_class_accuracy[3] == 1.0
