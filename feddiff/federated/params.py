"""Conversion between PyTorch state dicts and Flower's list-of-ndarrays.

Flower moves model state as an ordered `list[np.ndarray]`. PyTorch keeps it as a
`state_dict` mapping. Everything on the boundary goes through here so the ordering
contract lives in exactly one place.

Two details that cause silent corruption if got wrong:

1. **Ordering.** `state_dict()` insertion order is stable for a given model definition, so
   `list(state.keys())` is used as the canonical order and is asserted on the way back in.
   A mismatch means weights land in the wrong tensors — the model still runs, and produces
   garbage.

2. **Dtypes.** Most entries are float32, but BatchNorm's `num_batches_tracked` is int64.
   Round-tripping it through float and back would corrupt it. `set_weights` restores each
   tensor's original dtype. (With GroupNorm — D-021 — there are no buffers at all, so this
   only matters for the BatchNorm ablation.)
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn


def state_keys(model: nn.Module) -> list[str]:
    """Canonical parameter order for this model."""
    return list(model.state_dict().keys())


def get_weights(model: nn.Module) -> list[np.ndarray]:
    """state_dict -> Flower parameters, in canonical order. Always a COPY.

    The `.copy()` is load-bearing, not defensive tidiness. `Tensor.numpy()` shares memory
    with the tensor, and `.cpu()` is a no-op when the tensor is already on CPU — so without
    it this returns live *views* into the model. Anything that then mutates the model in
    place (`load_state_dict`, which `set_weights` calls) silently rewrites arrays the
    caller believes are a snapshot.

    Concretely, that broke round 1: `FedDiffBase.initialize_parameters` stores
    `self.previous = get_weights(model)`, and the probe signal calls `set_weights` on the
    same model for every client. `self.previous` would end up holding the LAST CLIENT's
    weights instead of the global ones, so every delta that round was computed against the
    wrong baseline.

    Worse, it only bit on CPU: on CUDA, `.cpu()` allocates a new tensor, so the arrays are
    already copies. A device-dependent correctness bug is the hardest kind to trust results
    from. `tests/test_torch_layers.py::test_targeted_push_shows_up_as_one_dominant_row`
    is the regression guard.
    """
    return [v.detach().cpu().numpy().copy() for v in model.state_dict().values()]


def set_weights(model: nn.Module, weights: list[np.ndarray]) -> None:
    """Flower parameters -> state_dict, restoring original dtypes."""
    reference = model.state_dict()
    keys = list(reference.keys())
    if len(weights) != len(keys):
        raise ValueError(
            f"parameter count mismatch: got {len(weights)} arrays for {len(keys)} tensors. "
            f"The client and server are holding different model definitions."
        )
    new_state = OrderedDict()
    for key, array in zip(keys, weights):
        tensor = torch.as_tensor(array)
        new_state[key] = tensor.to(reference[key].dtype).reshape(reference[key].shape)
    model.load_state_dict(new_state, strict=True)


def weights_delta(
    before: list[np.ndarray],
    after: list[np.ndarray],
) -> list[np.ndarray]:
    """after - before, elementwise. This is the client's actual contribution.

    Integer entries are returned as zeros rather than differenced: they are counters, not
    learnable state, and averaging them is meaningless.
    """
    if len(before) != len(after):
        raise ValueError(f"length mismatch: {len(before)} vs {len(after)}")
    out = []
    for b, a in zip(before, after):
        if np.issubdtype(b.dtype, np.integer):
            out.append(np.zeros_like(b, dtype=np.float32))
        else:
            out.append((a.astype(np.float32) - b.astype(np.float32)))
    return out


def flatten(weights: list[np.ndarray]) -> np.ndarray:
    """One long vector. Used by every similarity- and norm-based defense."""
    return np.concatenate([w.reshape(-1).astype(np.float32) for w in weights])


def output_layer_indices(model: nn.Module, layer: str = "fc") -> tuple[int, int | None]:
    """Positions of (weight, bias) for the classifier layer in the canonical order.

    The defenses and signals need the classifier block out of a flat parameter list. Doing
    it by index keeps them independent of the model, and resolving the index from the model
    (rather than hardcoding -2/-1) means a changed architecture fails loudly.
    """
    keys = state_keys(model)
    w_key, b_key = f"{layer}.weight", f"{layer}.bias"
    if w_key not in keys:
        raise ValueError(
            f"no {w_key!r} in the model state. Keys end with: {keys[-4:]}. "
            f"Every model in feddiff.models exposes its classifier as `.fc`."
        )
    return keys.index(w_key), keys.index(b_key) if b_key in keys else None


def output_layer_block(
    weights: list[np.ndarray],
    w_index: int,
    b_index: int | None,
) -> np.ndarray:
    """[num_classes, in_features + 1] — row c is how this update moved class c.

    That row-wise view is what makes transition-shape analysis possible: a targeted flip
    pushes one row down and another up; diffuse label noise spreads across many rows.
    """
    weight = np.asarray(weights[w_index], dtype=np.float32)
    if b_index is None:
        return weight
    bias = np.asarray(weights[b_index], dtype=np.float32).reshape(-1, 1)
    return np.concatenate([weight, bias], axis=1)
