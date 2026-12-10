"""Update-dump accounting and readback.

DECISIONS.md P-002. The whole argument in two lines, for ResNet-18 on CIFAR-10 at
100 clients x 100 rounds with full participation:

    full parameter delta      11.2 M params   ~45 MB each   ->  ~450 GB
    output-layer block only    5 130 params   ~20 KB each   ->  ~205 MB

The extraction itself lives in `feddiff.federated.params` (it operates on Flower's
list-of-ndarrays, which is what actually crosses the wire). This module owns two things
the rest of the code needs: the size projection that runs *before* a job touches disk, and
the reader that Phase 5 uses to load a round back.

Dump layout written by `FedDiffBase._dump`:

    <run_dir>/updates/round_<r>/output_blocks.npz          client_ids + blocks
    <run_dir>/updates/round_<r>/client_<c>_full.npz        only when dump.full_update
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

BYTES_PER_FLOAT32 = 4


def projected_dump_size(
    model,
    num_clients: int,
    num_rounds: int,
    output_layer_only: bool = True,
) -> dict[str, float]:
    """Estimate the dump size BEFORE a run starts, so disk is never a surprise.

    main.py logs this at startup and warns past 50 GB. On a shared server, discovering the
    450 GB version halfway through a twelve-hour run is an expensive way to learn about P-002.

    Note the figures are uncompressed upper bounds — the blocks are written with
    `np.savez_compressed`, so the real size is smaller.
    """
    from feddiff.models import count_parameters

    total, out = count_parameters(model)
    per_update = out if output_layer_only else total
    total_bytes = per_update * BYTES_PER_FLOAT32 * num_clients * num_rounds
    return {
        "params_total": total,
        "params_output_layer": out,
        "params_per_update": per_update,
        "mb_per_update": per_update * BYTES_PER_FLOAT32 / (1024 * 1024),
        "gb_total": total_bytes / (1024**3),
    }


def round_dir(run_dir: str | Path, round_idx: int) -> Path:
    return Path(run_dir) / "updates" / f"round_{round_idx:04d}"


def load_round_blocks(run_dir: str | Path, round_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Read one round's output-layer dump.

    Returns (client_ids [n], blocks [n, num_classes, in_features+1]) with rows ordered by
    client id, which is the order the strategy wrote them in.
    """
    path = round_dir(run_dir, round_idx) / "output_blocks.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"no output-layer dump at {path}. Was dump.output_layer disabled for this run?"
        )
    with np.load(path) as payload:
        return payload["client_ids"], payload["blocks"]


def available_rounds(run_dir: str | Path) -> list[int]:
    """Rounds that have a dump on disk, ascending. Lets Phase 5 work on a partial run."""
    updates = Path(run_dir) / "updates"
    if not updates.exists():
        return []
    rounds = []
    for child in updates.iterdir():
        if child.is_dir() and child.name.startswith("round_"):
            if (child / "output_blocks.npz").exists():
                rounds.append(int(child.name.split("_")[1]))
    return sorted(rounds)


def load_client_series(
    run_dir: str | Path,
    client_id: int,
    rounds: list[int] | None = None,
) -> tuple[list[int], np.ndarray]:
    """One client's output-layer block across rounds — the temporal-stationarity input.

    Returns (rounds actually found, [n_rounds, num_classes, in_features+1]). Rounds where
    the client did not participate are skipped rather than zero-filled: a zero block is a
    real value (a client that moved nothing) and must not be confused with absence.
    """
    rounds = rounds if rounds is not None else available_rounds(run_dir)
    found: list[int] = []
    blocks: list[np.ndarray] = []
    for r in rounds:
        ids, stack = load_round_blocks(run_dir, r)
        where = np.where(ids == client_id)[0]
        if len(where):
            found.append(r)
            blocks.append(stack[where[0]])
    if not blocks:
        return [], np.empty((0, 0, 0), dtype=np.float32)
    return found, np.stack(blocks)
