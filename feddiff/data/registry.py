"""Client ground-truth registry.

DECISIONS.md P-003. Without this, no detection metric is computable and every Phase 5
plot is unlabelled — you would have update clusters with no way to say which are P2 and
which are P3.

The registry is written once per run, next to the manifest, and is the *ground truth*
against which the profiler's guesses are scored. It records what actually happened, not
what the config asked for: a client holding few dog images flips fewer labels than
`flip_rate: 1.0` implies, and the metrics must reflect the realised value.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from feddiff.data.populations import ORDER, Profile


@dataclass
class ClientRecord:
    client_id: int
    profile: str
    n_samples: int
    label_source: str
    n_wrong_labels: int
    realised_noise_rate: float
    class_counts: dict[int, int] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


class ClientRegistry:
    """Ground truth for every client in a run."""

    def __init__(self) -> None:
        self._records: dict[int, ClientRecord] = {}

    def add(
        self,
        client_id: int,
        profile: Profile,
        indices: np.ndarray,
        labels: np.ndarray,
        info: dict[str, Any],
        num_classes: int,
    ) -> ClientRecord:
        if client_id in self._records:
            raise ValueError(f"client {client_id} already registered")

        counts = np.zeros(num_classes, dtype=np.int64)
        if len(labels):
            values, c = np.unique(labels, return_counts=True)
            counts[values] = c

        known = {"label_source", "n_samples", "n_wrong_labels", "realised_noise_rate"}
        record = ClientRecord(
            client_id=client_id,
            profile=profile.value,
            n_samples=int(len(indices)),
            label_source=info["label_source"],
            n_wrong_labels=info["n_wrong_labels"],
            realised_noise_rate=info["realised_noise_rate"],
            class_counts={i: int(v) for i, v in enumerate(counts) if v},
            extra={k: v for k, v in info.items() if k not in known},
        )
        self._records[client_id] = record
        return record

    # -- access ----------------------------------------------------------

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, client_id: int) -> ClientRecord:
        return self._records[client_id]

    def profile_of(self, client_id: int) -> Profile:
        return Profile(self._records[client_id].profile)

    def ids_with_profile(self, profile: Profile) -> list[int]:
        return sorted(
            cid for cid, r in self._records.items() if r.profile == profile.value
        )

    def true_labels(self) -> dict[int, str]:
        """client_id -> profile string. The y_true for every detection metric."""
        return {cid: r.profile for cid, r in sorted(self._records.items())}

    # -- reporting -------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"num_clients": len(self._records), "by_profile": {}}
        for profile in ORDER:
            ids = self.ids_with_profile(profile)
            if not ids:
                out["by_profile"][profile.value] = {"count": 0}
                continue
            rates = [self._records[i].realised_noise_rate for i in ids]
            samples = [self._records[i].n_samples for i in ids]
            out["by_profile"][profile.value] = {
                "count": len(ids),
                "total_samples": int(sum(samples)),
                "mean_samples": float(np.mean(samples)),
                "mean_realised_noise_rate": float(np.mean(rates)),
                "min_realised_noise_rate": float(np.min(rates)),
                "max_realised_noise_rate": float(np.max(rates)),
            }
        return out

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": self.summary(),
            "clients": [asdict(self._records[c]) for c in sorted(self._records)],
        }
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        return path

    @classmethod
    def from_json(cls, path: str | Path) -> ClientRegistry:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        registry = cls()
        for row in payload["clients"]:
            row = dict(row)
            row["class_counts"] = {int(k): v for k, v in row["class_counts"].items()}
            registry._records[row["client_id"]] = ClientRecord(**row)
        return registry
