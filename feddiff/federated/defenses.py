"""Classical Byzantine-robust baselines, as Flower Strategy subclasses.

Thin wrappers. All the maths lives in `robust.py`, which imports neither torch nor Flower
so it can be tested on the laptop; this module only binds those rules to the config and
the strategy hooks.

Two implementations cover four baselines, because in each pair one rule is the other's
degenerate case:

    TrimmedMean(trim_ratio=beta)   ->  Median  at beta = 0.5
    MultiKrum(krum_selected=m)     ->  Krum    at m = 1

Registering `median` and `krum` as subclasses that pin the parameter — rather than as
separate code — means a bug cannot exist in one variant and not the other.

Two honest notes for the paper
------------------------------
1. **Median and Trimmed Mean discard sample counts.** They are coordinate-wise order
   statistics with no n_i weighting, so a client with 50 samples counts as much as one
   with 5000. That is the published rule, but it is a real disadvantage under the
   Dirichlet partition (D-014) where client sizes vary widely. Worth a sentence in the
   discussion rather than leaving it implicit.

2. **Krum is told how many attackers there are.** It needs an estimate f, and Blanchard
   et al. grant it; every comparison since follows suit, so it is granted here through
   `assumed_attacker_fraction`. This is an advantage the baseline gets and FedDiff does
   not — say so explicitly.
"""

from __future__ import annotations

import numpy as np
from flwr.common import NDArrays, Scalar

from feddiff.federated import robust
from feddiff.federated.strategies import FedDiffBase
from feddiff.signals.probe import ProbeResult


class TrimmedMean(FedDiffBase):
    """Coordinate-wise trimmed mean (Yin et al., ICML 2018).

    Overrides `combine`, not `select_and_weight`: no client is excluded outright, so the
    round log shows zero rejections. That is correct — the robustness is per coordinate,
    not per client — but it means detection metrics do not apply to this defense.
    """

    method_name = "trimmed_mean"

    def trim_count(self, n_clients: int) -> int:
        return robust.trim_count(n_clients, self.cfg.aggregation.trim_ratio)

    def combine(self, deltas: list[NDArrays], weights: np.ndarray) -> NDArrays:
        return robust.trimmed_mean(deltas, self.trim_count(len(deltas)))

    def select_and_weight(
        self,
        server_round: int,
        client_ids: list[int],
        deltas: list[NDArrays],
        blocks: np.ndarray,
        num_examples: list[int],
        probe: ProbeResult | None,
    ) -> tuple[np.ndarray, dict[str, Scalar]]:
        # Uniform: the published rule is unweighted, and `combine` ignores these anyway.
        return np.ones(len(client_ids), dtype=np.float64), {
            "trim_ratio": float(self.cfg.aggregation.trim_ratio),
            "trimmed_per_tail": self.trim_count(len(client_ids)),
        }


class Median(TrimmedMean):
    """Coordinate-wise median — TrimmedMean at maximum trim.

    `trim_count` is overridden so the configured `trim_ratio` is irrelevant here and
    `method: median` always means the median.
    """

    method_name = "median"

    def trim_count(self, n_clients: int) -> int:
        return max(0, (n_clients - 1) // 2)

    def combine(self, deltas: list[NDArrays], weights: np.ndarray) -> NDArrays:
        return robust.coordinate_median(deltas)


class MultiKrum(FedDiffBase):
    """Multi-Krum (Blanchard et al., NeurIPS 2017).

    Score each client by the summed squared distance to its n - f - 2 nearest neighbours,
    keep the m lowest, average them equally. Honest updates cluster, so a Byzantine update
    far from that cluster accumulates a large score even when its norm looks ordinary.

    Rejected clients get weight 0 and are named in the round log, so detection metrics can
    be scored against the client registry afterwards.
    """

    method_name = "multikrum"

    def num_selected(self, n_clients: int) -> int | None:
        return self.cfg.aggregation.krum_selected

    def select_and_weight(
        self,
        server_round: int,
        client_ids: list[int],
        deltas: list[NDArrays],
        blocks: np.ndarray,
        num_examples: list[int],
        probe: ProbeResult | None,
    ) -> tuple[np.ndarray, dict[str, Scalar]]:
        return robust.multikrum_weights(
            deltas,
            assumed_attacker_fraction=self.cfg.aggregation.assumed_attacker_fraction,
            num_selected=self.num_selected(len(client_ids)),
        )


class Krum(MultiKrum):
    """Krum — Multi-Krum keeping exactly one client.

    Also the sharpest illustration of the problem this project exists to fix: Krum
    aggregates a single update per round, discarding 99 of 100 clients by construction.
    Every P2 honest-noisy client is thrown away every round, whatever its data is worth.
    """

    method_name = "krum"

    def num_selected(self, n_clients: int) -> int:
        return 1


DEFENSES: dict[str, type[FedDiffBase]] = {
    "trimmed_mean": TrimmedMean,
    "median": Median,
    "multikrum": MultiKrum,
    "krum": Krum,
}
