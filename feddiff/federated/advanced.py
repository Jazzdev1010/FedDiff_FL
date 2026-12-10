"""Root-set and temporal defenses: FLTrust and FLDetector.

Kept apart from `defenses.py` because both are **stateful** in ways the classical rules are
not. FLTrust trains a server-side model every round; FLDetector carries a rolling L-BFGS
memory across rounds. The classical file stays purely functional.

References
----------
FLTrust     : Cao, Fang, Liu & Gong, NDSS 2021, arXiv:2012.13995
FLDetector  : Zhang, Cao, Jia & Gong, KDD 2022, arXiv:2207.09209
"""

from __future__ import annotations

import numpy as np
from flwr.common import NDArrays, Scalar

from feddiff.federated import robust, similarity
from feddiff.federated.strategies import FedDiffBase
from feddiff.signals.probe import ProbeResult


class FLTrust(FedDiffBase):
    """FLTrust — trust bootstrapped from a clean server-side root dataset.

    The server trains on its own root set to obtain a reference update g0, scores each
    client by `ReLU(cos(g_i, g0))`, and rescales every update to `||g0||` so that magnitude
    cannot buy influence.

    **This is the mandatory comparison for the root-set assumption.** FedDiff adopts the
    same assumption (D-006, D-018), so a reviewer will ask how it compares against the
    method that defined it.

    Honest deviation: the server update is produced by running the *same* local training
    procedure on the root-set loader, which is unshuffled and unaugmented because it is
    built for evaluation. With 100 samples over 3 local epochs the difference is
    immaterial, but state it rather than hide it.
    """

    method_name = "fltrust"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._scale: np.ndarray | None = None

    def _server_update(self) -> NDArrays | None:
        from feddiff.federated.params import get_weights, set_weights, weights_delta
        from feddiff.training.local import train_local

        if self.root_loader is None or self.previous is None:
            return None

        set_weights(self.model, self.previous)
        try:
            train_local(self.model, self.root_loader, self.cfg, self.device)
        except Exception as exc:  # noqa: BLE001 - a baseline must not kill a long run
            self.logger.warning("FLTrust server update failed (%s); falling back", exc)
            set_weights(self.model, self.previous)
            return None

        delta = weights_delta(self.previous, get_weights(self.model))
        set_weights(self.model, self.previous)   # leave the model as we found it
        return delta

    def select_and_weight(
        self,
        server_round: int,
        client_ids: list[int],
        deltas: list[NDArrays],
        blocks: np.ndarray,
        num_examples: list[int],
        probe: ProbeResult | None,
    ) -> tuple[np.ndarray, dict[str, Scalar]]:
        server_delta = self._server_update()
        if server_delta is None:
            self._scale = None
            return np.asarray(num_examples, dtype=np.float64), {
                "fltrust": "skipped", "reason": "no root set or server update failed"
            }

        trust, scale, diag = robust.fltrust_scores(deltas, server_delta)
        # `combine` needs the per-client scale factors, and the hook carries only weights.
        self._scale = scale
        return trust, diag

    def combine(self, deltas: list[NDArrays], weights: np.ndarray) -> NDArrays:
        """Weighted mean of MAGNITUDE-NORMALISED updates.

        Rescaling to ||g0|| before averaging is not cosmetic. Cosine similarity ignores
        magnitude, so without it a client with a trusted direction but an enormous norm
        would still dominate the aggregate — which is the attack FLTrust exists to stop.
        """
        if self._scale is None:
            return robust.weighted_mean(deltas, weights)
        rescaled = [[p * s for p in delta] for delta, s in zip(deltas, self._scale)]
        return robust.weighted_mean(rescaled, weights)


class FLDetector(FedDiffBase):
    """FLDetector — flags clients whose updates are inconsistent with their own history.

    Predicts each client's next update via the Cauchy mean value theorem with an L-BFGS
    Hessian approximation, and accumulates the residual. A benign client is
    self-consistent, so the prediction tracks it; a poisoner's residual grows.

    Closest published method to FedDiff's temporal axis (Formulation 5), which makes it the
    most important baseline for the TCS claim specifically.

    Honest deviations, both for tractability at 100 clients x 11 M parameters:

    * Suspicion is a running mean over `window` rounds rather than a full re-scoring of the
      complete history every round.
    * Clients are flagged by a fixed quantile rather than the paper's Gap-statistic k-means,
      which needs a clustering pass per round. The quantile comes from
      `assumed_attacker_fraction` — the same knowledge Krum is granted, and the same
      advantage FedDiff does not get.
    """

    method_name = "fldetector"

    WINDOW = 10          # L-BFGS memory and suspicion window, in rounds

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._prev_global: np.ndarray | None = None
        self._prev_updates: dict[int, np.ndarray] = {}
        self._weight_diffs: list[np.ndarray] = []
        self._update_diffs: list[np.ndarray] = []
        self._suspicion: dict[int, list[float]] = {}

    def select_and_weight(
        self,
        server_round: int,
        client_ids: list[int],
        deltas: list[NDArrays],
        blocks: np.ndarray,
        num_examples: list[int],
        probe: ProbeResult | None,
    ) -> tuple[np.ndarray, dict[str, Scalar]]:
        n = len(client_ids)
        uniform = np.asarray(num_examples, dtype=np.float64)

        current = {cid: robust.flatten(d) for cid, d in zip(client_ids, deltas)}
        global_now = robust.flatten(self.previous) if self.previous is not None else None

        # Round 1 has no history to predict from.
        if self._prev_global is None or global_now is None:
            self._remember(global_now, current)
            return uniform, {"fldetector": "warming", "reason": "no history yet"}

        weight_step = global_now - self._prev_global
        hv = robust.lbfgs_hvp(self._weight_diffs, self._update_diffs, weight_step)
        predicted = {
            cid: prev + hv for cid, prev in self._prev_updates.items() if cid in current
        }

        scores = robust.fldetector_suspicion(predicted, current)
        for cid, value in scores.items():
            history = self._suspicion.setdefault(cid, [])
            history.append(value)
            if len(history) > self.WINDOW:
                del history[: -self.WINDOW]

        self._remember(global_now, current)

        if not scores:
            return uniform, {"fldetector": "warming", "reason": "no comparable clients"}

        mean_scores = np.array(
            [float(np.mean(self._suspicion.get(cid, [0.0]))) for cid in client_ids]
        )
        f = robust.assumed_byzantine(n, self.cfg.aggregation.assumed_attacker_fraction)

        weights = uniform.copy()
        if f > 0:
            weights[np.argsort(mean_scores)[-f:]] = 0.0

        return weights, {
            "fldetector_flagged": int(f),
            "fldetector_max_suspicion": float(mean_scores.max()),
            "fldetector_mean_suspicion": float(mean_scores.mean()),
        }

    def _remember(self, global_now, current) -> None:
        """Roll the L-BFGS memory forward one round."""
        if self._prev_global is not None and global_now is not None:
            self._weight_diffs.append(global_now - self._prev_global)
            prev_mean = (
                np.mean(list(self._prev_updates.values()), axis=0)
                if self._prev_updates else np.zeros_like(global_now)
            )
            self._update_diffs.append(np.mean(list(current.values()), axis=0) - prev_mean)
            if len(self._weight_diffs) > self.WINDOW:
                self._weight_diffs.pop(0)
                self._update_diffs.pop(0)
        self._prev_global = global_now
        self._prev_updates = current


class _HistoryDefense(FedDiffBase):
    """Shared base for defenses that key on ACCUMULATED client updates.

    FoolsGold and CONTRA both judge a client by its cumulative direction rather than by one
    round, and both use the output-layer block as the "indicative features". Keeping the
    accumulation in one place means the two cannot drift apart.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._history: dict[int, np.ndarray] = {}

    def accumulate(self, client_ids: list[int], blocks: np.ndarray) -> np.ndarray:
        """Add this round's output-layer block to each client's running total."""
        for cid, block in zip(client_ids, blocks):
            flat = np.asarray(block, dtype=np.float64).reshape(-1)
            if cid in self._history:
                self._history[cid] += flat
            else:
                self._history[cid] = flat.copy()
        return np.stack([self._history[cid] for cid in client_ids])


class FoolsGold(_HistoryDefense):
    """FoolsGold (Fung, Yoon & Beschastnikh, RAID 2020).

    Penalises clients whose ACCUMULATED updates are mutually similar, on the reasoning that
    sybils pursuing one objective converge on one direction while honest clients with
    different data do not.

    **This is the baseline that produces FedDiff's motivating figure.** Human annotation
    confusions are systematic and shared, so honest noisy clients should look mutually
    similar for the same reason sybils do — and FoolsGold has no way to tell the difference.
    If P2 clients are down-weighted here, the paper's premise is demonstrated by a published
    method rather than asserted.

    Our reimplementation; diff against the official code before publishing.
    """

    method_name = "foolsgold"

    def select_and_weight(
        self,
        server_round: int,
        client_ids: list[int],
        deltas: list[NDArrays],
        blocks: np.ndarray,
        num_examples: list[int],
        probe: ProbeResult | None,
    ) -> tuple[np.ndarray, dict[str, Scalar]]:
        history = self.accumulate(client_ids, blocks)
        return similarity.foolsgold_weights(history)


class CONTRA(_HistoryDefense):
    """CONTRA (Awan, Luo & Li, ESORICS 2021) — FoolsGold plus persistent reputation.

    Where FoolsGold judges each round independently, CONTRA remembers. A client that keeps
    looking similar to others loses reputation; one that does not regains it. The weight is
    the round's alignment-based learning rate multiplied by that accumulated reputation.

    Relevant to FedDiff because it is the only existing defense besides FLDetector that uses
    cross-round history, which makes it the right comparison for showing that *reputation*
    is not the same quantity as *transition stationarity* (Formulation 5).

    Our reimplementation. The public repo is marked "initial code", and `k`, `threshold` and
    `delta` are not fixed by the paper for this setting, so they are exposed as parameters
    and their values must be reported.
    """

    method_name = "contra"

    K = 3                # top-k similarities averaged per client
    THRESHOLD = 0.1      # above this mean similarity, reputation decays
    DELTA = 0.1          # multiplicative reputation step

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._reputation: dict[int, float] = {}

    def select_and_weight(
        self,
        server_round: int,
        client_ids: list[int],
        deltas: list[NDArrays],
        blocks: np.ndarray,
        num_examples: list[int],
        probe: ProbeResult | None,
    ) -> tuple[np.ndarray, dict[str, Scalar]]:
        history = self.accumulate(client_ids, blocks)
        reputation = np.array(
            [self._reputation.get(cid, 1.0) for cid in client_ids], dtype=np.float64
        )

        weights, updated, diag = similarity.contra_weights(
            history, reputation, k=self.K, threshold=self.THRESHOLD, delta=self.DELTA
        )
        for cid, value in zip(client_ids, updated):
            self._reputation[cid] = float(value)
        return weights, diag


class LFighter(FedDiffBase):
    """LFighter (Jebreel et al., Neural Networks 170, 2024).

    Finds the two classes whose output-layer rows moved most across all clients — under a
    source->target flip that is the attacked pair — then clusters clients on just those two
    rows and rejects the malicious cluster.

    **The closest prior work.** It reads the same tensor FedDiff does: LFighter *clusters*
    the output-layer block, FedDiff characterises its *shape*. The target is to match its P3
    detection rate while excluding far fewer P2 clients.

    Matched to the official `LFD.aggregate` on 18 Nov 2026 (D-034). The cluster-selection
    rule, the feature vector and the class ranking all differed from the published code
    before that date; `similarity.lfighter_weights(rule="minority")` reproduces the old
    behaviour if a number from before the correction has to be regenerated.
    """

    method_name = "lfighter"

    def select_and_weight(
        self,
        server_round: int,
        client_ids: list[int],
        deltas: list[NDArrays],
        blocks: np.ndarray,
        num_examples: list[int],
        probe: ProbeResult | None,
    ) -> tuple[np.ndarray, dict[str, Scalar]]:
        # Seeded per round so the k-means restarts are reproducible across runs.
        #
        # `has_bias` is passed explicitly rather than defaulted: `output_layer_block`
        # appends a bias column only when the model has an output bias, and the official
        # LFighter feature vector is the two WEIGHT rows with the bias excluded. Getting
        # this from the wrong place would silently drop a real weight column on a
        # bias-free model.
        return similarity.lfighter_weights(
            blocks,
            seed=self.cfg.seed * 1000 + server_round,
            has_bias=self.b_index is not None,
        )


ADVANCED_DEFENSES = {
    "fltrust": FLTrust,
    "fldetector": FLDetector,
    "foolsgold": FoolsGold,
    "contra": CONTRA,
    "lfighter": LFighter,
}
