"""Aggregation strategies as real Flower `Strategy` subclasses.

`FedDiffBase` subclasses `flwr.server.strategy.FedAvg` and adds the machinery every
defense and signal in this project needs, once:

  * tracks the previous global parameters, so a client's **delta** can be recovered from
    the new weights Flower actually transports
  * extracts the output-layer block per client (P-002) and persists only that
  * computes scalar summaries per client per round
  * evaluates centrally on the clean test set and the clean root set (D-018)
  * writes rounds.csv and per-round JSON

Subclasses override exactly one method — `select_and_weight` — which receives the per-client
deltas and returns the weight each client gets. That single hook expresses filtering
(weight 0), classical robust aggregation, and FedDiff's continuous per-class trust
weighting (plan.md §5.6) without any of them re-implementing the plumbing.

Ground-truth profiles arrive in the fit metrics for logging. **No strategy may read them to
make a decision** — that would be cheating. `select_and_weight` is handed deltas only.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from flwr.common import (
    FitRes,
    NDArrays,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg as FlwrFedAvg

from feddiff.config import Config
from feddiff.federated.params import (
    output_layer_block,
    output_layer_indices,
    weights_delta,
)
from feddiff.federated.similarity import most_moved_classes
from feddiff.profiler.ternary import score_weights_against_truth
from feddiff.signals.anchor import TrailingMean as AnchorTrailingMean
from feddiff.signals.anchor import round_scores as anchor_round_scores
from feddiff.signals.measures import PredictionTracker
from feddiff.signals.separation import round_separation
from feddiff.signals.probe import ProbeResult, compute_probe, separation_report
from feddiff.signals.transition import TemporalTracker, shape_statistics
from feddiff.training.evaluate import EvalResult, evaluate


class FedDiffBase(FlwrFedAvg):
    """FedAvg plus delta tracking, dumping, central evaluation and logging."""

    method_name = "fedavg"

    def __init__(
        self,
        cfg: Config,
        model: torch.nn.Module,
        test_loader,
        root_loader,
        num_classes: int,
        run_dir: Path,
        logger,
        device: torch.device,
        tracker=None,
        **kwargs: Any,
    ) -> None:
        n = cfg.federation.clients_per_round or cfg.federation.num_clients or 1
        super().__init__(
            fraction_fit=1.0,
            fraction_evaluate=0.0,
            min_fit_clients=n,
            min_available_clients=n,
            accept_failures=False,
            **kwargs,
        )
        self.cfg = cfg
        self.model = model
        self.test_loader = test_loader
        self.root_loader = root_loader
        self.num_classes = num_classes
        self.run_dir = Path(run_dir)
        self.logger = logger
        self.device = device
        # D-026: CSV is the source of truth, wandb is a view. A None tracker means
        # nothing is logged anywhere, which is only correct in tests.
        self.tracker = tracker

        self.w_index, self.b_index = output_layer_indices(model)
        # Formulation 5: online TCS. Off-diagonal by default - on the raw matrix the
        # diagonal dominates and every client scores near 1 (see signals/transition.py).
        self.temporal = TemporalTracker(
            off_diag=True, window=cfg.signals.tcs_window
        )
        # D-033, FlipDiffer method 2: cross-round per-sample prediction history. Counters
        # only, so memory is O(clients x root samples) no matter how many rounds run.
        self.predictions = PredictionTracker(num_classes=num_classes)
        self._fit_metrics: list[dict] = []
        # D-040. This round's cluster margins, [n_clients]. Produced in aggregate_fit
        # where the output-layer blocks exist; read by _shape_and_temporal for the log
        # and by FedDiff's select_and_weight for the vote.
        self._cluster_margin: np.ndarray | None = None
        self._cluster_margin_diag: dict = {}
        # D-043. The margin averaged over a trailing window, which is what the band is
        # applied to. The RAW per-round value is still logged beside it, so a future
        # recalibration can re-derive any window from a finished run without a rerun.
        self._cluster_margin_smoothed: dict[int, float] = {}
        self._cluster_margin_trailing = AnchorTrailingMean(
            window=self.cfg.aggregation.cluster_margin_window,
            min_observations=self.cfg.aggregation.cluster_margin_min_observations,
        )
        # D-041. The output layer's most-moved class pair for this round, and the
        # per-client anchored score derived from it. Same reason as above: produced
        # where the blocks live, read by the log and by the vote.
        self._most_moved: tuple[int, int] | None = None
        self._anchor_scores: dict[int, float] = {}
        self._anchor_class: int | None = None
        self._anchor_trailing = AnchorTrailingMean(
            window=self.cfg.aggregation.anchor_window,
            min_observations=self.cfg.aggregation.anchor_min_observations,
        )
        self.previous: NDArrays | None = None
        self.history: list[dict[str, Any]] = []
        self.bytes_dumped = 0

        (self.run_dir / "updates").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "summaries").mkdir(parents=True, exist_ok=True)

    # -- the one hook subclasses override --------------------------------

    def select_and_weight(
        self,
        server_round: int,
        client_ids: list[int],
        deltas: list[NDArrays],
        blocks: np.ndarray,
        num_examples: list[int],
        probe: ProbeResult | None,
    ) -> tuple[np.ndarray, dict[str, Scalar]]:
        """Return per-client aggregation weights, and diagnostics for the round log.

        Args:
            client_ids:   true client ids, in the same order as everything else
            deltas:       each client's parameter delta
            blocks:       [n_clients, num_classes, in_features+1] output-layer blocks
            num_examples: local dataset sizes
            probe:        Tier 2 probe vectors, or None if disabled/not computed this round

        FedAvg weights by sample count. A filtering defense returns zeros for rejected
        clients; FedDiff returns continuous per-class trust weights (plan.md §5.6).

        **Nothing passed here reveals a client's true profile.** That is deliberate — a
        defense that read ground truth would be cheating, so the signature does not expose
        it rather than relying on discipline.

        Not called during warm-up (D-025).
        """
        return np.asarray(num_examples, dtype=np.float64), {}

    def discard_round_decision(self) -> None:
        """Throw away anything `select_and_weight` stashed for `combine` this round.

        Called during warm-up, when the weights are discarded in favour of plain FedAvg.
        A strategy that keeps per-round state for `combine` - FedDiff's per-class trust
        matrix, for instance - must clear it here, or warm-up would apply that state with
        the wrong scalar weights. Accumulated CROSS-round state must NOT be cleared: the
        whole point is that it keeps building during warm-up.
        """
        return None

    def combine(self, deltas: list[NDArrays], weights: np.ndarray) -> NDArrays:
        """Combine the client deltas into one, given normalised per-client weights.

        The default is the weighted mean, which is FedAvg.

        This is a **second** hook because per-client scalar weights cannot express
        coordinate-wise robust aggregation: Median and Trimmed Mean sort across clients
        independently at every parameter position, so there is no set of client weights
        that reproduces them. Those defenses override this; selection-based ones (Krum,
        FoolsGold, LFighter, FedDiff) override `select_and_weight` instead and leave this
        alone.

        `weights` is already normalised to sum to 1 and is in the same order as `deltas`.
        """
        return [
            sum(w * d[i] for w, d in zip(weights, deltas))
            for i in range(len(deltas[0]))
        ]

    # -- Flower interface -------------------------------------------------

    def initialize_parameters(self, client_manager) -> Parameters | None:
        from feddiff.federated.params import get_weights

        initial = get_weights(self.model)
        self.previous = initial
        return ndarrays_to_parameters(initial)

    def fit_config_extras(self, server_round: int) -> dict[str, Scalar]:
        """Extra instructions this strategy needs the clients to act on.

        Default empty. FedCorr and FedNoRo override it to ask for client-side statistics
        (LID, per-class loss), which cost an extra forward pass over local data - so they
        are requested rather than always computed, and a run that does not need them
        pays nothing.
        """
        return {}

    def configure_fit(self, server_round: int, parameters: Parameters, client_manager):
        instructions = super().configure_fit(server_round, parameters, client_manager)
        extras = self.fit_config_extras(server_round)
        # Clients need the round index for per-(client, round) seeding.
        for _, fit_ins in instructions:
            fit_ins.config["server_round"] = server_round
            fit_ins.config.update(extras)
        return instructions

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures,
    ) -> tuple[Parameters | None, dict[str, Scalar]]:
        if failures:
            raise RuntimeError(
                f"round {server_round}: {len(failures)} client failure(s). "
                f"accept_failures is False because a silently dropped client changes the "
                f"population and would corrupt the metrics. First: {failures[0]}"
            )
        if not results:
            raise RuntimeError(f"round {server_round}: no client results")
        if self.previous is None:
            raise RuntimeError("initialize_parameters was never called")

        # Sort by true client id so ordering is deterministic regardless of the order Ray
        # happens to return actors in. Without this, per-round arrays would be shuffled
        # relative to each other across runs.
        rows = []
        for _, fit_res in results:
            client_id = int(fit_res.metrics["client_id"])
            rows.append((client_id, fit_res))
        rows.sort(key=lambda r: r[0])

        client_ids = [r[0] for r in rows]
        num_examples = [r[1].num_examples for r in rows]
        new_weights = [parameters_to_ndarrays(r[1].parameters) for r in rows]
        deltas = [weights_delta(self.previous, w) for w in new_weights]
        blocks = np.stack(
            [output_layer_block(d, self.w_index, self.b_index) for d in deltas]
        )

        self._dump(server_round, client_ids, deltas, blocks)
        self._write_summaries(server_round, rows, client_ids, deltas, blocks, num_examples)

        # D-040. Computed here, once, because `blocks` exists at this point and neither
        # `_shape_and_temporal` (which logs it) nor `select_and_weight` (which may vote
        # on it) receives both. Stashed rather than recomputed so the number the profiler
        # sees is byte-identical to the number the log records.
        from feddiff.federated.similarity import cluster_margin

        self._cluster_margin, self._cluster_margin_diag = cluster_margin(
            blocks,
            seed=self.cfg.seed,
            # D-051. Defaults are 2/"concat", which is the signal every single-pair
            # result on record was measured with. Raised only by the multi-pair config.
            margin_classes=self.cfg.aggregation.margin_classes,
            margin_aggregate=self.cfg.aggregation.margin_aggregate,
            margin_max_k=self.cfg.aggregation.margin_max_k,
        )

        # D-043. Attackers sit in the suspicious cluster nearly every round; honest
        # clients land there occasionally and scattered across different clients, so a
        # trailing mean removes the latter and barely moves the former. Measured, at a
        # fixed cap of 2 % on clean-federation false positives, P1 and P2: detection goes
        # 62.74 % at K=1 to 94.84 % at K=5. The band is applied to THIS value.
        self._cluster_margin_smoothed = {
            int(cid): self._cluster_margin_trailing.update(
                int(cid),
                float(self._cluster_margin[i])
                if self._cluster_margin is not None and i < len(self._cluster_margin)
                else float("nan"),
            )
            for i, cid in enumerate(client_ids)
        }

        # D-041. The pair itself, kept separately: the anchored signal needs the class,
        # not the margin, and it also needs the probe, which does not exist yet here.
        self._most_moved = most_moved_classes(blocks)

        # Cleared HERE, not in `_compute_anchor`, because that method sits behind three
        # early returns in `_compute_probe` (probe off, not a probe round, no previous
        # weights). On any of those rounds it never runs, and a stale score from the
        # previous round would survive into this one. Nothing reads it on a skipped round
        # today — `select_and_weight` falls back to FedAvg when the probe is None — but a
        # stateful signal that silently serves last round's number is a trap, not a
        # feature. Clearing where the round unambiguously begins removes it.
        self._anchor_scores = {}
        self._anchor_class = None

        # Tier 2 signal. Computed during warm-up too (D-025) so the warm-up length itself
        # becomes something the logs can settle rather than an assumption.
        # Client-reported metrics, in client_ids order. Only FedCorr and FedNoRo read
        # these, and only the fields they asked for; everything else here is ground
        # truth that no strategy may use for a decision.
        self._fit_metrics = [r[1].metrics for r in rows]

        probe = self._compute_probe(server_round, client_ids, deltas, rows)

        # D-025: warm-up is plain FedAvg, but `select_and_weight` still RUNS.
        #
        # It has to. FoolsGold, CONTRA and FLDetector accumulate their state inside it -
        # cumulative update directions, L-BFGS curvature pairs, reputation. Skipping the
        # call during warm-up meant they began accumulating at round 6 with the first five
        # rounds missing, which is not the published method and produced no warning. TCS
        # already observed every round via the probe, so the two halves of the same
        # decision disagreed.
        #
        # So: always call it, and during warm-up DISCARD the weights it returns. That is
        # exactly what D-025 says - "signals are still computed and logged" but do not
        # decide - and it now applies to defense state as well as to signals.
        weights, diagnostics = self.select_and_weight(
            server_round, client_ids, deltas, blocks, num_examples, probe
        )
        warmup = self.cfg.aggregation.warmup_rounds or 0
        if server_round <= warmup:
            # Any per-round decision the strategy stashed for `combine` must go too, or
            # warm-up would silently apply it with the wrong scalar weights.
            self.discard_round_decision()
            diagnostics = {
                **{f"warmup_{k}": v for k, v in diagnostics.items()},
                "phase": "warmup",
                "warmup_rounds": warmup,
            }
            weights = np.asarray(num_examples, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (len(client_ids),):
            raise RuntimeError(
                f"select_and_weight returned {weights.shape}, expected ({len(client_ids)},)"
            )
        total = weights.sum()
        if total <= 0:
            raise RuntimeError(
                f"round {server_round}: all client weights are zero — the defense rejected "
                f"every client. Aggregation is undefined."
            )

        aggregated = self.combine(deltas, weights / total)
        updated = [
            p if np.issubdtype(p.dtype, np.integer) else p.astype(np.float32) + a
            for p, a in zip(self.previous, aggregated)
        ]
        self.previous = updated

        rejected = [c for c, w in zip(client_ids, weights) if w <= 0]
        metrics: dict[str, Scalar] = {
            "strategy": self.method_name,
            "n_participants": len(client_ids),
            "n_rejected": len(rejected),
        }
        metrics.update(diagnostics)

        # D-038. Which clients, not how many. `n_rejected` is a count, and a count cannot
        # answer the question this project exists to ask: of the clients a defense threw
        # away, how many were honest-but-noisy? Every strategy writes this, so the P2
        # false-exclusion rate becomes measurable for the BASELINES too, not only FedDiff.
        self._write_client_weights(server_round, client_ids, weights, num_examples)

        self._evaluate_and_log(server_round, updated, client_ids, rejected, rows, metrics)
        return ndarrays_to_parameters(updated), metrics

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}

    # -- internals --------------------------------------------------------

    def _dump(self, server_round, client_ids, deltas, blocks) -> None:
        if not (self.cfg.dump.output_layer or self.cfg.dump.full_update):
            return
        directory = self.run_dir / "updates" / f"round_{server_round:04d}"
        directory.mkdir(parents=True, exist_ok=True)

        if self.cfg.dump.output_layer:
            path = directory / "output_blocks.npz"
            np.savez_compressed(
                path, client_ids=np.asarray(client_ids), blocks=blocks.astype(np.float32)
            )
            self.bytes_dumped += path.stat().st_size

        if self.cfg.dump.full_update:
            for client_id, delta in zip(client_ids, deltas):
                path = directory / f"client_{client_id:04d}_full.npz"
                np.savez_compressed(path, *delta)
                self.bytes_dumped += path.stat().st_size

    def _compute_probe(self, server_round, client_ids, deltas, rows) -> ProbeResult | None:
        """Per-class probe accuracy on the clean root set — FedDiff v1 stage 1 (D-006).

        Writes per-client probe vectors, and — when enabled — a separation report grouped by
        TRUE profile. That report is a diagnostic only: it reads ground truth and is never
        passed to `select_and_weight`. Its purpose is to answer the Phase 5 go/no-go
        question from round 1 rather than at week 10.
        """
        if not self.cfg.signals.probe or self.root_loader is None:
            return None
        if server_round % max(1, self.cfg.signals.probe_every) != 0:
            return None
        if self.previous is None:
            return None

        probe = compute_probe(
            model=self.model,
            root_loader=self.root_loader,
            device=self.device,
            num_classes=self.num_classes,
            round_idx=server_round,
            global_weights=self.previous,
            client_ids=client_ids,
            deltas=deltas,
            target_class=self.cfg.attack.target_class if self.cfg.attack.enabled else None,
            tracker=self.predictions,
            knn_k=self.cfg.signals.knn_k,
            knn_distance=self.cfg.signals.knn_distance,
            want_measures=self.cfg.signals.flipdiffer_measures,
        )

        if probe.measures:
            measure_path = self.run_dir / "signals" / f"measures_{server_round:04d}.json"
            measure_path.parent.mkdir(parents=True, exist_ok=True)
            with measure_path.open("w", encoding="utf-8") as handle:
                json.dump(_json_safe(probe.measures), handle, indent=2)

        path = self.run_dir / "signals" / f"probe_{server_round:04d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(
                {"global": probe.global_record(), "clients": probe.as_records()},
                handle,
                indent=2,
            )

        self._compute_anchor(probe)
        self._shape_and_temporal(server_round, probe)

        if self.cfg.signals.separation_report:
            true_profiles = {
                int(r[1].metrics["client_id"]): str(r[1].metrics.get("true_profile", "unknown"))
                for r in rows
            }
            report = separation_report(
                probe,
                true_profiles,
                self.cfg.attack.source_class if self.cfg.attack.enabled else None,
            )
            report_path = self.run_dir / "signals" / f"separation_{server_round:04d}.json"
            with report_path.open("w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
            if self.tracker is not None:
                self.tracker.log_separation(server_round, report)
                self.tracker.log_probe_table(server_round, probe)
            self._log_separation(server_round, report)

        return probe

    def _compute_anchor(self, probe: ProbeResult) -> None:
        """D-041. Anchored damage for this round, updated ONCE and read twice.

        It runs here rather than in `_shape_and_temporal` because that method returns
        early when the transition matrices are off, and this signal needs only
        `confidence_drop`. It runs before `select_and_weight` (see `aggregate_fit`), so
        the number the profiler votes on is the same object the log records — the
        trailing mean is stateful, and updating it in two places would double-count every
        round.
        """
        self._anchor_scores = {}
        self._anchor_class = None
        if probe is None or self._most_moved is None:
            return
        scores, anchor = anchor_round_scores(
            probe.confidence_drop, self._most_moved,
            self._anchor_trailing, list(probe.client_ids),
        )
        self._anchor_class = int(anchor)
        self._anchor_scores = {
            int(cid): float(scores[i]) for i, cid in enumerate(probe.client_ids)
        }

    def cluster_margin_score(self, client_id: int) -> float:
        """D-043. This round's windowed margin for one client; NaN before it fills."""
        return self._cluster_margin_smoothed.get(int(client_id), float("nan"))

    def anchor_score(self, client_id: int) -> float:
        """This round's anchored score for one client; NaN before the window fills."""
        return self._anchor_scores.get(int(client_id), float("nan"))

    def _shape_and_temporal(self, server_round: int, probe: ProbeResult) -> None:
        """Formulations 2, 3 and 5: Sym, Conc and TCS, per client, per round.

        Computed from That --- the row-normalised induced confusion matrix on the clean
        root set. Written to <run>/signals/shape_*.json alongside the probe vectors.
        """
        if probe is None or probe.confusion is None or not self.cfg.signals.transition:
            return

        # D-037. Produced ONCE over all clients, because "how many others damaged the
        # same class" does not exist inside a single client. It belongs in THIS file
        # rather than only in the separation metrics: characterise.py calibrates bands
        # from shape_*.json, so a signal absent here can never be given a threshold.
        shared = probe.shared_damage()
        worst = probe.worst_class()

        rows = []
        for i, client_id in enumerate(probe.client_ids):
            That = probe.transition(i)
            stats = shape_statistics(That)
            similarity = self.temporal.update(client_id, That)
            stats.update({
                "client_id": int(client_id),
                "round": server_round,
                "tcs": self.temporal.tcs(client_id),
                "tcs_round_similarity": similarity,
                "tcs_observations": self.temporal.observations(client_id),
                "shared_damage": float(shared[i]),
                "worst_class": int(worst[i]),
                # D-041. The signal that decides exclusion. NaN until the trailing
                # window fills, which `_band_vote` turns into an abstention.
                "anchor": self.anchor_score(client_id),
                "anchor_class": (-1 if self._anchor_class is None
                                 else int(self._anchor_class)),
                "anchor_observations": self._anchor_trailing.observations(client_id),
                # D-043. The smoothed value is what the band sees; the raw one below is
                # kept so a different window can be recalibrated from a finished run.
                "cluster_margin_smoothed": self.cluster_margin_score(client_id),
                "cluster_margin_observations":
                    self._cluster_margin_trailing.observations(client_id),
                # D-040. NaN when the clustering was degenerate or there were too few
                # clients; `_band_vote` abstains on NaN rather than guessing.
                "cluster_margin": (
                    float(self._cluster_margin[i])
                    if self._cluster_margin is not None
                    and i < len(self._cluster_margin)
                    else float("nan")
                ),
            })
            rows.append({k: (None if isinstance(v, float) and np.isnan(v) else v)
                         for k, v in stats.items()})

        path = self.run_dir / "signals" / f"shape_{server_round:04d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2)

        self._log_signal_separation(server_round, rows, probe)

    # signal -> does a HIGH value mean adversarial? Kept here rather than in
    # separation.py so the live chart and the profiler cannot disagree about direction:
    # an inverted flag would draw a curve that looks like failure and is success.
    SEPARATION_SIGNALS = {
        # Formulations 2, 3, 5
        "concentration_ratio": True,
        "concentration": True,
        "symmetry": True,
        "offdiag_mass": True,
        "max_asymmetry": True,
        "tcs": True,
        # FlipDiffer_V4 methods 1, 2, 3
        "wrong_confidence": True,     # confidently wrong
        "wrong_entropy": False,       # ... therefore LOW entropy when wrong
        "mean_entropy": False,        # ... and lower entropy overall
        "strangeness": True,
        "reliability": False,
        "instability": False,         # same mistake every round
        "systematic_error": True,
        "knn_agreement": False,       # class dispersed in embedding space
        # D-037, cross-client: several clients destroying the SAME class.
        "shared_damage": True,
        # D-040. The only signal here NOT derived from the probe --- it reads the raw
        # output-layer gradient, the channel LFighter uses.
        "cluster_margin": True,
        # D-041. HIGH is adversarial; no inversion.
        "anchor": True,
        # D-043. The windowed margin the band is actually applied to.
        "cluster_margin_smoothed": True,
    }

    def _log_signal_separation(self, server_round: int, shape_rows: list, probe) -> None:
        """Per-profile means and AUCs, to wandb and to CSV, every round.

        This exists because the signals were being written to disk and nowhere else, so
        the only way to find out whether the method separates the populations was to wait
        for the run to finish and analyse it offline. A 100-round run is several hours;
        learning at round 30 that no signal is working is worth those hours.

        Reads TRUE profiles. Diagnostic only - it runs after the aggregation decision and
        never feeds back into it.
        """
        if self.tracker is None:
            return

        truth = {
            int(m["client_id"]): str(m.get("true_profile", "unknown"))
            for m in self._fit_metrics
        }
        if not truth:
            return

        # Merge this round's shape statistics with its measures, per client.
        merged: dict[int, dict] = {}
        for row in shape_rows:
            merged.setdefault(int(row["client_id"]), {}).update(row)
        if probe is not None and probe.measures:
            for row in probe.measures:
                merged.setdefault(int(row["client_id"]), {}).update(row)
        # `shared_damage` arrives via shape_rows; _shape_and_temporal puts it there so
        # that characterise.py, which reads shape_*.json, can calibrate a band for it.
        rows = [{**v, "client_id": k} for k, v in merged.items()]
        metrics = round_separation(rows, truth, self.SEPARATION_SIGNALS)
        if not metrics:
            return

        # log_metrics, NOT log_round: log_round owns rounds.csv, and a second writer with
        # a different schema loses every row it writes. This CSV goes to its own file.
        self.tracker.log_metrics(server_round, metrics)

        # The CSV needs a FIXED schema, and these metrics do not have one. A signal that
        # is undefined in a round is omitted - `instability` needs two rounds to exist, so
        # round 1 has fewer columns than round 2, and every later row would be written
        # under a header that does not describe it. Emit every expected column every
        # round, blank where the value is missing.
        row = {"round": server_round}
        for name in self.SEPARATION_SIGNALS:
            for profile in ("p1", "p2", "p3"):
                key = f"signal/{name}/{profile}"
                row[key] = metrics.get(key, "")
            for pair in ("p3_vs_p2", "p3_vs_p1", "p2_vs_p1"):
                key = f"auc/{name}/{pair}"
                row[key] = metrics.get(key, "")
        for key in ("auc/BEST_p3_vs_p2", "auc/BEST_p3_vs_p2_signal_count"):
            row[key] = metrics.get(key, "")
        _append_csv(self.run_dir / "separation_signals.csv", row)

        best = metrics.get("auc/BEST_p3_vs_p2")
        if best is not None and server_round % max(1, self.cfg.logging.log_every * 5) == 0:
            top = max(
                ((k.split("/")[1], v) for k, v in metrics.items()
                 if k.startswith("auc/") and k.endswith("/p3_vs_p2")),
                key=lambda kv: kv[1],
            )
            self.logger.info(
                "  separation | best P3-vs-P2 AUC %.3f (%s)%s",
                best, top[0],
                "" if best >= 0.85 else "   <- below 0.85, no usable threshold yet",
            )

    def _log_separation(self, server_round: int, report: dict) -> None:
        """One compact line per profile — the thing to watch during a run."""
        if server_round % max(1, self.cfg.logging.log_every * 5) != 0:
            return
        def fmt(value, spec: str) -> str:
            # separation_report returns None for an all-NaN group (e.g. a fully benign
            # population has no damage to concentrate) — that is legitimate, not an error.
            return "  n/a" if value is None else format(value, spec)

        parts = []
        for profile, stats in report["by_profile"].items():
            piece = (
                f"{profile}: conf-drop {fmt(stats['mean_confidence_drop'], '+.4f')} "
                f"conc {fmt(stats['mean_concentration'], '.3f')}"
            )
            if "mean_source_class_confidence_drop" in stats:
                piece += (
                    f" src-drop "
                    f"{fmt(stats['mean_source_class_confidence_drop'], '+.4f')}"
                )
            parts.append(piece)
        self.logger.info("  probe | %s", "  |  ".join(parts))

    def _write_summaries(
        self, server_round, rows, client_ids, deltas, blocks, num_examples
    ) -> None:
        payload = []
        for i, client_id in enumerate(client_ids):
            fit_res = rows[i][1]
            # Norm accumulated per-tensor. np.concatenate over the whole delta would
            # allocate a fresh ~45 MB array per client per round - 100 of them per round
            # at D-013's client count, for one scalar.
            sq = sum(float(np.dot(d.reshape(-1), d.reshape(-1))) for d in deltas[i])
            payload.append(
                {
                    "client_id": client_id,
                    "round": server_round,
                    "n_samples": num_examples[i],
                    # ground truth, for scoring only
                    "true_profile": fit_res.metrics.get("true_profile"),
                    "mean_loss": fit_res.metrics.get("mean_loss"),
                    "train_accuracy": fit_res.metrics.get("train_accuracy"),
                    "update_norm": float(np.sqrt(sq)),
                    "output_layer_norm": float(np.linalg.norm(blocks[i])),
                    "per_class_row_norm": [
                        float(np.linalg.norm(row)) for row in blocks[i]
                    ],
                }
            )
        path = self.run_dir / "summaries" / f"round_{server_round:04d}.json"
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def _write_client_weights(
        self,
        server_round: int,
        client_ids: list[int],
        weights: np.ndarray,
        num_examples: list[int],
    ) -> None:
        """D-038. Per-client aggregation weight, scored against the true profiles.

        EVERY strategy writes this, not just FedDiff. Without it the only record of a
        defense's decisions is `n_rejected`, a scalar, and the question this project asks
        --- of the clients you discarded, how many were honest-but-noisy? --- cannot be
        answered for any baseline. FedNoRo rejecting 41 of 100 when 20 are adversarial is
        either the strongest evidence in the paper or nothing at all, and a count cannot
        tell the two apart.

        A client counts as EXCLUDED at weight <= 0. Methods that merely down-weight are
        recorded with their actual share, so partial trust is visible rather than being
        flattened into a yes/no.

        The registry is read AFTER the decision and never feeds back into it. These
        numbers are a measurement of what the defense did, not an input to it.
        """
        total = float(np.sum(weights))
        rows = [
            {
                "client_id": int(cid),
                "weight": float(w),
                "share": float(w / total) if total > 0 else 0.0,
                "n_examples": int(n),
                "excluded": bool(w <= 0),
            }
            for cid, w, n in zip(client_ids, weights, num_examples)
        ]
        payload: dict = {
            "round": server_round,
            "method": self.method_name,
            "n_excluded": sum(r["excluded"] for r in rows),
            "clients": rows,
        }

        registry_path = self.run_dir / "client_registry.json"
        if registry_path.exists():
            try:
                with registry_path.open("r", encoding="utf-8") as handle:
                    registry = json.load(handle)
                truth = {int(c["client_id"]): str(c["profile"]) for c in registry["clients"]}
                payload["scored"] = score_weights_against_truth(rows, truth)
            except (OSError, KeyError, ValueError, json.JSONDecodeError):
                # Diagnostics must never take a run down. A missing or malformed registry
                # costs the scored block and nothing else.
                pass

        path = self.run_dir / "signals" / f"weights_{server_round:04d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

        self._track_exclusion(server_round, payload)

    def _track_exclusion(self, server_round: int, payload: dict) -> None:
        """Send the headline metrics to the tracker, every round, for every strategy.

        These are the three numbers the paper is built on and until now they existed only
        in `signals/weights_*.json`, read after the fact by `scripts/exclusion_table.py`.
        Nothing reached wandb, so there was no way to see a defense going wrong before a
        multi-hour run finished — which is exactly how D-041 burned a full 50-round run to
        discover 0 % detection.

        `excl/*` are rates in [0, 1] by TRUE profile. `share/*` is each population's mean
        aggregation share; `share/p2_over_p1` is the ratio the paper quotes, where 1.0
        means honest-noisy clients are treated exactly as benign ones are.

        Diagnostic only: computed after the decision, never fed back into it. A tracker
        failure must not take a run down, hence the broad except — a lost metric is an
        inconvenience, a lost 3-hour run is not.
        """
        scored = payload.get("scored")
        if not scored or self.tracker is None:
            return
        metrics: dict[str, float] = {"excl/n_excluded": float(payload["n_excluded"])}
        for key, name in (
            ("p1_false_exclusion_rate", "excl/p1_benign"),
            ("p2_false_exclusion_rate", "excl/p2_noisy"),
            ("p3_detection_rate", "excl/p3_attacker"),
        ):
            value = scored.get(key)
            if value is not None:
                metrics[name] = float(value)

        shares = scored.get("mean_share") or {}
        for profile in ("p1_benign", "p2_noisy", "p3_attacker"):
            value = shares.get(profile)
            if value is not None:
                metrics[f"share/{profile}"] = float(value)
        p1_share, p2_share = shares.get("p1_benign"), shares.get("p2_noisy")
        if p1_share and p2_share is not None and p1_share > 0:
            metrics["share/p2_over_p1"] = float(p2_share / p1_share)

        try:
            self.tracker.log_metrics(server_round, metrics)
        except Exception:  # noqa: BLE001 - see docstring
            pass

    def _evaluate_and_log(
        self, server_round, weights, client_ids, rejected, rows, metrics
    ) -> None:
        from feddiff.federated.params import set_weights

        set_weights(self.model, weights)
        source = self.cfg.attack.source_class if self.cfg.attack.enabled else None
        target = self.cfg.attack.target_class if self.cfg.attack.enabled else None

        # D-045. `pairs` is None for every single-pair config, in which case `evaluate`
        # takes exactly the path it took before multi-pair existed.
        pairs = self.cfg.attack.pairs if self.cfg.attack.enabled else None
        test = evaluate(
            self.model, self.test_loader, self.device, self.num_classes, source, target,
            pairs=pairs,
        )
        root: EvalResult | None = None
        if self.root_loader is not None:
            root = evaluate(self.model, self.root_loader, self.device, self.num_classes)

        row = {
            "round": server_round,
            "n_participants": len(client_ids),
            "n_rejected": len(rejected),
            "test_loss": test.loss,
            "test_accuracy": test.accuracy,
            "source_class_recall": test.source_class_recall,
            "source_to_target_rate": test.source_to_target_rate,
            "root_accuracy": root.accuracy if root else None,
            "strategy": self.method_name,
        }
        # D-045. Per-pair attack metrics, only when multi-pair flipping is configured.
        #
        # They go to the tracker ONLY, never into `row`. rounds.csv fixes its header from
        # the first row written (see Tracker.log_metrics), so adding columns conditionally
        # would silently drop every later row's keys -- the failure that cost a whole
        # sweep once already. The per-pair numbers also live in summary.json via `extra`.
        pair_metrics = (
            {k: v for k, v in test.extra.items() if k.startswith("attack/")}
            if pairs else {}
        )
        self.history.append(row)
        if pair_metrics and self.tracker is not None:
            try:
                self.tracker.log_metrics(server_round, pair_metrics)
            except Exception:  # noqa: BLE001 - a lost metric must not end a run
                pass
        if self.tracker is not None:
            self.tracker.log_round(server_round, {k: v for k, v in row.items() if k != "round"})
        else:
            _append_csv(self.run_dir / "rounds.csv", row)

        # Per-class probe vector on the clean root set — FedDiff v1 stage 1 input (D-006).
        if root is not None:
            path = self.run_dir / "summaries" / f"root_probe_{server_round:04d}.json"
            with path.open("w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "round": server_round,
                        "global_per_class_accuracy": root.per_class_accuracy.tolist(),
                        "global_accuracy": root.accuracy,
                    },
                    handle,
                    indent=2,
                )

        if server_round % self.cfg.logging.log_every == 0:
            message = (
                f"round {server_round:3d}  acc {test.accuracy:.4f}  loss {test.loss:.4f}"
            )
            if test.source_class_recall is not None:
                message += (
                    f"  src-recall {test.source_class_recall:.4f}"
                    f"  src->tgt {test.source_to_target_rate:.4f}"
                )
            if rejected:
                message += f"  rejected {len(rejected)}"
            self.logger.info(message)


class FedAvg(FedDiffBase):
    """Plain FedAvg — no defense. The reference run.

    Reference: McMahan et al., AISTATS 2017, arXiv:1602.05629 (D-003).
    """

    method_name = "fedavg"


STRATEGIES: dict[str, type[FedDiffBase]] = {
    "fedavg": FedAvg,
}


def _register_defenses() -> None:
    """Import-time registration.

    Done lazily inside a function to avoid a circular import: defenses.py subclasses
    FedDiffBase from this module, so it cannot be imported at the top of it.
    """
    from feddiff.federated.advanced import ADVANCED_DEFENSES
    from feddiff.federated.defenses import DEFENSES
    from feddiff.federated.feddiff import FedDiff
    from feddiff.federated.fnll import FNLL_DEFENSES

    STRATEGIES.update(DEFENSES)
    STRATEGIES.update(ADVANCED_DEFENSES)
    STRATEGIES.update(FNLL_DEFENSES())          # D-030, built lazily: needs FedDiffBase
    STRATEGIES["feddiff"] = FedDiff


def build_strategy(name: str, **kwargs: Any) -> FedDiffBase:
    _register_defenses()
    if name not in STRATEGIES:
        raise ValueError(
            f"unknown aggregation method {name!r}. Implemented: {sorted(STRATEGIES)}."
        )
    return STRATEGIES[name](**kwargs)


def _json_safe(payload):
    """NaN is not valid JSON. Recursively turn it into null so the file parses."""
    if isinstance(payload, dict):
        return {k: _json_safe(v) for k, v in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [_json_safe(v) for v in payload]
    if isinstance(payload, float) and not np.isfinite(payload):
        return None
    if isinstance(payload, (np.integer, np.floating)):
        return _json_safe(payload.item())
    return payload


# One implementation, in tracking.py. This module had a naive duplicate that took its
# field order from whatever dict it was handed, so two rows with different keys were
# written misaligned under one header - no error, and unreadable afterwards.
from feddiff.tracking import _append_csv  # noqa: E402
