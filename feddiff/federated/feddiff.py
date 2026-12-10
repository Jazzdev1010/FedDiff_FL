"""The FedDiff aggregator — continuous, per-class trust weighting.

Every other defense in this project is a **filter**: a client is in or out. That
representation cannot express "include this client, carefully", which is the stated core
objective of the research. Three changes fix it.

1. CONTINUOUS TRUST WEIGHTS
   w_i is proportional to n_i * tau_i, where tau_i comes from the ternary verdict rather
   than from a binary accept/reject. Setting `p2_weight: 0.0` collapses FedDiff to a
   conventional binary defense, which makes that ablation free.

2. PER-CLASS TRUST WEIGHTS  <- the aggregation contribution
   A noisy client is unreliable on *some* classes, not all. Its feature extractor is fine;
   only its labels are suspect. So the reduced weight is applied ONLY to the output-layer
   rows of the classes its profile flags, and full weight is kept everywhere else. This is
   the precise expression of "reduce unnecessary data loss", and it does not appear in the
   label-flipping literature.

3. A SAFETY NET UNDERNEATH
   Coordinate-wise trimming is applied after weighting, so a missed attacker still cannot
   dominate a coordinate. Defense in depth costs almost nothing here.

THE PROFILER NEVER SEES GROUND TRUTH. `select_and_weight` is handed measurements only; the
true profiles that arrive in fit metrics are used for logging and scoring, never for a
decision.
"""

from __future__ import annotations

import json

import numpy as np
from flwr.common import NDArrays, Scalar

from feddiff.federated import robust
from feddiff.federated.strategies import FedDiffBase
from feddiff.profiler.ternary import (
    TernaryProfiler,
    Thresholds,
    Verdict,
    gap_band,
    score_against_truth,
    suspect_classes_population,
    verdict_counts,
)
from feddiff.signals.probe import ProbeResult
from feddiff.signals.transition import shape_statistics


class FedDiff(FedDiffBase):
    """Ternary profiling with per-class continuous trust weighting."""

    method_name = "feddiff"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        cfg = self.cfg.aggregation
        # D-056. The last cut the gate licensed, and how many rounds it has been reused
        # for. Never set on a federation where the gate has not opened, which is what
        # makes carrying it safe on a clean run.
        self._last_gap_cut: float | None = None
        self._gap_cut_age: int = 0
        self.profiler = TernaryProfiler(
            Thresholds(
                damage_floor=cfg.damage_floor,
                conc_lo=cfg.conc_lo,
                conc_hi=cfg.conc_hi,
                sym_lo=cfg.sym_lo,
                sym_hi=cfg.sym_hi,
                tcs_lo=cfg.tcs_lo,
                tcs_hi=cfg.tcs_hi,
                # D-033. None unless the measure has been calibrated and enabled.
                wrong_conf_lo=cfg.wrong_conf_lo,
                wrong_conf_hi=cfg.wrong_conf_hi,
                entropy_lo=cfg.entropy_lo,
                entropy_hi=cfg.entropy_hi,
                wrong_entropy_lo=cfg.wrong_entropy_lo,
                wrong_entropy_hi=cfg.wrong_entropy_hi,
                stability_lo=cfg.stability_lo,
                stability_hi=cfg.stability_hi,
                knn_lo=cfg.knn_lo,
                knn_hi=cfg.knn_hi,
                # D-037: the cross-client band.
                shared_damage_lo=cfg.shared_damage_lo,
                shared_damage_hi=cfg.shared_damage_hi,
                # D-040: the output-layer gradient band.
                cluster_margin_lo=cfg.cluster_margin_lo,
                cluster_margin_hi=cfg.cluster_margin_hi,
                # D-041: the anchored-damage band, and the routing it implies.
                anchor_lo=cfg.anchor_lo,
                anchor_hi=cfg.anchor_hi,
                # D-042: which signal alone decides exclusion; None = flat vote.
                exclusion_signal=cfg.exclusion_signal,
                min_votes=cfg.min_votes,
            ),
            enabled_signals=set(cfg.enabled_signals) if cfg.enabled_signals else None,
        )
        # Per-class weights for the current round, [n_clients, num_classes].
        # Stashed here because `combine` needs them and the hook signature carries only
        # scalar weights - scalars cannot express a per-class decision.
        self._per_class: np.ndarray | None = None
        self._last_verdicts: list = []

        # D-049. Checked HERE rather than only in config validation, because
        # `apply_overrides` runs AFTER `load_config` has validated, so a typo in
        # `--set aggregation.exclusion_rule=...` reaches the strategy unchecked and the
        # branch in `select_and_weight` would silently fall back to the band -- a run
        # that looks fine, costs hours, and answers a different question. Raising in
        # __init__ means `--dry-run` catches it before a GPU is touched.
        if cfg.exclusion_rule not in ("band", "gap"):
            raise ValueError(
                f"aggregation.exclusion_rule must be 'band' or 'gap', "
                f"got {cfg.exclusion_rule!r}"
            )

    # -- decision -----------------------------------------------------------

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
        self._per_class = None
        self._last_verdicts = []

        if probe is None or probe.confusion is None:
            # No Tier-2 signal this round: fall back to FedAvg rather than guessing.
            return np.asarray(num_examples, dtype=np.float64), {
                "feddiff": "skipped", "reason": "no probe this round"
            }

        weights = np.zeros(n, dtype=np.float64)
        per_class = np.ones((n, self.num_classes), dtype=np.float64)
        verdicts = []

        # D-037. Computed ONCE for the whole round, not per client: it asks how many
        # OTHER clients damaged the same class, which only exists in the cross-client
        # view. This is the one signal the per-client loop below cannot produce itself.
        shared_damage = probe.shared_damage()

        # D-047. Also computed ONCE per round, and for the same reason as shared_damage:
        # it asks whether THIS client's confidence drop on a class stands out against what
        # the other clients did to that class, which only exists in the cross-client view.
        # Empty list when the rule is "quantile", and the per-client rule in the profiler
        # is left to stand.
        agg = self.cfg.aggregation

        # D-049. The exclusion band, recomputed from THIS round's scores. Setting it on
        # the profiler rather than branching inside it is deliberate: every routing path,
        # every vote and every stage-2 rule stays byte-identical, and the only thing that
        # changed is where the line sits. `inf` is the abstention -- no score reaches it,
        # so `_band_vote` returns NATURAL or ABSTAIN and, under D-042 routing, nobody is
        # excluded that round.
        gap_cut: float | None = None
        if agg.exclusion_rule == "gap":
            gap_cut = gap_band(
                [self.cluster_margin_score(c) for c in client_ids],
                agg.gap_min, agg.gap_max_frac,
                # D-053/D-052. Both default to the single-number D-049 rule: gap_gate
                # None reuses gap_min, and gap_pick "largest" is argmax as shipped.
                gate_gap=agg.gap_gate,
                pick=agg.gap_pick,
            )

            # D-056. When the gate does not open, reuse the last cut it produced.
            #
            # The gate is a statement about THIS round's geometry, not about whether an
            # attacker is present: measured on the three-pair run, qmax/6 + lowest fired
            # in 71 % of rounds and caught 38.55 % overall, which is ~54 % within the
            # rounds it acted on. The other 29 % excluded nobody while the same twenty
            # attackers sat in the federation. Nothing about them changed; only the gap
            # happened to be narrow that round.
            #
            # THIS CANNOT BREAK THE CLEAN-FEDERATION GUARANTEE, and the reason is
            # structural rather than empirical: on a federation with no attacker the
            # largest gap measures 0.009-0.014 against a gate of 0.08, so the gate never
            # opens, `_last_gap_cut` is never set, and there is nothing to carry. Zero
            # exclusions stays zero. A carried cut can only ever extend a decision the
            # gate already licensed.
            #
            # `gap_hold` bounds the staleness. 0 is the D-049 behaviour exactly.
            if gap_cut is None:
                if (agg.gap_hold > 0 and self._last_gap_cut is not None
                        and self._gap_cut_age < agg.gap_hold):
                    gap_cut = self._last_gap_cut
                    self._gap_cut_age += 1
            else:
                self._last_gap_cut = gap_cut
                self._gap_cut_age = 0
            self.profiler.t.cluster_margin_hi = (
                gap_cut if gap_cut is not None else float("inf"))

        pop_suspects: list[list[int]] = []
        if agg.suspect_class_rule == "population":
            pop_suspects = suspect_classes_population(
                probe.confidence_drop, agg.suspect_class_z
            )

        for i, client_id in enumerate(client_ids):
            stats = shape_statistics(probe.transition(i))
            verdict = self.profiler.classify(
                client_id=client_id,
                concentration_ratio=stats["concentration_ratio"],
                symmetry=stats["symmetry"],
                tcs=self.temporal.tcs(client_id),
                offdiag_mass=stats["offdiag_mass"],
                confidence_drop=probe.confidence_drop[i],
                # D-033: the three FlipDiffer measures. NaN when not computed, which
                # `_band_vote` turns into an abstention rather than a guess.
                wrong_confidence=probe.measure(i, "wrong_confidence"),
                mean_entropy=probe.measure(i, "mean_entropy"),
                wrong_entropy=probe.measure(i, "wrong_entropy"),
                instability=probe.measure(i, "instability"),
                knn_agreement=probe.measure(i, "knn_agreement"),
                shared_damage=float(shared_damage[i]),
                # D-040. Produced in aggregate_fit, where the output-layer blocks
                # live; NaN when the clustering was degenerate, which abstains.
                # D-043. The WINDOWED margin, not the per-round one: at a fixed 2 % cap
                # on clean-federation false positives, P1 and P2, smoothing takes
                # detection from 62.74 % to 94.84 %. NaN until the window fills, which
                # abstains - and under routing an abstaining authority excludes nobody.
                cluster_margin=self.cluster_margin_score(client_id),
                # D-041. Computed once per round in `_compute_anchor`, which runs before
                # this hook; read, never recomputed, because the trailing mean is
                # stateful. NaN until the window fills, which abstains — and under
                # routing an abstaining anchor means nobody is excluded that round.
                anchor=self.anchor_score(client_id),
            )
            trust = self._trust(verdict.verdict)

            # D-047. Override the profiler's per-client ranking with the population rule,
            # and -- when asked -- let it speak for CLEAN clients too. Under D-042 routing
            # CLEAN is the RESIDUAL bucket: the authority did not exclude you and stage 2
            # could not call you noisy. A missed attacker lands there by construction, and
            # `ternary.py` blanks its suspect list on the assumption that CLEAN means safe,
            # which D-042 made false. Measured: 71 % of retained attackers on seed 0 and
            # 48 % on seed 3 carried FULL weight on the class they were attacking, every
            # one of them verdict CLEAN.
            #
            # An EXCLUDED client is still moot -- its weight is already zero.
            if pop_suspects and trust > 0:
                speaks = (
                    verdict.verdict is not Verdict.CLEAN
                    or agg.suspect_classes_when_clean
                )
                verdict.suspect_classes = list(pop_suspects[i]) if speaks else []

            # Keep the per-class drops with the verdict so the cutoff can be recalibrated
            # from a finished run instead of costing another one. Ten floats per client
            # per round.
            if probe.confidence_drop is not None:
                verdict.values["confidence_drop"] = [
                    float(v) for v in np.asarray(probe.confidence_drop)[i]
                ]

            verdicts.append(verdict)

            weights[i] = trust * num_examples[i]

            # Per-class: full weight everywhere except the flagged classes, which are
            # additionally scaled. The feature extractor keeps full weight regardless.
            if trust > 0 and verdict.suspect_classes:
                per_class[i, verdict.suspect_classes] = self.cfg.aggregation.suspect_class_weight

        self._per_class = per_class
        self._last_verdicts = verdicts
        self._write_verdicts(server_round, verdicts)

        counts = verdict_counts(verdicts)
        diagnostics: dict[str, Scalar] = {
            "n_clean": counts["clean"],
            "n_noisy": counts["noisy"],
            "n_adversarial": counts["adversarial"],
            "n_ambiguous": counts["ambiguous"],
            # Emitted on EVERY round, including under the band rule where they are NaN
            # and 0. `rounds.csv` fixes its header from the first row written, so a
            # column that appears conditionally silently corrupts every later row.
            "gap/cut": float(gap_cut) if gap_cut is not None else float("nan"),
            "gap/fired": 1.0 if gap_cut is not None else 0.0,
        }

        if weights.sum() <= 0:
            # Everything rejected. Rather than crash a long run, fall back to FedAvg and
            # make the round unmistakable in the log.
            self.logger.warning(
                "round %d: FedDiff rejected every client; falling back to FedAvg for "
                "this round. Thresholds are probably miscalibrated.",
                server_round,
            )
            self._per_class = None
            diagnostics["feddiff"] = "all_rejected_fallback"
            return np.asarray(num_examples, dtype=np.float64), diagnostics

        return weights, diagnostics

    def _trust(self, verdict: Verdict) -> float:
        cfg = self.cfg.aggregation
        if verdict is Verdict.CLEAN:
            return 1.0
        if verdict is Verdict.NOISY:
            return cfg.p2_weight
        if verdict is Verdict.AMBIGUOUS:
            return cfg.ambiguous_weight
        return 0.0  # ADVERSARIAL

    def discard_round_decision(self) -> None:
        """Warm-up: drop this round's per-class trust matrix.

        Without this, warm-up would combine with the per-class weights computed from an
        uncalibrated profiler while using sample-count scalars - a blend of two different
        aggregation rules that is neither FedAvg nor FedDiff. The cross-round temporal
        history is deliberately NOT cleared; it must keep building during warm-up.
        """
        self._per_class = None

    # -- aggregation --------------------------------------------------------

    def combine(self, deltas: list[NDArrays], weights: np.ndarray) -> NDArrays:
        """Weighted mean, with per-class weights on the classifier rows only.

        Everything except `fc.weight` and `fc.bias` uses the scalar weights, because the
        feature extractor is shared and a noisy client's features are not suspect. The
        classifier is aggregated row by row, so a client down-weighted on class 5 still
        contributes fully to classes 0-4 and 6-9.
        """
        base = robust.weighted_mean(deltas, weights)
        if self._per_class is None:
            return base

        out = list(base)
        for index in (self.w_index, self.b_index):
            if index is None:
                continue
            stacked = np.stack([d[index] for d in deltas])          # [n, C, ...] or [n, C]
            # scalar weight x per-class weight, broadcast over the trailing dims
            combined = weights[:, None] * self._per_class            # [n, C]
            shape = combined.shape + (1,) * (stacked.ndim - 2)
            coeffs = combined.reshape(shape)

            total = coeffs.sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                aggregated = np.where(
                    total > 0, (stacked * coeffs).sum(axis=0) / np.maximum(total, 1e-12), 0.0
                )
            out[index] = aggregated.astype(base[index].dtype)

        if self.cfg.aggregation.safety_net:
            # Blend toward the coordinate-wise trimmed mean so a missed attacker cannot
            # dominate any single coordinate. alpha=0 disables it entirely.
            alpha = self.cfg.aggregation.safety_net_weight
            trimmed = robust.trimmed_mean(
                deltas, robust.trim_count(len(deltas), self.cfg.aggregation.trim_ratio)
            )
            out = [(1 - alpha) * o + alpha * t for o, t in zip(out, trimmed)]

        return out

    # -- logging ------------------------------------------------------------

    def _write_verdicts(self, server_round: int, verdicts: list) -> None:
        payload = {
            "round": server_round,
            "counts": verdict_counts(verdicts),
            "clients": [v.as_dict() for v in verdicts],
        }

        # Score against the registry if it is on disk. DIAGNOSTIC ONLY - written after the
        # decision, never read before it.
        registry_path = self.run_dir / "client_registry.json"
        if registry_path.exists():
            try:
                with registry_path.open("r", encoding="utf-8") as handle:
                    registry = json.load(handle)
                truth = {c["client_id"]: c["profile"] for c in registry["clients"]}
                payload["scored"] = score_against_truth(verdicts, truth)
            except (OSError, KeyError, json.JSONDecodeError):
                pass

        path = self.run_dir / "signals" / f"verdicts_{server_round:04d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

        scored = payload.get("scored")
        if scored and server_round % max(1, self.cfg.logging.log_every * 5) == 0:
            def pct(x):
                return "  n/a" if x is None else f"{100 * x:5.1f}%"
            self.logger.info(
                "  feddiff | P2 kept %s  P2 excluded %s  P3 caught %s  ambiguous %d",
                pct(scored["p2_retained_rate"]),
                pct(scored["p2_false_exclusion_rate"]),
                pct(scored["p3_detection_rate"]),
                payload["counts"]["ambiguous"],
            )
