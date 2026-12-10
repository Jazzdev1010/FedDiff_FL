"""Per-class probe accuracy — FedDiff v1 stage 1.

DECISIONS.md D-006 (root set permitted), D-018 (100 samples, class-balanced).
plan.md §5.3 and §6.

The idea: apply each client's update to the global model, then evaluate the resulting model
**per class** on the server's small clean root set. The shape of that length-C vector is the
signal.

    P1 benign        flat and high
    P2 honest-noisy  broadly, mildly depressed
    P3 attacker      ONE class collapses (the source class), the rest look fine

Two measurements, not one, and the second matters more than it looks:

* `accuracy[c]`   — hard per-class accuracy. Interpretable, and what the plan specifies.
* `confidence[c]` — mean softmax probability assigned to the true class. Continuous.

D-018 fixed the root set at 100 samples, i.e. 10 per class on CIFAR-10. Hard accuracy
therefore moves in 10-percentage-point steps, which is coarse for a discriminator. Mean
confidence is continuous and gives usable resolution at the same root-set size, so it
mitigates the known cost recorded in D-018 without weakening the assumption. Both are
logged; Phase 5 decides which separates better.

Also computed: `source_to_target[c]` — the fraction of class-c root samples the client's
model sends to the configured attack target. For a dog->cat attacker this should light up at
c = 5 specifically, which is a sharper fingerprint than a bare accuracy drop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - laptop without torch (WORKFLOW.md)
    # ProbeResult and separation_report are pure NumPy and must stay importable so their
    # tests run on the edit-only laptop. compute_probe needs torch and raises if called.
    torch = None  # type: ignore[assignment]


@dataclass
class ProbeResult:
    """Probe vectors for one round."""

    round_idx: int
    client_ids: list[int]
    global_accuracy: np.ndarray          # [C]
    global_confidence: np.ndarray        # [C]
    accuracy: np.ndarray                 # [n_clients, C]
    confidence: np.ndarray               # [n_clients, C]
    source_to_target: np.ndarray | None  # [n_clients, C] or None
    # [n_clients, C, C] raw counts; row-normalised these become That, the induced
    # transition matrix that feeds Sym and TCS (signals/transition.py).
    confusion: np.ndarray | None = None
    global_confusion: np.ndarray | None = None
    # One dict per client, in client_ids order: the three FlipDiffer measures.
    # Empty when signals.flipdiffer_measures is off.
    measures: list[dict] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def measure(self, i: int, name: str, default=float("nan")):
        """One measure for client i, or `default` if measures were not computed."""
        if not self.measures:
            return default
        return self.measures[i].get(name, default)

    @property
    def accuracy_drop(self) -> np.ndarray:
        """global - client, per class. Positive means the client hurt that class."""
        return self.global_accuracy[None, :] - self.accuracy

    @property
    def confidence_drop(self) -> np.ndarray:
        return self.global_confidence[None, :] - self.confidence

    def concentration(self) -> np.ndarray:
        """How concentrated each client's damage is on a single class.

        max(drop) / sum(drop) over positive drops. Near 1 means one class took almost all
        the damage (the targeted-flip signature); near 1/C means it is spread evenly (the
        diffuse-noise signature).

        This is the cheapest available version of the plan.md §4.3 concentration property,
        computed on the probe vector rather than the transition matrix.
        """
        drop = np.clip(self.confidence_drop, 0.0, None)
        total = drop.sum(axis=1)
        peak = drop.max(axis=1)
        out = np.full(len(self.client_ids), np.nan, dtype=np.float64)
        nonzero = total > 1e-12
        out[nonzero] = peak[nonzero] / total[nonzero]
        return out

    def worst_class(self) -> np.ndarray:
        """The class each client damaged most, relative to the global model. [n_clients]

        argmax of `confidence_drop`. NaN rows (a client whose probe failed) return -1 so
        they take part in nothing downstream rather than aliasing onto class 0.
        """
        drop = self.confidence_drop
        usable = np.isfinite(drop).any(axis=1)
        out = np.full(len(self.client_ids), -1, dtype=np.int64)
        if usable.any():
            out[usable] = np.nanargmax(drop[usable], axis=1)
        return out

    def shared_damage(self) -> np.ndarray:
        """How many OTHER clients damaged the same class, weighted by how badly.

        THE CROSS-CLIENT SIGNAL. Every other statistic in this project is computed for
        one client in isolation, and all of them sit between 0.72 and 0.77 separating
        adversarial from benign. That ceiling is structural: an attack is not a property
        of a client, it is a property of a GROUP. Several attackers damage the SAME class
        every round; honest clients are each weakest on whatever class they happen to be
        weakest on, and it moves between rounds.

        A per-client scalar cannot express "three other clients agree with me". This can:

            shared_damage_i = (clients sharing i's worst class, excluding i) * depth_i

        The depth weighting is not decoration --- measured on a finished run, bare
        agreement scores 0.771 against benign while agreement x depth scores 0.901. The
        attacked class is genuinely hard for everyone, so several honest clients are also
        weakest there; counting heads cannot tell "a few are mediocre here" from "several
        destroyed this". Multiplying by the damage can.

        LIMITATION, to state in the paper: this detects COORDINATION. A lone attacker has
        nobody to agree with and scores like an honest client, and an adaptive adversary
        that assigns a different target class per client defeats it. The threat model of
        D-007 --- one fixed source->target pair shared by every attacker --- is what makes
        it work.
        """
        worst = self.worst_class()
        n = len(self.client_ids)
        out = np.full(n, np.nan, dtype=np.float64)
        valid = worst >= 0
        if not valid.any():
            return out

        drop = self.confidence_drop
        depth = np.where(valid, drop[np.arange(n), np.maximum(worst, 0)], np.nan)
        # Only positive damage counts. A client whose "worst" class is still better than
        # the global model has damaged nothing, and must not be scored for agreeing.
        depth = np.clip(depth, 0.0, None)

        counts = np.bincount(worst[valid], minlength=self.confidence.shape[1])
        shared = np.zeros(n, dtype=np.float64)
        shared[valid] = counts[worst[valid]] - 1      # excluding the client itself

        out[valid] = shared[valid] * depth[valid]
        return out

    def as_records(self) -> list[dict]:
        """One JSON-serialisable row per client, for the round summary."""
        conc = self.concentration()
        rows = []
        for i, client_id in enumerate(self.client_ids):
            row = {
                "client_id": int(client_id),
                "round": self.round_idx,
                "probe_accuracy": self.accuracy[i].tolist(),
                "probe_confidence": self.confidence[i].tolist(),
                "accuracy_drop": self.accuracy_drop[i].tolist(),
                "confidence_drop": self.confidence_drop[i].tolist(),
                "worst_class_by_confidence": int(np.argmax(self.confidence_drop[i])),
                "concentration": None if np.isnan(conc[i]) else float(conc[i]),
            }
            if self.source_to_target is not None:
                row["source_to_target"] = self.source_to_target[i].tolist()
            rows.append(row)
        return rows

    def transition(self, i: int) -> np.ndarray:
        """That for client i: the row-normalised induced confusion matrix.

        NOT the label transition matrix T of the formulation, which conditions on the true
        label and is unobservable server-side. This is its observable effect on clean data.
        See signals/transition.py for the full explanation.
        """
        from feddiff.signals.transition import induced_transition

        if self.confusion is None:
            raise ValueError("no confusion matrices on this ProbeResult")
        return induced_transition(self.confusion[i])

    def global_record(self) -> dict:
        return {
            "round": self.round_idx,
            "global_probe_accuracy": self.global_accuracy.tolist(),
            "global_probe_confidence": self.global_confidence.tolist(),
        }


@dataclass
class ForwardPass:
    """Raw per-sample outputs of one root-set pass. Everything else derives from this.

    Introduced when the three FlipDiffer measures were added. `_probe_once` used to return
    a 4-tuple of pre-aggregated per-class vectors, which meant every new statistic needed
    another element in that tuple and another forward pass to compute it. Keeping the raw
    arrays instead means entropy, prediction consistency and kNN agreement all come out of
    the SAME pass - the marginal cost of all three measures together is one forward hook,
    not three more passes over the root set.

    The researcher intends to keep adding measures, so this is the extension point: add a
    function in signals/measures.py that consumes a ForwardPass, and nothing here changes.
    """

    probs: np.ndarray                    # [N, C] softmax
    labels: np.ndarray                   # [N] true classes
    preds: np.ndarray                    # [N] argmax
    features: np.ndarray | None = None   # [N, D] penultimate embedding, for kNN


def _forward_pass(model, loader, device, want_features: bool) -> ForwardPass:
    """One pass over the root set, keeping the raw outputs.

    Features are captured with a forward hook on the classifier, so the penultimate
    embedding is whatever the model itself feeds its output layer - no assumption about
    architecture beyond the `output_layer_name()` contract that already exists.
    """
    from feddiff.models import output_layer_name

    model.to(device).eval()

    captured: list[np.ndarray] = []
    handle = None
    if want_features:
        def hook(_module, inputs, _output):
            captured.append(inputs[0].detach().cpu().numpy())
        handle = getattr(model, output_layer_name()).register_forward_hook(hook)

    all_probs, all_labels = [], []
    try:
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                all_probs.append(torch.softmax(model(images), dim=1).cpu().numpy())
                all_labels.append(labels.numpy())
    finally:
        if handle is not None:
            handle.remove()          # a leaked hook would fire during training too

    probs = np.concatenate(all_probs).astype(np.float64)
    labels = np.concatenate(all_labels).astype(int)
    features = np.concatenate(captured).astype(np.float64) if captured else None
    return ForwardPass(probs=probs, labels=labels, preds=probs.argmax(axis=1), features=features)


def _per_class_stats(
    pass_: ForwardPass,
    num_classes: int,
    target_class: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Per-class accuracy, mean true-class confidence, to-target rate, and confusion.

    The confusion matrix is what feeds Sym and TCS (signals/transition.py): row-normalised
    it becomes That, the induced transition matrix.
    """
    labels, preds, probs = pass_.labels, pass_.preds, pass_.probs

    confusion = np.zeros((num_classes, num_classes), dtype=np.float64)
    np.add.at(confusion, (labels, preds), 1)

    correct = np.zeros(num_classes, dtype=np.float64)
    conf_sum = np.zeros(num_classes, dtype=np.float64)
    to_target = np.zeros(num_classes, dtype=np.float64)
    support = np.zeros(num_classes, dtype=np.float64)

    for c in range(num_classes):
        mask = labels == c
        n = int(mask.sum())
        if not n:
            continue
        support[c] = n
        correct[c] = int((preds[mask] == c).sum())
        conf_sum[c] = float(probs[mask, c].sum())
        if target_class is not None:
            to_target[c] = int((preds[mask] == target_class).sum())

    safe = np.maximum(support, 1.0)
    accuracy = np.where(support > 0, correct / safe, np.nan)
    confidence = np.where(support > 0, conf_sum / safe, np.nan)
    rate = np.where(support > 0, to_target / safe, np.nan) if target_class is not None else None
    return accuracy, confidence, rate, confusion


def _probe_once(model, loader, device, num_classes, target_class):
    """Backwards-compatible wrapper: the four per-class vectors, as before."""
    return _per_class_stats(
        _forward_pass(model, loader, device, want_features=False), num_classes, target_class
    )


def compute_probe(
    model,
    root_loader,
    device,
    num_classes: int,
    round_idx: int,
    global_weights: list[np.ndarray],
    client_ids: list[int],
    deltas: list[list[np.ndarray]],
    target_class: int | None = None,
    tracker=None,
    knn_k: int = 5,
    knn_distance: str = "euclidean",
    want_measures: bool = False,
) -> ProbeResult:
    """Probe the global model and every client's post-training model.

    `model` is used as scratch space: its weights are overwritten repeatedly and restored to
    `global_weights` before returning, so the caller's model is left exactly as it was.

    Cost is one forward pass over the root set per client. With D-018's 100-sample root set
    that is 100 images per client, so ~10k images per round at 100 clients — negligible next
    to local training, and worth it for a signal computed every round.
    """
    if torch is None:
        raise RuntimeError("compute_probe requires torch")
    from feddiff.federated.params import set_weights

    from feddiff.signals import measures as M

    set_weights(model, global_weights)
    g_pass = _forward_pass(model, root_loader, device, want_features=want_measures)
    g_acc, g_conf, _, g_conf_mat = _per_class_stats(g_pass, num_classes, target_class)

    accuracy = np.empty((len(client_ids), num_classes), dtype=np.float64)
    confidence = np.empty_like(accuracy)
    rates = np.empty_like(accuracy) if target_class is not None else None
    confusions = np.empty((len(client_ids), num_classes, num_classes), dtype=np.float64)

    per_client_measures: list[dict] = []

    for i, delta in enumerate(deltas):
        client_weights = [
            g if np.issubdtype(g.dtype, np.integer) else g.astype(np.float32) + d
            for g, d in zip(global_weights, delta)
        ]
        set_weights(model, client_weights)
        # ONE pass per client. Accuracy, confidence, the confusion matrix and all three
        # FlipDiffer measures are derived from it - adding the measures costs a forward
        # hook, not three more passes over the root set.
        client_pass = _forward_pass(model, root_loader, device, want_features=want_measures)
        acc, conf, rate, conf_mat = _per_class_stats(client_pass, num_classes, target_class)
        accuracy[i] = acc
        confidence[i] = conf
        confusions[i] = conf_mat
        if rates is not None and rate is not None:
            rates[i] = rate

        if want_measures:
            row: dict = {"client_id": int(client_ids[i])}
            # 1. measures and threshold
            row.update(M.threshold_measures(client_pass.probs, client_pass.labels, num_classes))
            # 2. model prediction-based - needs the cross-round tracker
            if tracker is not None:
                tracker.update(client_ids[i], client_pass.preds, client_pass.labels)
                row.update(tracker.measures(client_ids[i], client_pass.labels))
            # 3. kNN in the client's own embedding of the root set
            if client_pass.features is not None:
                row.update(
                    M.knn_agreement(
                        client_pass.features, client_pass.labels, num_classes,
                        k=knn_k, distance=knn_distance,
                    )
                )
            per_client_measures.append(row)

    set_weights(model, global_weights)  # leave the caller's model untouched

    return ProbeResult(
        round_idx=round_idx,
        client_ids=list(client_ids),
        global_accuracy=g_acc,
        global_confidence=g_conf,
        accuracy=accuracy,
        confidence=confidence,
        source_to_target=rates,
        confusion=confusions,
        global_confusion=g_conf_mat,
        measures=per_client_measures,
    )


def separation_report(
    result: ProbeResult,
    true_profiles: dict[int, str],
    source_class: int | None = None,
) -> dict:
    """Group the probe statistics by TRUE profile.

    This is a **diagnostic**, not part of any decision path — it reads ground truth, so no
    strategy may use it. Its job is to answer the Phase 5 go/no-go question early: if the
    three profiles never separate on these numbers, that is worth knowing at round 10 rather
    than at week 10.
    """
    def nanmean_or_none(values: np.ndarray) -> float | None:
        """np.nanmean warns and returns NaN on an all-NaN slice.

        That case is legitimate — a fully benign group has no damage to concentrate — so it
        is reported as None instead of a warning plus an unserialisable NaN.
        """
        values = np.asarray(values, dtype=np.float64)
        if values.size == 0 or np.all(np.isnan(values)):
            return None
        return float(np.nanmean(values))

    groups: dict[str, list[int]] = {}
    for i, client_id in enumerate(result.client_ids):
        profile = true_profiles.get(client_id, "unknown")
        groups.setdefault(profile, []).append(i)

    conc = result.concentration()
    report: dict = {"round": result.round_idx, "by_profile": {}}

    for profile, rows in sorted(groups.items()):
        idx = np.asarray(rows)
        entry = {
            "count": len(rows),
            "mean_accuracy_drop": nanmean_or_none(result.accuracy_drop[idx]),
            "mean_confidence_drop": nanmean_or_none(result.confidence_drop[idx]),
            "mean_concentration": nanmean_or_none(conc[idx]),
            "mean_worst_class_drop": nanmean_or_none(
                np.nanmax(result.confidence_drop[idx], axis=1)
            ),
        }
        if source_class is not None:
            entry["mean_source_class_confidence_drop"] = nanmean_or_none(
                result.confidence_drop[idx, source_class]
            )
            if result.source_to_target is not None:
                entry["mean_source_to_target_rate"] = nanmean_or_none(
                    result.source_to_target[idx, source_class]
                )
        report["by_profile"][profile] = entry

    return report
