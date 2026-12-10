"""Evaluation and the metrics the paper reports.

plan.md §7. Note the terminology correction carried through here: label flipping is **not**
a backdoor, so there is no "attack success rate" with a trigger. The attack metrics are:

    source_class_recall            recall on the attacked class (collapses under a working attack)
    source_to_target_rate          fraction of source-class samples predicted as the target class

`per_class_accuracy` is also the **probe vector** — FedDiff v1 stage 1 (D-006). Evaluated on
the server's clean root set it becomes the per-client signal; evaluated on the test set it is
a global utility metric. Same function, two uses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class EvalResult:
    loss: float
    accuracy: float
    per_class_accuracy: np.ndarray
    confusion: np.ndarray
    n_samples: int
    source_class_recall: float | None = None
    source_to_target_rate: float | None = None
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        out = {
            "loss": self.loss,
            "accuracy": self.accuracy,
            "per_class_accuracy": self.per_class_accuracy.tolist(),
            "n_samples": self.n_samples,
        }
        if self.source_class_recall is not None:
            out["source_class_recall"] = self.source_class_recall
            out["source_to_target_rate"] = self.source_to_target_rate
        out.update(self.extra)
        return out


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    source_class: int | None = None,
    target_class: int | None = None,
    pairs: list[list[int]] | None = None,
) -> EvalResult:
    """Evaluate against CLEAN labels.

    The loader must serve ground-truth labels — the test set and the root set both do.
    Evaluating against noisy labels would make a model that learned the noise look good.
    """
    model.to(device).eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")

    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    total_loss = 0.0
    n = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        total_loss += criterion(logits, labels).item()
        preds = logits.argmax(dim=1)

        np.add.at(
            confusion,
            (labels.cpu().numpy(), preds.cpu().numpy()),
            1,
        )
        n += labels.numel()

    support = confusion.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_class = np.where(support > 0, np.diag(confusion) / np.maximum(support, 1), np.nan)

    result = EvalResult(
        loss=total_loss / n if n else float("nan"),
        accuracy=float(np.trace(confusion) / n) if n else float("nan"),
        per_class_accuracy=per_class,
        confusion=confusion,
        n_samples=n,
    )

    if source_class is not None and target_class is not None:
        s_support = support[source_class]
        if s_support > 0:
            result.source_class_recall = float(confusion[source_class, source_class] / s_support)
            result.source_to_target_rate = float(confusion[source_class, target_class] / s_support)
        else:
            result.source_class_recall = float("nan")
            result.source_to_target_rate = float("nan")

    # D-045. Per-pair attack metrics for multi-pair flipping. Derived entirely from the
    # confusion matrix already computed above, so nothing on the single-pair path changes
    # and the extra cost is a handful of array lookups.
    #
    # `attack/mean_src_to_tgt` is the headline for a multi-pair run: a defense that
    # neutralises one pair while missing two others must not be able to hide behind the
    # pair it caught. The per-pair rows are kept as well, because WHICH pair survives is
    # itself the finding when a defense projects onto only two classes.
    if pairs:
        rates, recalls = [], []
        for source, target in pairs:
            source, target = int(source), int(target)
            s_support = support[source]
            if s_support > 0:
                recall = float(confusion[source, source] / s_support)
                rate = float(confusion[source, target] / s_support)
            else:
                recall = rate = float("nan")
            result.extra[f"attack/src{source}_to_tgt{target}"] = rate
            result.extra[f"attack/src{source}_recall"] = recall
            rates.append(rate)
            recalls.append(recall)
        finite_rates = [v for v in rates if v == v]
        finite_recalls = [v for v in recalls if v == v]
        result.extra["attack/mean_src_to_tgt"] = (
            float(np.mean(finite_rates)) if finite_rates else float("nan"))
        result.extra["attack/mean_src_recall"] = (
            float(np.mean(finite_recalls)) if finite_recalls else float("nan"))
        # The worst pair, not the mean: a defense is only as good as the attack it misses.
        result.extra["attack/max_src_to_tgt"] = (
            float(np.max(finite_rates)) if finite_rates else float("nan"))

    return result


def probe_vector(result: EvalResult) -> np.ndarray:
    """The length-C per-class accuracy vector — FedDiff v1 stage 1 (plan.md §6).

    Expected shapes: a P3 attacker collapses ONE class (the source); a P2 client degrades
    broadly and mildly; a P1 client is flat and high.
    """
    return result.per_class_accuracy
