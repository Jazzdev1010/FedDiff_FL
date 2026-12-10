"""The Flower client.

One `FedDiffClient` per simulated client. Critically, **there is one class, not three**:
a P1 benign, a P2 honest-noisy and a P3 attacker client run identical code and differ only
in the labels their dataset serves (D-007). Any difference the server observes is therefore
attributable to the data, not to a different training procedure — which is what makes the
comparison fair.

The client reports its true profile in the fit metrics. That is **for logging and scoring
only** — no strategy may read it to make a decision. The registry on disk is the ground
truth; a defense that peeked at it would be cheating.
"""

from __future__ import annotations

import json

import numpy as np
import torch
from flwr.client import Client, ClientApp, NumPyClient
from flwr.common import Context

from feddiff.config import Config
from feddiff.data.datasets import make_loader
from feddiff.data.federation import Federation
from feddiff.federated.params import get_weights, set_weights
from feddiff.models import build_model
from feddiff.seeding import client_seed, seed_everything
from feddiff.training.evaluate import evaluate
from feddiff.training.local import train_local


class FedDiffClient(NumPyClient):
    def __init__(
        self,
        client_id: int,
        cfg: Config,
        federation: Federation,
        device: torch.device,
    ) -> None:
        self.client_id = client_id
        self.cfg = cfg
        self.federation = federation
        self.device = device
        self.model = build_model(cfg)

    # -- Flower interface ------------------------------------------------

    def fit(self, parameters, config):
        round_idx = int(config.get("server_round", 0))

        # Per (client, round) seeding: re-running one client for debugging reproduces
        # exactly what it did inside the full run.
        seed = client_seed(self.cfg.seed, round_idx, self.client_id)
        seed_everything(seed, deterministic=True)

        set_weights(self.model, parameters)
        loader = make_loader(
            self.federation.client_dataset(self.client_id),
            batch_size=self.cfg.train.batch_size,
            shuffle=True,
            num_workers=self.cfg.data.num_workers,
            seed=seed,
        )
        # FNLL statistics are measured on the model AS RECEIVED, before local training.
        # FedCorr and FedNoRo both score the incoming global model against local data;
        # measuring after training would score the model the client just fitted TO those
        # labels, which hides exactly the disagreement both methods look for.
        stats = {}
        if config.get("client_stats"):
            stats = self._fnll_stats(str(config["client_stats"]))

        result = train_local(self.model, loader, self.cfg, self.device)

        metrics = {
            "client_id": self.client_id,
            # Ground truth, for logging and scoring only. Strategies must not read it.
            "true_profile": self.federation.registry[self.client_id].profile,
            "mean_loss": float(result.mean_loss),
            "final_epoch_loss": float(result.final_epoch_loss),
            # Accuracy against the labels the client was GIVEN. For a P3 attacker a high
            # value means it successfully learned the flip — that is signal, not a bug.
            "train_accuracy": float(result.train_accuracy),
        }
        # Flower metrics are scalars only, so vectors travel as JSON strings.
        metrics.update(stats)
        return get_weights(self.model), result.n_samples, metrics

    # -- FNLL client statistics (D-030) ----------------------------------

    @torch.no_grad()
    def _fnll_stats(self, which: str) -> dict:
        """Per-class loss (FedNoRo) and prediction-subspace LID (FedCorr).

        Both are computed against the client's OWN labels, which for a P3 attacker means
        its flipped ones. That is the point of the experiment: these methods assume the
        client is honest about its data, and the statistic an attacker produces is
        whatever its poisoned labels imply.

        One forward pass over local data, unshuffled and unaugmented, so the LID
        neighbourhood is stable and the loss is not measured on random crops.
        """
        from feddiff.signals.fnll_client import lid_from_probs, per_class_loss

        self.model.to(self.device).eval()
        loader = make_loader(
            self.federation.client_dataset(self.client_id),
            batch_size=256, shuffle=False, num_workers=0,
        )

        probs_all, labels_all, loss_all = [], [], []
        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels_t = labels.to(self.device, non_blocking=True)
            logits = self.model(images)
            losses = torch.nn.functional.cross_entropy(logits, labels_t, reduction="none")
            probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels_all.append(labels.numpy())
            loss_all.append(losses.cpu().numpy())

        probs = np.concatenate(probs_all)
        labels_np = np.concatenate(labels_all).astype(int)
        losses_np = np.concatenate(loss_all).astype(np.float64)

        out: dict = {}
        if which in ("fednoro", "both"):
            vector = per_class_loss(losses_np, labels_np, self.federation.num_classes)
            out["per_class_loss"] = json.dumps(
                [None if not np.isfinite(v) else float(v) for v in vector]
            )
        if which in ("fedcorr", "both"):
            out["client_lid"] = float(lid_from_probs(probs))
        return out

    def evaluate(self, parameters, config):
        """Local evaluation on the client's own data, against ITS OWN labels.

        Deliberately not a clean-label metric: it says how well the global model fits what
        this client believes, which is a different quantity from utility. Global accuracy is
        measured server-side on the clean test set.
        """
        set_weights(self.model, parameters)
        loader = make_loader(
            self.federation.client_dataset(self.client_id),
            batch_size=128,
            shuffle=False,
            num_workers=0,
        )
        result = evaluate(self.model, loader, self.device, self.federation.num_classes)
        return (
            float(result.loss),
            result.n_samples,
            {"client_id": self.client_id, "local_accuracy": float(result.accuracy)},
        )


def build_client_app(cfg: Config, federation: Federation, device: torch.device) -> ClientApp:
    """Wrap client construction into a Flower ClientApp.

    `partition-id` is Flower's per-node index and is used directly as our client id, so
    node 7 always holds client 7's partition across every round and every run.
    """

    def client_fn(context: Context) -> Client:
        partition_id = context.node_config.get("partition-id")
        if partition_id is None:
            raise RuntimeError(
                "no 'partition-id' in node_config — run_simulation must be given "
                "num_supernodes so Flower assigns one per client"
            )
        client_id = int(partition_id)
        if not 0 <= client_id < federation.num_clients:
            raise RuntimeError(
                f"partition-id {client_id} outside [0, {federation.num_clients})"
            )
        return FedDiffClient(client_id, cfg, federation, device).to_client()

    return ClientApp(client_fn=client_fn)


def resolve_client_device(cfg: Config) -> torch.device:
    """Device for a simulation worker.

    Ray gives each actor a fractional GPU via `num_gpus`, and sets CUDA_VISIBLE_DEVICES so
    the assigned device always appears as cuda:0 inside the actor. Never pin cuda:1 here.
    """
    if cfg.device.startswith("cuda") and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")
