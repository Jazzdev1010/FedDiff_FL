"""Flower simulation driver.

D-023: full Flower simulation with the Ray backend. `run_simulation` spawns one Ray actor
per participating client, so client training genuinely runs in parallel across the two
RTX 3090s.

Two things to know about the Ray backend on this setup:

1. **Fractional GPUs.** `num_gpus: 0.2` lets five clients share one GPU. With 100 clients
   at full participation and 2 GPUs that is 10 concurrent clients. Ray sets
   CUDA_VISIBLE_DEVICES inside each actor, so the assigned device always appears as
   `cuda:0` — never pin `cuda:1` in client code.

2. **Determinism.** Ray's scheduling order is not deterministic, so results arrive in an
   arbitrary order. `FedDiffBase.aggregate_fit` sorts by true client id before doing
   anything, which is what keeps runs seed-reproducible despite that.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from flwr.common import Context
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.simulation import run_simulation

from feddiff.config import Config
from feddiff.data.datasets import load_raw, make_loader
from feddiff.data.federation import Federation
from feddiff.federated.client import build_client_app, resolve_client_device
from feddiff.federated.strategies import FedDiffBase, build_strategy


class _TestView(torch.utils.data.Dataset):
    """Normalises the (image, label) contract for the server-side loaders."""

    def __init__(self, base) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        image, label = self.base[i]
        return image, int(label)


def build_server_loaders(cfg: Config, federation: Federation):
    """Clean test set, and the clean un-augmented root set (D-018).

    Both must serve ground-truth labels. Evaluating against noisy labels would reward a
    model for having learned the noise. The root set is loaded from an un-augmented copy of
    the train split so probing never sees a random crop.
    """
    test_loader = make_loader(
        _TestView(federation.test_base),
        batch_size=256,
        shuffle=False,
        num_workers=cfg.data.num_workers,
    )

    root_loader = None
    if cfg.root_set.enabled and len(federation.root_indices):
        clean_base = load_raw(
            cfg.data.dataset, cfg.data.root, train=True, augment=False, download=False
        )
        root_loader = make_loader(
            federation.root_dataset(clean_base),
            batch_size=128,
            shuffle=False,
            num_workers=0,
        )
    return test_loader, root_loader


def build_server_app(
    cfg: Config,
    model: torch.nn.Module,
    federation: Federation,
    run_dir: Path,
    logger,
    device: torch.device,
    tracker=None,
) -> tuple[ServerApp, dict[str, FedDiffBase]]:
    """Build the ServerApp. The strategy is returned too so the driver can read its history."""
    test_loader, root_loader = build_server_loaders(cfg, federation)
    holder: dict[str, FedDiffBase] = {}

    def server_fn(context: Context) -> ServerAppComponents:
        strategy = build_strategy(
            cfg.aggregation.method,
            cfg=cfg,
            model=model,
            test_loader=test_loader,
            root_loader=root_loader,
            num_classes=federation.num_classes,
            run_dir=run_dir,
            logger=logger,
            device=device,
            tracker=tracker,
        )
        holder["strategy"] = strategy
        return ServerAppComponents(
            strategy=strategy,
            config=ServerConfig(num_rounds=cfg.federation.num_rounds or 1),
        )

    return ServerApp(server_fn=server_fn), holder


def backend_config(cfg: Config) -> dict[str, Any]:
    """Ray resources per client actor.

    Defaults are set in the config (see SimulationCfg). num_gpus is fractional on purpose:
    a ResNet-18 on CIFAR-10 needs well under 24 GB, so packing several clients per GPU is
    what actually makes 100-client full participation fast.
    """
    resources = {
        "num_cpus": cfg.simulation.num_cpus_per_client,
        "num_gpus": (
            cfg.simulation.num_gpus_per_client
            if cfg.device.startswith("cuda") and torch.cuda.is_available()
            else 0.0
        ),
    }
    return {"client_resources": resources}


def run(
    cfg: Config,
    model: torch.nn.Module,
    federation: Federation,
    run_dir: Path,
    logger,
    tracker=None,
) -> list[dict[str, Any]]:
    """Run the whole simulation. Returns the per-round history."""
    device = resolve_client_device(cfg)
    client_app = build_client_app(cfg, federation, device)
    server_app, holder = build_server_app(
        cfg, model, federation, run_dir, logger, device, tracker
    )

    num_supernodes = federation.num_clients
    config = backend_config(cfg)
    logger.info(
        "Flower simulation: %d supernodes, %s CPU / %s GPU per client",
        num_supernodes,
        config["client_resources"]["num_cpus"],
        config["client_resources"]["num_gpus"],
    )

    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=num_supernodes,
        backend_config=config,
    )

    strategy = holder.get("strategy")
    if strategy is None:
        logger.warning("strategy was never constructed — no history to report")
        return []
    logger.info("Update dump: %.1f MB", strategy.bytes_dumped / (1024 * 1024))
    return strategy.history
