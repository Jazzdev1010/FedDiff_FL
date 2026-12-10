"""Federation builder — assembles the whole experimental setup from a config.

This is where every step-2 decision meets:

    D-012  CIFAR-10 + CIFAR-10N          D-016  P2 uses random1 (~17.23%)
    D-013  100 clients, full participation D-017  attack dog(5) -> cat(3)
    D-014  Dirichlet alpha = 0.5          D-018  root set 100, class-balanced
    D-015  40% P1 / 40% P2 / 20% P3       P-003  client ground-truth registry

Order is deliberate: root set is carved BEFORE partitioning, so the server's trusted
reference can never appear in a client's local data (root_set.py explains why).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from feddiff.config import Config
from feddiff.data.cifar_n import load_human_labels
from feddiff.data.datasets import (
    RelabelledSubset,
    clean_labels_of,
    load_raw,
    num_classes,
)
from feddiff.data.partition import (
    dirichlet_partition,
    iid_partition,
    partition_summary,
)
from feddiff.data.populations import Profile, build_client_labels, resolve_attack_pair
from feddiff.data.populations import assign_profiles
from feddiff.data.registry import ClientRegistry
from feddiff.data.root_set import assert_root_set_isolated, carve_root_set


@dataclass
class Federation:
    """Everything a run needs, plus the ground truth to score it against."""

    train_base: Any
    test_base: Any
    clean_labels: np.ndarray
    num_classes: int

    client_indices: list[np.ndarray]
    client_labels: list[np.ndarray]
    profiles: list[Profile]
    registry: ClientRegistry

    root_indices: np.ndarray
    partition_counts: np.ndarray

    def client_dataset(self, client_id: int) -> RelabelledSubset:
        return RelabelledSubset(
            self.train_base,
            self.client_indices[client_id],
            self.client_labels[client_id],
        )

    def root_dataset(self, clean_base: Any) -> RelabelledSubset:
        """Root set always uses CLEAN labels — that is the whole point of it (D-018).

        `clean_base` should be the train set loaded WITHOUT augmentation: the root set is
        used for evaluation-style probing, not training.
        """
        return RelabelledSubset(
            clean_base,
            self.root_indices,
            self.clean_labels[self.root_indices],
        )

    @property
    def num_clients(self) -> int:
        return len(self.client_indices)


def build_federation(cfg: Config, download: bool = True) -> Federation:
    dataset = cfg.data.dataset
    if dataset is None:
        raise ValueError("data.dataset must be set")

    n_classes = num_classes(dataset)
    if cfg.model.num_classes is not None and cfg.model.num_classes != n_classes:
        raise ValueError(
            f"model.num_classes={cfg.model.num_classes} does not match {dataset} "
            f"({n_classes} classes)"
        )

    rng = np.random.default_rng(cfg.seed)

    # --- load, in original order -------------------------------------------
    train_base = load_raw(
        dataset, cfg.data.root, train=True, augment=cfg.data.augment, download=download
    )
    test_base = load_raw(
        dataset, cfg.data.root, train=False, augment=False, download=download
    )
    clean = clean_labels_of(train_base)

    # D-058. cifar100coarse is cifar100's images with the 20 superclass labels. The CIFAR-N
    # file carries `clean_coarse_label` for the training split, so the train labels are read
    # rather than derived. The TEST split has no coarse labels anywhere -- torchvision
    # discards them and the file covers train only -- so the fine->coarse map is recovered
    # from the paired training arrays and applied. `coarse_map_from` refuses if any fine
    # class lands in two superclasses, which is what would happen on a misalignment.
    if dataset == "cifar100coarse":
        from feddiff.data.cifar_n import coarse_map_from, load_clean_coarse

        coarse = load_clean_coarse(cfg.data.cifar_n_dir, clean)
        mapping = coarse_map_from(clean, coarse)
        test_base.targets = mapping[clean_labels_of(test_base)].tolist()
        clean = coarse

    # --- human annotations for the P2 population ---------------------------
    human: np.ndarray | None = None
    needs_human = (cfg.populations.p2_noisy or 0) > 0
    if needs_human:
        if dataset == "mnist":
            raise ValueError(
                "MNIST has no human-annotated noisy labels, so it cannot host a P2 "
                "population. Use cifar10 (D-012), or set populations.p2_noisy: 0."
            )
        variant = cfg.data.cifar_n_variant or "noisy"
        human = load_human_labels(dataset, variant, cfg.data.cifar_n_dir, clean)

    # --- root set first, then partition what remains -----------------------
    if cfg.root_set.enabled:
        if cfg.root_set.size is None:
            raise ValueError("root_set.size must be set when root_set.enabled")
        root_idx, pool = carve_root_set(
            clean, cfg.root_set.size, n_classes, rng, cfg.root_set.class_balanced
        )
    else:
        root_idx = np.array([], dtype=np.int64)
        pool = np.arange(len(clean))

    num_clients = cfg.federation.num_clients
    if num_clients is None:
        raise ValueError("federation.num_clients must be set")

    pool_labels = clean[pool]
    if cfg.partition.scheme == "dirichlet":
        if cfg.partition.alpha is None:
            raise ValueError("partition.alpha must be set for the dirichlet scheme")
        local = dirichlet_partition(
            pool_labels,
            num_clients,
            cfg.partition.alpha,
            rng,
            cfg.partition.min_samples_per_client,
        )
    elif cfg.partition.scheme == "iid":
        local = iid_partition(pool_labels, num_clients, rng)
    else:
        raise ValueError(f"unknown partition scheme: {cfg.partition.scheme!r}")

    # map pool-relative indices back to original dataset indices
    client_indices = [pool[part] for part in local]
    assert_root_set_isolated(root_idx, client_indices)

    # --- profiles and per-client labels ------------------------------------
    fractions = {
        Profile.P1_BENIGN: cfg.populations.p1_benign,
        Profile.P2_NOISY: cfg.populations.p2_noisy,
        Profile.P3_ATTACKER: cfg.populations.p3_attacker,
    }
    if any(v is None for v in fractions.values()):
        raise ValueError("all population fractions must be set (see DECISIONS.md D-015)")
    profiles = assign_profiles(num_clients, fractions, rng)

    attack = None
    if cfg.attack.enabled:
        attack = {
            "source_class": cfg.attack.source_class,
            "target_class": cfg.attack.target_class,
            "flip_rate": cfg.attack.flip_rate,
            # D-045. None for every existing config, in which case `resolve_attack_pair`
            # returns this dict untouched and the behaviour below is exactly as before.
            "pairs": cfg.attack.pairs,
        }

    registry = ClientRegistry()
    client_labels: list[np.ndarray] = []
    # Counts P3 clients only, so pairs are balanced across attackers rather than across
    # client ids -- see `resolve_attack_pair`.
    attacker_ordinal = 0
    for client_id, profile in enumerate(profiles):
        idx = client_indices[client_id]
        if profile is Profile.P3_ATTACKER:
            client_attack = resolve_attack_pair(attack, attacker_ordinal)
            attacker_ordinal += 1
        else:
            client_attack = attack
        labels, info = build_client_labels(profile, idx, clean, human, client_attack, rng)
        client_labels.append(labels)
        registry.add(client_id, profile, idx, labels, info, n_classes)

    counts = partition_summary(client_indices, clean, n_classes)

    return Federation(
        train_base=train_base,
        test_base=test_base,
        clean_labels=clean,
        num_classes=n_classes,
        client_indices=client_indices,
        client_labels=client_labels,
        profiles=profiles,
        registry=registry,
        root_indices=root_idx,
        partition_counts=counts,
    )


def save_partition_plot(federation: Federation, path: str | Path) -> Path | None:
    """Client x class heatmap — the non-IID diagnostic required by plan.md Phase 2.

    Returns None if matplotlib is unavailable rather than failing a run over a figure.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    counts = federation.partition_counts
    colours = {
        Profile.P1_BENIGN: "#22567F",
        Profile.P2_NOISY: "#8F6410",
        Profile.P3_ATTACKER: "#97302F",
    }

    fig, ax = plt.subplots(figsize=(10, max(4, federation.num_clients * 0.09)))
    im = ax.imshow(counts, aspect="auto", cmap="viridis", interpolation="nearest")
    ax.set_xlabel("class")
    ax.set_ylabel("client")
    ax.set_title(
        f"Client x class distribution "
        f"({federation.num_clients} clients, "
        f"{counts.sum()} samples)"
    )
    fig.colorbar(im, ax=ax, label="samples")

    # colour each client's tick by its true profile
    for client_id, profile in enumerate(federation.profiles):
        ax.plot(
            -0.7, client_id, marker="s", markersize=3,
            color=colours[profile], clip_on=False,
        )

    handles = [
        plt.Line2D([], [], marker="s", linestyle="", color=c, label=p.value)
        for p, c in colours.items()
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
