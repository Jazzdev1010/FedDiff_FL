"""Dataset loading and the per-client relabelled view.

The load order matters and is load-bearing:

    torchvision train set (ORIGINAL, UNSHUFFLED order)
        -> clean_labels                     aligned to that order
        -> CIFAR-N human labels             aligned to that same order  (cifar_n.py verifies)
        -> carve root set                   removes those indices from the pool
        -> Dirichlet partition of the rest  disjoint client index sets
        -> per-client label construction    clean / human / flipped

CIFAR-N labels are index-aligned to the original training order. If the dataset were
shuffled before the labels were attached, every P2 client would train on labels belonging
to other images — a silent corruption that would look like extreme natural noise. Nothing
here shuffles; only index arrays are permuted, and the images are always addressed through
their original index.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

# Per-channel statistics. CIFAR figures are the standard values used across the
# comparison literature; MNIST likewise.
_STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    # D-058. Identical images to cifar100 -- only the label granularity differs.
    "cifar100coarse": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "mnist": ((0.1307,), (0.3081,)),
}

_NUM_CLASSES = {"cifar10": 10, "cifar100": 100, "cifar100coarse": 20, "mnist": 10}


class DatasetError(Exception):
    """Raised when a dataset cannot be loaded or is inconsistent with the config."""


def num_classes(dataset: str) -> int:
    if dataset not in _NUM_CLASSES:
        raise DatasetError(f"unknown dataset {dataset!r}")
    return _NUM_CLASSES[dataset]


def build_transforms(dataset: str, train: bool, augment: bool = True):
    """Standard CIFAR augmentation: 4-pixel pad + random crop, horizontal flip.

    NOTE (honesty flag): LFighter does not report its augmentation. This is the standard
    CIFAR recipe, not a reproduced setting — see DECISIONS.md D-022. `augment: false`
    turns it off for an ablation.
    """
    mean, std = _STATS[dataset]
    steps = []
    if train and augment and dataset in ("cifar10", "cifar100", "cifar100coarse"):
        steps += [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(steps)


def load_raw(
    dataset: str,
    root: str | Path,
    train: bool,
    augment: bool = True,
    download: bool = True,
):
    """Load a torchvision dataset in its ORIGINAL order. Never shuffle here."""
    root = str(root)
    tf = build_transforms(dataset, train=train, augment=augment)
    try:
        if dataset == "cifar10":
            return datasets.CIFAR10(root, train=train, transform=tf, download=download)
        if dataset in ("cifar100", "cifar100coarse"):
            # D-058. Same images either way; the coarse variant only swaps the labels,
            # which federation.py does from the CIFAR-N file rather than here.
            return datasets.CIFAR100(root, train=train, transform=tf, download=download)
        if dataset == "mnist":
            return datasets.MNIST(root, train=train, transform=tf, download=download)
    except RuntimeError as exc:  # download disabled or failed
        raise DatasetError(
            f"could not load {dataset} from {root}: {exc}\n"
            f"If the server has no outbound internet, download on the laptop and copy up:\n"
            f"    scp -r data/ suchi:~/FedDiff/data/"
        ) from exc
    raise DatasetError(f"unknown dataset {dataset!r}")


def clean_labels_of(raw_dataset) -> np.ndarray:
    """Extract labels as a NumPy array, in the dataset's original order."""
    targets = raw_dataset.targets
    if isinstance(targets, torch.Tensor):
        return targets.numpy().astype(np.int64)
    return np.asarray(targets, dtype=np.int64)


class RelabelledSubset(Dataset):
    """A client's local dataset: a slice of the base set with its own label array.

    `labels[i]` is the label the client trains on for `indices[i]`. That may be the clean
    label (P1), a human annotation (P2), or a flipped one (P3) — the client cannot tell,
    and neither can the training loop. That is the point: honest and malicious clients run
    identical code, so any difference the server sees comes from the data (D-007).
    """

    def __init__(self, base, indices: np.ndarray, labels: np.ndarray) -> None:
        if len(indices) != len(labels):
            raise DatasetError(
                f"indices ({len(indices)}) and labels ({len(labels)}) must be the same length"
            )
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        image, _ = self.base[int(self.indices[i])]  # the base label is discarded
        return image, int(self.labels[i])


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int | None = None,
    drop_last: bool = False,
) -> DataLoader:
    """DataLoader with reproducible shuffling and worker seeding."""
    from feddiff.seeding import seed_worker

    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
    )
