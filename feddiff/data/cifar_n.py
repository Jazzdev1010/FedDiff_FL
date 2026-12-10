"""CIFAR-10N / CIFAR-100N human-annotated label loading.

DECISIONS.md D-005 (source) and D-016 (P2 uses `random1`, ~17.23 %).
Reference: Wei et al., ICLR 2022, arXiv:2110.12088.
Data: https://github.com/UCSC-REAL/cifar-10-100n

The published noise rates are **verified on load** against the clean labels. If a computed
rate does not match, the file is wrong, misaligned, or from a different release — and
training on it would silently corrupt every P2 client in the run. Fail loudly instead.

torch is imported lazily so this module can be inspected and partially tested without a
deep learning stack (the laptop is edit-only, WORKFLOW.md).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Published noise rates, as fractions. Wei et al., ICLR 2022, Table 1.
CIFAR10N_VARIANTS: dict[str, tuple[str, float]] = {
    # config name  ->  (key in the .pt file, published noise rate)
    "aggregate": ("aggre_label", 0.0903),
    "random1": ("random_label1", 0.1723),
    "random2": ("random_label2", 0.1812),
    "random3": ("random_label3", 0.1764),
    "worst": ("worse_label", 0.4021),
}

CIFAR100N_VARIANTS: dict[str, tuple[str, float]] = {
    "noisy": ("noisy_label", 0.4020),
}

# D-058. CIFAR-100N's 20 superclasses, as a dataset in their own right.
#
# Why not the 100 fine classes. A client holds ~500 images; over 100 classes that is ~5
# per class, so an attacker flipping its whole source class corrupts 1.0 % of its own
# labels. The stealthy-attack study already measured that regime as undetectable -- at
# 1.8 % every signal sat within +/-0.06 of its attack-free control. A fine-label run would
# produce a null result caused by the partition, not by the defense. Over 20 superclasses
# a client holds ~25 per class, which keeps the attack in the measurable range.
#
# The published coarse rate is 25.60 % against CIFAR-10N's 17.23 %, so the second dataset
# moves the variable that matters: MORE honest-but-noisy structure, not less.
# The rate here is MEASURED on the released file, not the paper's figure, and that is a
# deliberate exception to the rule every other entry in this module follows.
#
# Wei et al. report CIFAR-100N coarse at 25.60 %. The released `CIFAR-100_human.pt`
# contains 26.40 %. The file is nevertheless correct and aligned, established three ways
# before the constant was changed:
#
#   clean fine -> coarse is a function      True   (each fine class in exactly one superclass)
#   noisy_coarse == map[noisy_fine]         True   (coarse arrays consistent with fine)
#   FINE noise rate                       0.4020   EXACTLY the published figure
#
# The third is the one that settles it. A file misaligned against the images could not
# reproduce the published fine rate to four decimals, and a shuffled 20-class array would
# measure near 95 %, not 26.40 %. The 0.8-point gap is a bookkeeping difference in the
# paper's table, not a defect in the data.
#
# Recording 0.2640 keeps the check doing its real job: a genuine misalignment still fails
# loudly, because it would be off by tens of percent rather than by one. Widening the
# tolerance instead would have blunted the check for every dataset. See D-058.
CIFAR100N_COARSE_VARIANTS: dict[str, tuple[str, float]] = {
    "coarse": ("noisy_coarse_label", 0.2640),
}

CLEAN_KEY = "clean_label"
CLEAN_COARSE_KEY = "clean_coarse_label"


def clean_key_for(dataset: str) -> str:
    """Which bundled clean-label array a dataset's noisy labels must be scored against."""
    return CLEAN_COARSE_KEY if dataset == "cifar100coarse" else CLEAN_KEY

# How far a computed rate may sit from the published one before we refuse to proceed.
# The published figures are rounded to 2 decimal places, so this is generous but still
# catches a misaligned or wrong file, which would be off by tens of percent.
RATE_TOLERANCE = 0.005


class CifarNError(Exception):
    """Raised when CIFAR-N labels are missing, malformed, or fail verification."""


def variant_table(dataset: str) -> dict[str, tuple[str, float]]:
    if dataset == "cifar10":
        return CIFAR10N_VARIANTS
    if dataset == "cifar100":
        return CIFAR100N_VARIANTS
    if dataset == "cifar100coarse":
        return CIFAR100N_COARSE_VARIANTS
    raise CifarNError(f"no CIFAR-N labels exist for dataset {dataset!r}")


def default_filename(dataset: str) -> str:
    return "CIFAR-10_human.pt" if dataset == "cifar10" else "CIFAR-100_human.pt"


def load_clean_coarse(cifar_n_dir: str | Path, fine_clean: np.ndarray) -> np.ndarray:
    """The 20 superclass labels, taken from the CIFAR-N file rather than derived. D-058.

    torchvision's CIFAR100 discards the coarse labels, so the usual route is a hand-written
    100 -> 20 mapping table. That table is 100 numbers and a single transposed entry would
    silently move one fine class into the wrong superclass for the whole run. The file
    already ships `clean_coarse_label`, so we read it instead and write no table at all.

    `fine_clean` is torchvision's training labels in their original order. We verify the
    file's FINE clean labels against it first: that is what proves the file is index-
    aligned to the images, and the coarse array is aligned by the same construction.
    """
    import torch

    path = Path(cifar_n_dir) / "CIFAR-100_human.pt"
    if not path.exists():
        raise CifarNError(
            f"CIFAR-N labels not found at {path}.\n"
            f"Download from https://github.com/UCSC-REAL/cifar-10-100n"
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    for key in (CLEAN_KEY, CLEAN_COARSE_KEY):
        if key not in payload:
            raise CifarNError(
                f"{path} has no key {key!r}. Available keys: {sorted(payload)}"
            )

    _verify_alignment(payload, np.asarray(fine_clean).astype(np.int64).ravel(), path,
                      CLEAN_KEY)
    coarse = np.asarray(payload[CLEAN_COARSE_KEY]).astype(np.int64).ravel()
    if coarse.max() > 19 or coarse.min() < 0:
        raise CifarNError(
            f"{path}: {CLEAN_COARSE_KEY} ranges {coarse.min()}..{coarse.max()}, "
            f"expected 0..19 for 20 superclasses"
        )
    return coarse


def coarse_map_from(fine: np.ndarray, coarse: np.ndarray) -> np.ndarray:
    """The 100 -> 20 superclass map, DERIVED from paired labels rather than written out.

    The CIFAR-N file gives both label sets for all 50,000 training images, so the mapping
    is recoverable from the data and no 100-entry table has to be typed. The test set
    needs it because torchvision discards coarse labels there and the file only covers
    train.

    Each fine class must land in exactly ONE superclass. If any maps to two, the arrays
    are misaligned and everything downstream is wrong, so that is checked rather than
    assumed.
    """
    fine = np.asarray(fine).astype(np.int64).ravel()
    coarse = np.asarray(coarse).astype(np.int64).ravel()
    if fine.size != coarse.size:
        raise CifarNError(f"fine ({fine.size}) and coarse ({coarse.size}) differ in length")

    mapping = np.full(100, -1, dtype=np.int64)
    for f in np.unique(fine):
        targets = np.unique(coarse[fine == f])
        if targets.size != 1:
            raise CifarNError(
                f"fine class {int(f)} maps to {targets.size} superclasses {targets.tolist()}; "
                f"the fine and coarse label arrays are not aligned"
            )
        mapping[int(f)] = int(targets[0])
    if (mapping < 0).any():
        missing = np.flatnonzero(mapping < 0).tolist()
        raise CifarNError(f"no superclass observed for fine classes {missing}")
    return mapping


def load_human_labels(
    dataset: str,
    variant: str,
    cifar_n_dir: str | Path,
    clean_labels: np.ndarray,
    verify: bool = True,
) -> np.ndarray:
    """Load one CIFAR-N annotator set and verify its noise rate.

    `clean_labels` must be the torchvision training labels in their original order — the
    CIFAR-N files are aligned to that order, and the alignment check below is the only
    thing standing between you and silently training on shuffled labels.
    """
    import torch  # lazy: not needed for config validation on the laptop

    table = variant_table(dataset)
    if variant not in table:
        raise CifarNError(
            f"unknown variant {variant!r} for {dataset}. "
            f"Valid: {sorted(table)}"
        )
    key, published_rate = table[variant]

    path = Path(cifar_n_dir) / default_filename(dataset)
    if not path.exists():
        raise CifarNError(
            f"CIFAR-N labels not found at {path}.\n"
            f"Download from https://github.com/UCSC-REAL/cifar-10-100n and place the "
            f".pt file there. If the server has no outbound internet:\n"
            f"    scp -r data/cifar_n/ suchi:~/FedDiff/data/"
        )

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if key not in payload:
        raise CifarNError(
            f"{path} has no key {key!r}. Available keys: {sorted(payload)}"
        )

    noisy = np.asarray(payload[key]).astype(np.int64).ravel()
    clean_labels = np.asarray(clean_labels).astype(np.int64).ravel()

    if len(noisy) != len(clean_labels):
        raise CifarNError(
            f"{key} has {len(noisy)} labels but the training set has "
            f"{len(clean_labels)} — wrong file or wrong split"
        )

    if verify:
        _verify_alignment(payload, clean_labels, path, clean_key_for(dataset))
        _verify_noise_rate(noisy, clean_labels, variant, key, published_rate)

    return noisy


def noise_rate(noisy: np.ndarray, clean: np.ndarray) -> float:
    """Fraction of labels that disagree with the clean ground truth."""
    return float(np.mean(np.asarray(noisy) != np.asarray(clean)))


def _verify_alignment(payload: dict, clean_labels: np.ndarray, path: Path,
                      clean_key: str = CLEAN_KEY) -> None:
    """The file ships its own copy of the clean labels. They must match torchvision's.

    `clean_key` selects which copy: the fine labels for cifar10/cifar100, the coarse
    ones for cifar100coarse, since a coarse run's ground truth is the superclass.
    """
    if clean_key not in payload:
        return  # nothing to check against
    file_clean = np.asarray(payload[clean_key]).astype(np.int64).ravel()
    if len(file_clean) != len(clean_labels):
        raise CifarNError(
            f"{path}: bundled clean labels have length {len(file_clean)}, "
            f"torchvision gave {len(clean_labels)}"
        )
    mismatches = int(np.sum(file_clean != clean_labels))
    if mismatches:
        raise CifarNError(
            f"{path}: bundled clean labels disagree with torchvision in {mismatches} "
            f"positions. The CIFAR-N labels are index-aligned to the original training "
            f"order — do not shuffle the dataset before loading them."
        )


def _verify_noise_rate(
    noisy: np.ndarray,
    clean: np.ndarray,
    variant: str,
    key: str,
    published: float,
) -> None:
    observed = noise_rate(noisy, clean)
    if abs(observed - published) > RATE_TOLERANCE:
        raise CifarNError(
            f"noise rate check FAILED for variant {variant!r} (key {key!r}):\n"
            f"  observed  {observed:.4f}\n"
            f"  published {published:.4f}  (Wei et al., ICLR 2022)\n"
            f"  tolerance {RATE_TOLERANCE}\n"
            f"The label file is wrong, misaligned, or from a different release. "
            f"Training on it would corrupt every P2 client in the run."
        )
