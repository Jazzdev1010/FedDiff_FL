"""Data layer: label sources, partitioning, client profiles, root set, registry."""

from feddiff.data.cifar_n import (
    CIFAR10N_VARIANTS,
    CIFAR100N_VARIANTS,
    CifarNError,
    load_human_labels,
    noise_rate,
)
from feddiff.data.partition import (
    PartitionError,
    dirichlet_partition,
    iid_partition,
    partition_summary,
)
from feddiff.data.populations import (
    ORDER,
    Profile,
    apply_label_flip,
    assign_profiles,
    build_client_labels,
)
from feddiff.data.registry import ClientRecord, ClientRegistry
from feddiff.data.root_set import (
    RootSetError,
    assert_disjoint,
    assert_root_set_isolated,
    carve_root_set,
)

__all__ = [
    "CIFAR10N_VARIANTS",
    "CIFAR100N_VARIANTS",
    "CifarNError",
    "ClientRecord",
    "ClientRegistry",
    "ORDER",
    "PartitionError",
    "Profile",
    "RootSetError",
    "apply_label_flip",
    "assert_disjoint",
    "assert_root_set_isolated",
    "assign_profiles",
    "build_client_labels",
    "carve_root_set",
    "dirichlet_partition",
    "iid_partition",
    "load_human_labels",
    "noise_rate",
    "partition_summary",
]
