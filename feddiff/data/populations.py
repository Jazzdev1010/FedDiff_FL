"""Client profile assignment and per-client label construction.

This is the experimental backbone (plan.md §4.2). Every client gets exactly one profile,
and its profile determines where its labels come from:

    P1 benign      -> clean labels
    P2 honest-noisy -> CIFAR-N human annotations (D-016: random1, ~17.23%)
    P3 attacker     -> clean labels with source->target flips applied (D-017: dog->cat, 1.0)

Two things matter here and are easy to get wrong:

1. Flips are applied **at partition time**, as a label-table transform — not inside the
   training loop. That keeps the client training code byte-identical for honest and
   malicious peers, so any difference the server sees comes from the data, not from a
   different code path. (D-007)

2. The **true** profile of every client is recorded, not inferred. Detection metrics and
   every Phase 5 plot depend on it. (P-003)

Pure NumPy — no torch — so this is tested on the laptop.
"""

from __future__ import annotations

from enum import Enum

import numpy as np


class Profile(str, Enum):
    P1_BENIGN = "p1_benign"
    P2_NOISY = "p2_noisy"
    P3_ATTACKER = "p3_attacker"


ORDER = (Profile.P1_BENIGN, Profile.P2_NOISY, Profile.P3_ATTACKER)


def assign_profiles(
    num_clients: int,
    fractions: dict[Profile, float],
    rng: np.random.Generator,
) -> list[Profile]:
    """Assign a profile to each client id.

    Counts are computed by largest-remainder so they sum to exactly `num_clients` — a
    naive round() can leave the total one over or under, which would silently drop a client.
    Assignment is then shuffled so profile does not correlate with client id (it would
    otherwise correlate with the Dirichlet partition order).
    """
    for profile in ORDER:
        if profile not in fractions:
            raise ValueError(f"missing fraction for {profile.value}")
    total = sum(fractions[p] for p in ORDER)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"fractions must sum to 1.0, got {total}")

    exact = {p: fractions[p] * num_clients for p in ORDER}
    counts = {p: int(np.floor(exact[p])) for p in ORDER}
    remainder = num_clients - sum(counts.values())
    # hand out the leftover to the largest fractional parts
    by_frac = sorted(ORDER, key=lambda p: exact[p] - counts[p], reverse=True)
    for p in by_frac[:remainder]:
        counts[p] += 1

    assigned: list[Profile] = []
    for profile in ORDER:
        assigned.extend([profile] * counts[profile])

    order = rng.permutation(num_clients)
    return [assigned[i] for i in order]


def apply_label_flip(
    labels: np.ndarray,
    source_class: int,
    target_class: int,
    flip_rate: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Relabel `flip_rate` of the source-class samples as the target class.

    Returns the new label array and how many labels actually changed. The count is
    recorded per client so the registry stores the realised flip rate, not the intended
    one — a client holding few source-class samples flips fewer than the config implies,
    and metrics must reflect what happened.
    """
    if source_class == target_class:
        raise ValueError("source_class and target_class must differ")
    if not 0.0 <= flip_rate <= 1.0:
        raise ValueError(f"flip_rate must be in [0, 1], got {flip_rate}")

    out = np.array(labels, copy=True)
    source_idx = np.where(out == source_class)[0]
    if len(source_idx) == 0:
        return out, 0

    n_flip = int(round(flip_rate * len(source_idx)))
    if n_flip == 0:
        return out, 0

    chosen = rng.choice(source_idx, size=n_flip, replace=False)
    out[chosen] = target_class
    return out, n_flip


def resolve_attack_pair(attack: dict | None, attacker_ordinal: int) -> dict | None:
    """Which (source, target) pair does THIS attacker flip?  D-045.

    Single-pair -- `attack["pairs"]` absent or empty, which is the default -- returns the
    dict UNCHANGED, so every run made before this function existed is bit-identical.

    Multi-pair assigns pairs round-robin over the ATTACKER ORDINAL (0, 1, 2, ... in client
    order among P3 clients), not over the client id. Two reasons:

    * balance. Client ids are interleaved with P1 and P2 by `assign_profiles`, so keying on
      client id would hand one pair six attackers and another four, purely as an artefact
      of the profile shuffle. The reader could not then tell "the defense missed pair 2"
      from "pair 2 had fewer attackers".
    * reproducibility. The assignment follows from the config and the profile order alone,
      with no extra RNG draw, so a run can be reconstructed without replaying the stream.

    Returns a COPY; the caller's dict is never mutated.
    """
    if not attack:
        return attack
    pairs = attack.get("pairs")
    if not pairs:
        return attack
    index = attacker_ordinal % len(pairs)
    source, target = pairs[index]
    return {
        **attack,
        "source_class": int(source),
        "target_class": int(target),
        "pair_index": int(index),
    }


def build_client_labels(
    profile: Profile,
    indices: np.ndarray,
    clean_labels: np.ndarray,
    noisy_labels: np.ndarray | None,
    attack: dict | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    """Produce the label array a client actually trains on, plus what really happened.

    The returned dict is what goes into the client registry: enough to reconstruct the
    client's true condition without re-running anything.
    """
    clean = clean_labels[indices]

    if profile is Profile.P1_BENIGN:
        return clean, {
            "label_source": "clean",
            "n_samples": int(len(indices)),
            "n_wrong_labels": 0,
            "realised_noise_rate": 0.0,
        }

    if profile is Profile.P2_NOISY:
        if noisy_labels is None:
            raise ValueError("P2 clients require CIFAR-N human labels, none were provided")
        noisy = noisy_labels[indices]
        n_wrong = int(np.sum(noisy != clean))
        return noisy, {
            "label_source": "cifar_n_human",
            "n_samples": int(len(indices)),
            "n_wrong_labels": n_wrong,
            "realised_noise_rate": float(n_wrong / len(indices)) if len(indices) else 0.0,
        }

    if profile is Profile.P3_ATTACKER:
        if attack is None:
            raise ValueError("P3 clients require an attack specification")
        flipped, n_flipped = apply_label_flip(
            clean,
            source_class=attack["source_class"],
            target_class=attack["target_class"],
            flip_rate=attack["flip_rate"],
            rng=rng,
        )
        n_source = int(np.sum(clean == attack["source_class"]))
        return flipped, {
            "label_source": "flipped",
            "n_samples": int(len(indices)),
            "n_wrong_labels": n_flipped,
            "realised_noise_rate": float(n_flipped / len(indices)) if len(indices) else 0.0,
            "n_source_class_samples": n_source,
            "source_class": int(attack["source_class"]),
            "target_class": int(attack["target_class"]),
            "intended_flip_rate": float(attack["flip_rate"]),
            "realised_flip_rate": float(n_flipped / n_source) if n_source else 0.0,
            # D-045. 0 for every single-pair run, so the registry schema is unchanged in
            # content for everything measured before multi-pair existed.
            "pair_index": int(attack.get("pair_index", 0)),
        }

    raise ValueError(f"unknown profile: {profile}")
