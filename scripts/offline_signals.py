"""Offline AUC study — measure candidate signals on runs already on disk.

    python scripts/offline_signals.py results/<run>
    python scripts/offline_signals.py results/<run> --from-round 20
    python scripts/offline_signals.py results/<run> --windows 1,5,10,20

WHY THIS EXISTS
---------------
Nine signals have been implemented in this project and eight were measured as failures
*after* the implementation. That order is what consumed the schedule. This script inverts
it: every candidate below is computed from data that is ALREADY on disk, so a signal is
measured before a line of it enters the live decision path.

Nothing here runs on a GPU, nothing here is imported by the aggregator, and nothing here
writes into the run directory. To revoke it, delete this file.

WHAT IT READS
-------------
    <run>/client_registry.json              true profiles (diagnostic only)
    <run>/signals/probe_NNNN.json           per-client confidence_drop, per class
    <run>/updates/round_NNNN/output_blocks.npz   raw output-layer deltas

The second is written by `strategies._compute_probe`; the third by `strategies._dump`
when `dump.output_layer` is on, which is the default. If the updates/ tree was deleted to
save space, the projection signals are skipped and the rest still report.

WHAT IT MEASURES
----------------
1. `shared_argmax`    the shipped D-037 statistic, recomputed. Reproduces the logged
                      number, which is the check that this script reads the data the same
                      way the live code does.
2. `anchor_est`       D-037 scored on ONE class chosen for the whole round instead of
                      each client's own argmax. The suspected repair of the 0.528
                      collapse at alpha=0.5.
3. `anchor_true`      the same, anchored on the configured attack source class. The
                      oracle version: the gap between it and `anchor_est` is the cost of
                      having to estimate the anchor.
4. `proj_est`         projection of the output-layer flip vector onto the population's
                      own flip direction, leave-one-out.
5. `proj_true`        the same on the configured (source, target) pair.

Plus, for every signal, the same AUC recomputed on a K-round trailing mean, and the
pairwise correlation between the survivors.

AN HONEST LIMIT ON 4 AND 5
--------------------------
The intended statistic anchors the direction on the SERVER's root set — the mean
penultimate embedding of class-s samples under the global model — which no client can
influence. Global model weights are not checkpointed, so that reference cannot be
reconstructed offline. These two use the direction of the client population's own mean
flip vector instead, leave-one-out. Attackers still dominate that sum, so the numbers
below are an OPTIMISTIC BOUND on the deployable statistic, not an estimate of it. Read
them as "is this channel worth a GPU run", never as a result.

GROUND TRUTH IS DIAGNOSTIC
--------------------------
Every number here is computed from true client profiles, after the fact, offline. Nothing
in this file is reachable from an aggregation decision.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

# Same shim as scripts/characterise.py: run from anywhere without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feddiff.federated.similarity import most_moved_classes
from feddiff.signals.separation import auc

PROFILES = ("p1_benign", "p2_noisy", "p3_attacker")


# -- loading ----------------------------------------------------------------


def load_profiles(run: str) -> dict[int, str]:
    """client_id -> true profile, from the registry the run wrote at startup."""
    path = os.path.join(run, "client_registry.json")
    if not os.path.exists(path):
        raise SystemExit(
            os.linesep.join([
                f"no client_registry.json in {run}",
                "Every number here is scored against true profiles, so without the",
                "registry there is nothing to report. Point this at one run directory,",
                "not at results/ itself.",
            ])
        )
    with open(path, "r", encoding="utf-8") as handle:
        registry = json.load(handle)
    return {int(c["client_id"]): str(c["profile"]) for c in registry["clients"]}


def load_attack_pair(run: str) -> tuple[int | None, int | None]:
    """(source, target) from the run's own manifest, or (None, None).

    Used only for the `*_true` oracle variants. `run.py` writes `manifest.json` with the
    whole resolved config nested under "config", and `config.resolved.yaml` beside it;
    the JSON is preferred so this script needs no yaml import.
    """
    path = os.path.join(run, "manifest.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                attack = (json.load(handle).get("config") or {}).get("attack") or {}
            if attack.get("enabled", True) and attack.get("source_class") is not None:
                return int(attack["source_class"]), int(attack["target_class"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass

    path = os.path.join(run, "config.resolved.yaml")
    if os.path.exists(path):
        try:
            import yaml

            with open(path, "r", encoding="utf-8") as handle:
                attack = (yaml.safe_load(handle) or {}).get("attack") or {}
            if attack.get("enabled", True) and attack.get("source_class") is not None:
                return int(attack["source_class"]), int(attack["target_class"])
        except (OSError, KeyError, TypeError, ValueError, ImportError):
            pass

    return None, None


def load_probe_rounds(run: str) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    """round -> (client_ids [n], confidence_drop [n, C], source_to_target [n, C] or None).

    `confidence_drop` is global-minus-client per class: positive means the client hurt
    that class. Written per probed round by `strategies._compute_probe`.

    `source_to_target[i, c]` is the fraction of class-c root samples that client i's
    model sends to the configured attack target. It has been computed and stored since
    the project began (probe.py docstring calls it "a sharper fingerprint than a bare
    accuracy drop") and has never been used for a decision or even measured. It is the
    direct observable of the attack, where confidence drop is an indirect one.
    """
    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
    for path in sorted(glob.glob(os.path.join(run, "signals", "probe_*.json"))):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        clients = payload.get("clients") or []
        if not clients:
            continue
        rnd = int(os.path.basename(path).split("_")[-1].split(".")[0])
        try:
            ids = np.array([int(c["client_id"]) for c in clients], dtype=np.int64)
            widths = {len(c["confidence_drop"]) for c in clients}
            if len(widths) != 1:
                raise ValueError(f"ragged confidence_drop: widths {sorted(widths)}")
            drop = np.array([c["confidence_drop"] for c in clients], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as error:
            print(f"  skipped {os.path.basename(path)}: {error}")
            continue

        s2t = None
        if all("source_to_target" in c for c in clients):
            try:
                if len({len(c["source_to_target"]) for c in clients}) == 1:
                    s2t = np.array([c["source_to_target"] for c in clients],
                                   dtype=np.float64)
            except (TypeError, ValueError):
                s2t = None

        out[rnd] = (ids, drop, s2t)
    return out


def block_round_paths(run: str) -> list[str]:
    """Every dumped output-layer file, in round order. Empty if updates/ was pruned."""
    return sorted(glob.glob(os.path.join(run, "updates", "round_*", "output_blocks.npz")))


def iter_block_rounds(run: str):
    """Yield (round, client_ids [n], blocks [n, C, D]) one round at a time.

    Streamed rather than collected: at 100 clients over 100 rounds the eager version
    holds several hundred MB of float64 for no reason, and only one round is ever needed.
    """
    for path in block_round_paths(run):
        rnd = int(os.path.basename(os.path.dirname(path)).split("_")[-1])
        try:
            with np.load(path) as data:
                ids = np.asarray(data["client_ids"], dtype=np.int64)
                blocks = np.asarray(data["blocks"], dtype=np.float64)
        except (OSError, KeyError, ValueError) as error:
            print(f"  skipped round {rnd} blocks: {error}")
            continue
        yield rnd, ids, blocks


# -- candidate signals ------------------------------------------------------


def shared_argmax(drop: np.ndarray) -> np.ndarray:
    """The shipped D-037 statistic: agreement on each client's OWN worst class.

    Mirrors `ProbeResult.shared_damage` exactly, so a mismatch against the logged value
    means this script is reading the data wrong and every number below is suspect.
    """
    n, num_classes = drop.shape
    usable = np.isfinite(drop).any(axis=1)
    worst = np.full(n, -1, dtype=np.int64)
    if usable.any():
        worst[usable] = np.nanargmax(drop[usable], axis=1)

    out = np.full(n, np.nan, dtype=np.float64)
    if not usable.any():
        return out
    depth = np.clip(drop[np.arange(n), np.maximum(worst, 0)], 0.0, None)
    counts = np.bincount(worst[usable], minlength=num_classes)
    out[usable] = (counts[worst[usable]] - 1) * depth[usable]
    return out


def anchor_depth(drop: np.ndarray, anchor: int) -> np.ndarray:
    """D-037 with ONE class for the whole round: every client scored on the same cell.

    Note what happens to the agreement term. Once the class is fixed round-wide, the
    "how many others damaged it" count is a CONSTANT across clients in that round, so it
    rescales every score identically and cannot change a within-round ranking. The
    anchored statistic therefore reduces to the client's confidence drop on the attacked
    class — which is worth saying out loud, because it means the repair is not a cleverer
    cross-client statistic but a much simpler one.

    The count still matters across rounds, so it is kept for the windowed variants.
    """
    return np.clip(drop[:, anchor], 0.0, None)


def estimate_anchor(drop: np.ndarray) -> int:
    """The class the federation as a whole damaged most this round.

    Mean positive drop per class. Deployable: uses no ground truth and no config.
    """
    import warnings

    positive = np.clip(drop, 0.0, None)
    with warnings.catch_warnings():
        # A class that is NaN for every client gives "mean of empty slice". That is a
        # legitimate state, not a problem: it loses the argmax below on its own.
        warnings.simplefilter("ignore", RuntimeWarning)
        per_class = np.nanmean(np.where(np.isfinite(positive), positive, np.nan), axis=0)
    if not np.isfinite(per_class).any():
        return 0
    return int(np.nanargmax(per_class))


def anchor_by_dispersion(drop: np.ndarray, high: float = 90.0) -> int:
    """The class whose damage is most CONCENTRATED in a minority of clients.

    `estimate_anchor` above uses the mean, and on the real run it picked class 8 in 46 of
    50 rounds when the attack was on class 5 — scoring 0.469, below chance. The mean over
    100 clients is dominated by the 80 honest ones, so it finds the class that is
    intrinsically hardest, not the class under attack.

    An attack is not a shift in the federation's mean. It is heavy damage in 20 % of
    clients and nothing in the rest. The gap between a high quantile and the median is
    the cheapest statistic that sees that and ignores a uniformly difficult class, where
    the two move together.
    """
    positive = np.clip(drop, 0.0, None)
    scores = np.full(drop.shape[1], -np.inf, dtype=np.float64)
    for c in range(drop.shape[1]):
        column = positive[:, c]
        column = column[np.isfinite(column)]
        if column.size >= 3:
            scores[c] = float(np.percentile(column, high) - np.median(column))
    if not np.isfinite(scores).any():
        return 0
    return int(np.nanargmax(scores))


def anchor_from_pair(drop: np.ndarray, pair: tuple[int, int]) -> int:
    """Which member of the output layer's most-moved pair is the attack SOURCE.

    `most_moved_classes` finds the pair but not the direction, and it matched the true
    pair in 38 of 50 rounds on the real run — far better than any probe-mean estimator.
    The source is the class that LOSES accuracy (samples are relabelled away from it),
    so between the two it is the one with the larger mean positive confidence drop.
    """
    positive = np.clip(drop, 0.0, None)
    means = []
    for c in pair:
        column = positive[:, c]
        column = column[np.isfinite(column)]
        means.append(float(column.mean()) if column.size else -np.inf)
    return int(pair[int(np.argmax(means))])


def anchor_relative(drop: np.ndarray, anchor: int) -> np.ndarray:
    """Damage on the attacked class, minus this client's own median damage.

    `anchor_depth` scores a client on its absolute drop, so a client that is simply
    weaker than average scores high on every class including the attacked one. That is
    precisely the P1 confound: at Dirichlet 0.5 a benign client with 500 samples hurts
    most classes a little. Subtracting the client's own median removes its overall level
    and keeps only how much the attacked class stands out WITHIN that client.
    """
    median = np.nanmedian(np.where(np.isfinite(drop), drop, np.nan), axis=1)
    return drop[:, anchor] - median


def projection(blocks: np.ndarray, source: int, target: int) -> np.ndarray:
    """Leave-one-out projection of each client's flip vector on the population's.

    Under a source->target flip, gradient descent pushes output-layer row `target`
    toward the mean embedding of source-class images and row `source` away from it. So
    g_i = delta[target] - delta[source] carries the attack almost by itself, and the
    attackers' g_i all point the same way.

    Leave-one-out matters: including client i in the reference direction gives every
    client a guaranteed positive component along it, which inflates the AUC on its own.
    """
    n = len(blocks)
    g = blocks[:, target, :] - blocks[:, source, :]
    finite = np.isfinite(g).all(axis=1)
    out = np.full(n, np.nan, dtype=np.float64)
    if finite.sum() < 3:
        return out
    g = np.where(finite[:, None], g, 0.0)
    total = g[finite].sum(axis=0)
    for i in np.flatnonzero(finite):
        reference = total - g[i]
        ref_norm = np.linalg.norm(reference)
        g_norm = np.linalg.norm(g[i])
        if ref_norm > 1e-12 and g_norm > 1e-12:
            out[i] = float(g[i] @ reference / (g_norm * ref_norm))
    return out


# -- assembly ---------------------------------------------------------------


def build_signals(
    run: str,
    attack_pair: tuple[int | None, int | None],
) -> tuple[dict[str, dict[int, dict[int, float]]], dict]:
    """signal -> round -> client_id -> value, plus a few per-round diagnostics."""
    probes = load_probe_rounds(run)
    source, target = attack_pair

    values: dict[str, dict[int, dict[int, float]]] = {
        name: {} for name in
        ("shared_argmax", "anchor_mean", "anchor_disp", "anchor_pair", "anchor_true",
         "anchor_rel", "s2t_pair", "proj_est", "proj_true", "combo")
    }
    diagnostics = {"anchor_mean": {}, "anchor_disp": {}, "anchor_pair": {}, "pair_est": {},
                   "n_probe": len(probes), "n_blocks": len(block_round_paths(run))}

    for rnd, (ids, drop, _s2t) in probes.items():
        mean_anchor = estimate_anchor(drop)
        disp_anchor = anchor_by_dispersion(drop)
        diagnostics["anchor_mean"][rnd] = mean_anchor
        diagnostics["anchor_disp"][rnd] = disp_anchor

        values["shared_argmax"][rnd] = dict(zip(ids.tolist(), shared_argmax(drop).tolist()))
        values["anchor_mean"][rnd] = dict(
            zip(ids.tolist(), anchor_depth(drop, mean_anchor).tolist())
        )
        values["anchor_disp"][rnd] = dict(
            zip(ids.tolist(), anchor_depth(drop, disp_anchor).tolist())
        )
        if source is not None:
            values["anchor_true"][rnd] = dict(
                zip(ids.tolist(), anchor_depth(drop, source).tolist())
            )

    for rnd, ids, blocks in iter_block_rounds(run):
        if not np.isfinite(blocks).any():
            print(f"  skipped round {rnd} blocks: all non-finite")
            continue
        pair = most_moved_classes(np.where(np.isfinite(blocks), blocks, 0.0))
        diagnostics["pair_est"][rnd] = pair
        values["proj_est"][rnd] = dict(
            zip(ids.tolist(), projection(blocks, pair[0], pair[1]).tolist())
        )
        if source is not None and target is not None:
            values["proj_true"][rnd] = dict(
                zip(ids.tolist(), projection(blocks, source, target).tolist())
            )

        # THE DEPLOYABLE CANDIDATE: the strongest statistic (per-class damage) anchored
        # by the only estimator that works (the output layer). Needs both files for the
        # same round, which is why it is built here rather than in the probe loop.
        if rnd in probes:
            probe_ids, drop, s2t = probes[rnd]
            anchor = anchor_from_pair(drop, pair)
            diagnostics["anchor_pair"][rnd] = anchor
            ids_list = probe_ids.tolist()

            depth = anchor_depth(drop, anchor)
            values["anchor_pair"][rnd] = dict(zip(ids_list, depth.tolist()))
            values["anchor_rel"][rnd] = dict(
                zip(ids_list, anchor_relative(drop, anchor).tolist())
            )

            # The direct observable: what fraction of the anchored class's root samples
            # does this client's model send to the attack target.
            if s2t is not None and anchor < s2t.shape[1]:
                values["s2t_pair"][rnd] = dict(zip(ids_list, s2t[:, anchor].tolist()))

            # Two signals that correlate +0.83 still combine usefully when their
            # strengths differ, so sum them after putting both on a common per-round
            # scale. Equal weights, deliberately: a fitted weight would be read off the
            # same data it is scored on.
            proj = values["proj_est"].get(rnd)
            if proj is not None:
                left = normalise_round(dict(zip(ids_list, depth.tolist())), "mad")
                right = normalise_round(proj, "mad")
                shared_ids = set(left) & set(right)
                values["combo"][rnd] = {
                    k: left[k] + right[k] for k in shared_ids
                    if np.isfinite(left[k]) and np.isfinite(right[k])
                }

    return {k: v for k, v in values.items() if v}, diagnostics


def normalise_round(scores: dict[int, float], mode: str) -> dict[int, float]:
    """Rescale one round's scores so a band means the same thing in every round.

    Why this is needed. On the real run `anchor_true` scored 0.997 per round while its
    POOLED distribution overlapped badly — P3's p05 sat below P1's p95. Both are true
    only if the scale drifts between rounds while the within-round separation stays
    clean, and it means a fixed threshold in config.yaml cannot work for this signal.

    Per-round AUC is invariant under any monotone within-round transform, so at K=1 these
    modes are identical by construction. They diverge once scores are averaged over a
    window, and that is exactly the comparison worth making.

        raw     no change
        rank    position within the round, in [0, 1]. Scale-free, outlier-proof.
        mad     (x - median) / (1.4826 * MAD). Keeps the spacing, drops the drift.
    """
    if mode == "raw":
        return scores
    ids = [k for k, v in scores.items() if np.isfinite(v)]
    if len(ids) < 3:
        return {k: float("nan") for k in scores}
    values = np.array([scores[k] for k in ids], dtype=np.float64)

    if mode == "rank":
        order = values.argsort()
        ranks = np.empty(len(values), dtype=np.float64)
        ranks[order] = np.arange(len(values), dtype=np.float64)
        # Average ranks within ties, for the same reason separation.auc does: a quantised
        # statistic ties often, and breaking ties by index invents an ordering.
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        sums = np.zeros(len(counts))
        np.add.at(sums, inverse, ranks)
        ranks = (sums / counts)[inverse]
        out = ranks / max(len(values) - 1, 1)
    elif mode == "mad":
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        out = (values - median) / (1.4826 * mad if mad > 1e-12 else 1.0)
    else:
        raise ValueError(f"unknown normalisation {mode!r}")

    return dict(zip(ids, out.tolist()))


def windowed(
    series: dict[int, dict[int, float]],
    window: int,
    normalise: str = "raw",
    first_round: int = 0,
) -> dict[int, dict[int, float]]:
    """Trailing mean of each client's score over the last `window` scored rounds.

    Rounds are taken in order; a client missing from a round simply contributes nothing
    for that round, which is the right behaviour under partial participation.

    `first_round` pins the window so it cannot reach back past the reporting cut. Without
    it, K=20 at round 20 silently averages in the warm-up rounds, where the attack has
    barely started — which is the likeliest reason the projections got WORSE with K on
    the real run while the anchored damage got better. Each normalisation is applied to a
    round BEFORE averaging, since that is the whole point of comparing them.
    """
    rounds = [r for r in sorted(series) if r >= first_round]
    scaled = {r: normalise_round(series[r], normalise) for r in rounds}
    if window <= 1:
        return scaled
    out: dict[int, dict[int, float]] = {}
    for position, rnd in enumerate(rounds):
        recent = rounds[max(0, position - window + 1): position + 1]
        accumulated: dict[int, list[float]] = {}
        for earlier in recent:
            for client_id, value in scaled[earlier].items():
                if np.isfinite(value):
                    accumulated.setdefault(client_id, []).append(value)
        out[rnd] = {k: float(np.mean(v)) for k, v in accumulated.items() if v}
    return out


def mean_auc(
    series: dict[int, dict[int, float]],
    profiles: dict[int, str],
    from_round: int,
) -> tuple[float, float, int]:
    """Mean per-round AUC for P3-vs-P1 and P3-vs-P2 over rounds >= from_round.

    Per round, then averaged — not pooled. Pooling across rounds would let a between-round
    shift in a signal's scale masquerade as separation.
    """
    p3_p1, p3_p2, used = [], [], 0
    for rnd in sorted(series):
        if rnd < from_round:
            continue
        scores = series[rnd]
        grouped = {p: [] for p in PROFILES}
        for client_id, value in scores.items():
            profile = profiles.get(int(client_id))
            if profile in grouped and np.isfinite(value):
                grouped[profile].append(value)
        if not grouped["p3_attacker"]:
            continue
        used += 1
        if grouped["p1_benign"]:
            p3_p1.append(auc(np.array(grouped["p3_attacker"]), np.array(grouped["p1_benign"])))
        if grouped["p2_noisy"]:
            p3_p2.append(auc(np.array(grouped["p3_attacker"]), np.array(grouped["p2_noisy"])))

    nan = float("nan")
    return (
        float(np.nanmean(p3_p1)) if p3_p1 else nan,
        float(np.nanmean(p3_p2)) if p3_p2 else nan,
        used,
    )


def correlation(
    left: dict[int, dict[int, float]],
    right: dict[int, dict[int, float]],
    profiles: dict[int, str],
    from_round: int,
) -> float:
    """Mean per-round Pearson correlation over the P1+P3 population only.

    P1-vs-P3 is the boundary the two signals have to decide together; correlation over
    the whole federation would be dominated by P2 and would not answer the question of
    whether their evidence adds in quadrature.
    """
    per_round = []
    for rnd in sorted(set(left) & set(right)):
        if rnd < from_round:
            continue
        shared_ids = [
            c for c in set(left[rnd]) & set(right[rnd])
            if profiles.get(int(c)) in ("p1_benign", "p3_attacker")
        ]
        if len(shared_ids) < 3:
            continue
        a = np.array([left[rnd][c] for c in shared_ids], dtype=np.float64)
        b = np.array([right[rnd][c] for c in shared_ids], dtype=np.float64)
        keep = np.isfinite(a) & np.isfinite(b)
        if keep.sum() < 3 or np.std(a[keep]) < 1e-12 or np.std(b[keep]) < 1e-12:
            continue
        per_round.append(float(np.corrcoef(a[keep], b[keep])[0, 1]))
    return float(np.mean(per_round)) if per_round else float("nan")


def operating_points(
    series: dict[int, dict[int, float]],
    profiles: dict[int, str],
    from_round: int,
    targets: tuple[float, ...] = (0.98, 0.95),
) -> list[dict]:
    """The paper's actual requirement, MEASURED: P1 and P2 excluded at a given P3 caught.

    Why this and not d'. Every number above is an AUC, and turning an AUC into "P1 at
    2 %" needs an assumption about the shape of the two distributions. The usual one is
    equal-variance normals, and it is doing real work here: at d' = 3.94 it predicts
    3.0 % P1 at 98 % P3, but the measured distributions are visibly skewed — P1 has a
    long right tail and P3 is tight — so the prediction could be wrong in either
    direction. This function sweeps the actual scores instead and reports what a
    threshold really achieves.

    The threshold is a SINGLE GLOBAL VALUE applied to every round, which is what a band
    in config.yaml is. A per-round quantile would score better and would not be
    deployable: it presumes you already know what fraction of the federation is hostile.
    That is why the normalisation modes matter — a global threshold on a per-round
    normalised score is deployable, on a raw drifting score it is not.
    """
    pooled: dict[str, list[float]] = {p: [] for p in PROFILES}
    for rnd, scores in series.items():
        if rnd < from_round:
            continue
        for client_id, value in scores.items():
            profile = profiles.get(int(client_id))
            if profile in pooled and np.isfinite(value):
                pooled[profile].append(value)

    p3 = np.array(pooled["p3_attacker"], dtype=np.float64)
    p1 = np.array(pooled["p1_benign"], dtype=np.float64)
    p2 = np.array(pooled["p2_noisy"], dtype=np.float64)
    if p3.size == 0 or p1.size == 0:
        return []

    rows = []
    for want in targets:
        # Lowest threshold catching `want` of the attackers; HIGH means adversarial, so
        # the band sits at the (1 - want) quantile of P3.
        threshold = float(np.quantile(p3, 1.0 - want))
        rows.append({
            "target_p3": want,
            "threshold": threshold,
            "p3_caught": float((p3 >= threshold).mean()),
            "p1_excluded": float((p1 >= threshold).mean()),
            "p2_excluded": float((p2 >= threshold).mean()) if p2.size else float("nan"),
        })

    # And the other direction: hold P1 at 2 % and see what detection survives. This is
    # the column to quote if the requirement is stated as a hard cap on false exclusion.
    for cap in (0.02,):
        threshold = float(np.quantile(p1, 1.0 - cap))
        rows.append({
            "target_p3": None,
            "p1_cap": cap,
            "threshold": threshold,
            "p3_caught": float((p3 >= threshold).mean()),
            "p1_excluded": float((p1 >= threshold).mean()),
            "p2_excluded": float((p2 >= threshold).mean()) if p2.size else float("nan"),
        })
    return rows


def quantiles(
    series: dict[int, dict[int, float]],
    profiles: dict[int, str],
    from_round: int,
) -> dict[str, dict[str, float]]:
    """Per-profile distribution, pooled over rounds. For reading a band off, later."""
    pooled = {p: [] for p in PROFILES}
    for rnd, scores in series.items():
        if rnd < from_round:
            continue
        for client_id, value in scores.items():
            profile = profiles.get(int(client_id))
            if profile in pooled and np.isfinite(value):
                pooled[profile].append(value)
    out = {}
    for profile, raw in pooled.items():
        if not raw:
            continue
        array = np.array(raw, dtype=np.float64)
        out[profile] = {
            "p05": float(np.percentile(array, 5)),
            "p50": float(np.percentile(array, 50)),
            "p95": float(np.percentile(array, 95)),
            "mean": float(array.mean()),
            "n": int(array.size),
        }
    return out


# -- reporting --------------------------------------------------------------


def dprime(auc_value: float) -> float:
    """AUC -> d', assuming equal-variance normals. For comparing against the target.

    The target (P1 2 %, P3 98 %) is d' = 4.11. LFighter's measured operating point is
    3.19. This column is what says whether a signal is in that conversation at all.
    """
    if not np.isfinite(auc_value) or auc_value <= 0.0:
        return float("nan")
    if auc_value >= 1.0:
        # Perfect separation in this sample. Honest answer is "unbounded", not a number:
        # with 20 attackers a single round can separate perfectly by luck.
        return float("inf")
    # Inverse normal CDF without scipy: Acklam's rational approximation is overkill here,
    # and np.sqrt(2) * erfinv is available through the math module from 3.8 on.
    from math import erf, sqrt

    low, high = -10.0, 10.0
    for _ in range(200):                      # bisection; exact enough for a report column
        middle = 0.5 * (low + high)
        if 0.5 * (1.0 + erf(middle / sqrt(2.0))) < auc_value:
            low = middle
        else:
            high = middle
    return float(sqrt(2.0) * 0.5 * (low + high))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", help="one run directory under results/")
    parser.add_argument("--from-round", type=int, default=20,
                        help="ignore earlier rounds; before this the model is undertrained")
    parser.add_argument("--windows", default="1,5,10,20",
                        help="comma-separated trailing-mean window lengths")
    parser.add_argument("--source", type=int, default=None,
                        help="override the attack source class for the *_true variants")
    parser.add_argument("--target", type=int, default=None,
                        help="override the attack target class")
    parser.add_argument("--normalise", default="raw,rank",
                        help="per-round rescaling before averaging: raw, rank, mad")
    parser.add_argument("--json", default=None, help="also write the table here")
    args = parser.parse_args()

    run = args.run.rstrip("/\\")
    windows = [int(w) for w in args.windows.split(",") if w.strip()]
    modes = [m.strip() for m in args.normalise.split(",") if m.strip()]

    profiles = load_profiles(run)
    pair = load_attack_pair(run)
    if args.source is not None and args.target is not None:
        pair = (args.source, args.target)
    series, diagnostics = build_signals(run, pair)

    print(f"\nrun            {os.path.basename(run)}")
    print(f"rounds >=      {args.from_round}")
    print(f"probe files    {diagnostics['n_probe']}")
    print(f"block files    {diagnostics['n_blocks']}"
          + ("   (updates/ pruned - projection signals skipped)"
             if diagnostics["n_blocks"] == 0 else ""))
    print(f"attack pair    {pair if pair[0] is not None else 'not found in config'}")

    print("\nANCHOR ESTIMATORS   how often each one found the attacked class"
          f"   (true source {pair[0]})")
    print("-" * 72)
    for key, label in (("anchor_mean", "mean damage"),
                       ("anchor_disp", "p90 - median"),
                       ("anchor_pair", "output-layer pair")):
        picks = list(diagnostics.get(key, {}).values())
        if not picks:
            continue
        counts = np.bincount(np.array(picks, dtype=np.int64))
        top = int(np.argmax(counts))
        hits = sum(1 for p in picks if p == pair[0]) if pair[0] is not None else 0
        print(f"  {label:20s} picked class {top} in {counts[top]:3d} of {len(picks)}"
              f" rounds   correct in {hits:3d}")
    pairs = list(diagnostics["pair_est"].values())
    if pairs and pair[0] is not None:
        agree = sum(1 for p in pairs if pair[0] in p and pair[1] in p)
        print(f"  {'(pair itself)':20s} matched the true pair in {agree:3d}"
              f" of {len(pairs)} rounds")

    header = "signal".ljust(16) + "".join(f"K={w}".rjust(16) for w in windows)
    table: dict[str, dict] = {}
    windowed_cache: dict[tuple[str, str, int], dict] = {}

    for mode in modes:
        print("\n" + "=" * len(header))
        print(f"P3-vs-P1 AUC   (d')   normalise={mode}"
              "   <- decides P1 false exclusion")
        print("=" * len(header))
        print(header)
        print("-" * len(header))
        for name, raw in series.items():
            cells = []
            table.setdefault(name, {})
            for window in windows:
                smoothed = windowed(raw, window, mode, args.from_round)
                windowed_cache[(name, mode, window)] = smoothed
                a31, a32, used = mean_auc(smoothed, profiles, args.from_round)
                table[name][f"{mode}/K{window}"] = {
                    "p3_p1": a31, "p3_p2": a32, "rounds": used
                }
                d = dprime(a31)
                shown = "inf" if np.isinf(d) else f"{d:.2f}"
                cells.append(f"{a31:.3f} ({shown})".rjust(16))
            print(name.ljust(16) + "".join(cells))

        print("\n" + "-" * len(header))
        print(f"P3-vs-P2 AUC          normalise={mode}"
              "   <- must stay high or P2 retention breaks")
        print("-" * len(header))
        for name in series:
            cells = [f"{table[name][f'{mode}/K{w}']['p3_p2']:.3f}".rjust(16)
                     for w in windows]
            print(name.ljust(16) + "".join(cells))

        # The requirement, measured rather than extrapolated from an AUC.
        window = windows[-1]
        print("\n" + "-" * len(header))
        print(f"OPERATING POINTS      normalise={mode}, K={window},"
              " one global threshold")
        print("-" * len(header))
        print("signal".ljust(16) + "band".rjust(10) + "P3 caught".rjust(12)
              + "P1 excl".rjust(10) + "P2 excl".rjust(10) + "   target")
        for name in series:
            points = operating_points(
                windowed_cache[(name, mode, window)], profiles, args.from_round
            )
            for row in points:
                goal = (f"P3>={row['target_p3']:.0%}" if row["target_p3"]
                        else f"P1<={row['p1_cap']:.0%}")
                print(name.ljust(16)
                      + f"{row['threshold']:.4f}".rjust(10)
                      + f"{100 * row['p3_caught']:.1f}%".rjust(12)
                      + f"{100 * row['p1_excluded']:.1f}%".rjust(10)
                      + f"{100 * row['p2_excluded']:.1f}%".rjust(10)
                      + f"   {goal}")
                table[name][f"{mode}/K{window}/{goal}"] = row

    mode = modes[0]
    best_window = windows[-1]
    names = list(series)
    if len(names) > 1:
        print(f"\ncorrelation over P1+P3, per round, at normalise={mode},"
              f" K={best_window}")
        print("(near 0 means the evidence adds in quadrature; near 1 means it is one signal)")
        print("-" * len(header))
        print("".ljust(16) + "".join(n[:14].rjust(16) for n in names))
        for left in names:
            cells = []
            for right in names:
                if left == right:
                    cells.append("-".rjust(16))
                    continue
                r = correlation(
                    windowed_cache[(left, mode, best_window)],
                    windowed_cache[(right, mode, best_window)],
                    profiles, args.from_round,
                )
                cells.append(f"{r:+.3f}".rjust(16))
            print(left.ljust(16) + "".join(cells))

    print(f"\ndistribution at normalise={mode}, K={best_window},"
          f" pooled over rounds >= {args.from_round}")
    print("-" * 72)
    for name in names:
        q = quantiles(windowed_cache[(name, mode, best_window)], profiles, args.from_round)
        if not q:
            continue
        print(f"\n{name}")
        print("  profile".ljust(20) + "p05".rjust(12) + "p50".rjust(12)
              + "p95".rjust(12) + "mean".rjust(12))
        for profile in PROFILES:
            if profile not in q:
                continue
            row = q[profile]
            print(f"  {profile}".ljust(20)
                  + f"{row['p05']:.4f}".rjust(12) + f"{row['p50']:.4f}".rjust(12)
                  + f"{row['p95']:.4f}".rjust(12) + f"{row['mean']:.4f}".rjust(12))

    print("\nbenchmarks   entropy 0.750 (d' 0.95)   LFighter 0.988 (d' 3.19)"
          "   target 0.998 (d' 4.11)")
    print("proj_* are an optimistic bound - the reference direction is the population's,"
          "\n             not the server's. See the module docstring.\n")

    if args.json:
        parent = os.path.dirname(os.path.abspath(args.json))
        os.makedirs(parent, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump({"run": run, "from_round": args.from_round,
                       "attack_pair": list(pair), "table": table}, handle, indent=2)
        print(f"written {args.json}\n")


if __name__ == "__main__":
    main()
