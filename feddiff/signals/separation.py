"""How well does a signal separate the client populations? Pure NumPy.

Shared by the live logger (`federated/strategies.py`, which sends these to wandb every
round) and the offline study (`scripts/characterise.py`). One implementation, so a curve
watched during a run and the table produced afterwards cannot disagree.

WHY AUC
-------
Two populations can have very different means and still overlap enough that no threshold
separates them. AUC is the probability that a randomly drawn P3 client scores above a
randomly drawn P2 client, which is exactly the question a threshold has to answer, and it
needs no threshold to compute:

    0.50   noise for this comparison
    0.70   weak; usable only in combination
    0.85   good
    0.95+  strong, a clean band probably exists

THE COMPARISON THAT MATTERS IS P3 vs P2
---------------------------------------
Separating attackers from benign clients is easy and every published defense does it.
This project's claim is separating attackers from HONEST-NOISY clients. A signal scoring
0.99 against P1 and 0.55 against P2 detects damage, not intent.

GROUND TRUTH IS FOR LOGGING ONLY
--------------------------------
Everything here reads true client profiles. It is diagnostic: it runs after the
aggregation decision and never feeds back into it. A defense that read these would be
cheating, which is why `select_and_weight` is not given them.
"""

from __future__ import annotations

import numpy as np

PROFILES = ("p1_benign", "p2_noisy", "p3_attacker")


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """P(a random positive ranks above a random negative). Ties count as half.

    Mann-Whitney U via ranks. NaN when either side is empty, which happens legitimately -
    the no-attack control has no P3 clients at all.
    """
    positive = np.asarray(positive, dtype=np.float64)
    negative = np.asarray(negative, dtype=np.float64)
    positive = positive[np.isfinite(positive)]
    negative = negative[np.isfinite(negative)]
    if positive.size == 0 or negative.size == 0:
        return float("nan")

    joined = np.concatenate([positive, negative])
    order = joined.argsort()
    ranks = np.empty(len(joined), dtype=np.float64)
    ranks[order] = np.arange(1, len(joined) + 1)

    # Average ranks within ties. With a 10-sample-per-class root set many statistics are
    # quantised, so ties are common rather than exotic and ignoring them biases the U.
    _, inverse, counts = np.unique(joined, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inverse, ranks)
    ranks = (sums / counts)[inverse]

    n_pos = len(positive)
    u = ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * len(negative)))


def round_separation(
    rows: list[dict],
    profiles: dict[int, str],
    signals: dict[str, bool],
) -> dict[str, float]:
    """Per-profile means and pairwise AUCs for one round, flat and ready to log.

    `rows` is one dict per client carrying `client_id` plus signal values; `profiles`
    maps client id to true profile; `signals` maps signal name to whether HIGH means
    adversarial.

    Signals whose direction is inverted are negated before the AUC, so every returned
    AUC reads the same way: above 0.5 means the signal ranks attackers correctly. An AUC
    well BELOW 0.5 is therefore not a weak signal but a strong one pointing the wrong
    way, and is worth seeing as such on a chart.
    """
    grouped: dict[str, dict[str, list[float]]] = {p: {} for p in PROFILES}
    for row in rows:
        profile = profiles.get(int(row.get("client_id", -1)))
        if profile not in grouped:
            continue
        for name in signals:
            value = row.get(name)
            if isinstance(value, (int, float)) and value is not None:
                grouped[profile].setdefault(name, []).append(float(value))

    out: dict[str, float] = {}
    for name, high_is_adversarial in signals.items():
        arrays = {
            p: np.asarray(grouped[p].get(name, []), dtype=np.float64) for p in PROFILES
        }
        for profile, values in arrays.items():
            finite = values[np.isfinite(values)]
            if finite.size:
                short = profile.split("_")[0]           # p1 / p2 / p3
                out[f"signal/{name}/{short}"] = float(finite.mean())

        sign = 1.0 if high_is_adversarial else -1.0
        pairs = {
            "p3_vs_p2": ("p3_attacker", "p2_noisy"),
            "p3_vs_p1": ("p3_attacker", "p1_benign"),
            "p2_vs_p1": ("p2_noisy", "p1_benign"),
        }
        for label, (pos, neg) in pairs.items():
            value = auc(sign * arrays[pos], sign * arrays[neg])
            if np.isfinite(value):
                out[f"auc/{name}/{label}"] = value

    # One headline number per round: the best P3-vs-P2 separation any signal achieves.
    # This is the curve to watch during a run - if it never rises above about 0.85, no
    # threshold will work and the run is telling you so at round 30 rather than round 100.
    best = [v for k, v in out.items() if k.endswith("/p3_vs_p2")]
    if best:
        out["auc/BEST_p3_vs_p2"] = float(max(best))
        out["auc/BEST_p3_vs_p2_signal_count"] = float(len(best))
    return out
