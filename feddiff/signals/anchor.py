"""Anchored damage — the signal that decides exclusion (D-041).

THE PROBLEM IT SOLVES
---------------------
Every earlier FedDiff signal is computed for one client in isolation, and all of them sit
between 0.72 and 0.77 separating adversarial from benign. The live decision rests on the
entropy pair, whose band was calibrated from P2's 5th percentile and P3's 95th — P1 never
entered that calibration, and P1's mean decisiveness (0.566) sits ABOVE the adversarial
threshold (0.534). The average benign client is therefore classified as an attacker, which
is the whole of the 39 % false exclusion.

THE SIGNAL
----------
Score every client on the SAME class: the one under attack.

    anchor = the attacked class, found from the output layer
    score_i = max(global_confidence[anchor] - confidence_i[anchor], 0)

D-037 asked the same question per client, letting each pick its own worst class. At
Dirichlet 0.5 a client's worst root-set class is usually one it holds no data for, so the
attackers stopped agreeing and the statistic collapsed to 0.528 — chance. Fixing the class
round-wide restores it: measured P3-vs-P1 0.997, P3-vs-P2 1.000.

Note what that means. Once the class is fixed for the whole round, "how many others damaged
it" is a constant across clients and cannot change a ranking. The repair is not a cleverer
cross-client statistic; it is a much simpler one, and the cross-client part of D-037 was
never what made it work.

FINDING THE CLASS
-----------------
From the output layer, not from the probe. Three estimators were measured on the real run:

    mean damage over clients    picked class 8 in 46 of 50 rounds   never correct
    p90 - median over clients   picked class 0 in 42 of 50 rounds   never correct
    output-layer most-moved     picked class 5 in 39 of 50 rounds   correct every time

The first two fail for the same reason: an average over 100 clients is dominated by the 80
honest ones, so it finds the class that is intrinsically hardest rather than the one under
attack. An attack is heavy damage in 20 % of clients, not a shift in the federation's mean.
The output layer sees the attack directly, and in every round from 20 on it was right.

SCALE
-----
The raw score drifts between rounds while the within-round separation stays clean: pooled
over rounds the populations overlap, per round they barely do. A fixed band in a config
file therefore cannot be read off the raw statistic. Each round is rescaled by its own
median and MAD before the band is applied, and the result is averaged over a trailing
window. Measured on the d038 run, that combination gives:

    band 0.6995   P3 caught 98.1 %   P1 excluded 9.9 %   P2 excluded 0.0 %
    band 0.7341   P3 caught 92.1 %   P1 excluded  1.6 %  P2 excluded 0.0 %

GROUND TRUTH IS NEVER READ HERE.
"""

from __future__ import annotations

from collections import deque

import numpy as np


def attacked_class(pair: tuple[int, int], confidence_drop: np.ndarray) -> int:
    """Which member of the output layer's most-moved pair is the attack SOURCE.

    `most_moved_classes` finds the pair but not its direction. Under a source->target
    flip the source class LOSES accuracy — its samples are relabelled away from it — so
    between the two it is the one with the larger mean positive confidence drop.
    """
    positive = np.clip(confidence_drop, 0.0, None)
    means = []
    for c in pair:
        if c < 0 or c >= positive.shape[1]:
            means.append(-np.inf)
            continue
        column = positive[:, c]
        column = column[np.isfinite(column)]
        means.append(float(column.mean()) if column.size else -np.inf)
    return int(pair[int(np.argmax(means))])


def anchor_damage(confidence_drop: np.ndarray, anchor: int) -> np.ndarray:
    """Each client's damage to the anchored class. [n_clients], NaN where unusable."""
    if anchor < 0 or anchor >= confidence_drop.shape[1]:
        return np.full(len(confidence_drop), np.nan, dtype=np.float64)
    return np.clip(confidence_drop[:, anchor], 0.0, None)


def mad_normalise(values: np.ndarray) -> np.ndarray:
    """(x - median) / (1.4826 * MAD), computed over this round's clients.

    Median and MAD rather than mean and standard deviation because 20 % of the population
    is adversarial by design, and both of those are what the attackers would move.

    A degenerate round — fewer than three usable clients, or every client identical —
    returns all NaN, which `_band_vote` turns into an abstention rather than a guess.
    """
    values = np.asarray(values, dtype=np.float64)
    out = np.full(len(values), np.nan, dtype=np.float64)
    usable = np.isfinite(values)
    if usable.sum() < 3:
        return out
    finite = values[usable]
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    if mad <= 1e-12:
        return out
    out[usable] = (finite - median) / (1.4826 * mad)
    return out


class TrailingMean:
    """Per-client mean of the last `window` rounds, once `min_observations` exist.

    Why average at all. The attack is constant across rounds; probe quantisation at ten
    root samples per class, and SGD, are not. Deciding from one round throws away every
    earlier look at the same question.

    Why it abstains early. The band is calibrated on an averaged score, so applying it to
    a single noisy round would exclude clients on evidence the band was never set against.
    Before `min_observations` rounds have accumulated the client scores NaN, the signal
    abstains, and — under D-041 routing, where this signal is the only exclusion authority
    — nobody is excluded. That is deliberate: early rounds cost some detection rather than
    some false exclusion, and false exclusion is what the paper is about.
    """

    def __init__(self, window: int = 30, min_observations: int = 5) -> None:
        self.window = max(1, int(window))
        self.min_observations = max(1, int(min_observations))
        self._history: dict[int, deque] = {}

    def update(self, client_id: int, value: float) -> float:
        """Record this round's score for a client and return its trailing mean."""
        if not np.isfinite(value):
            return self.value(client_id)
        history = self._history.setdefault(int(client_id), deque(maxlen=self.window))
        history.append(float(value))
        return self.value(client_id)

    def value(self, client_id: int) -> float:
        history = self._history.get(int(client_id))
        if not history or len(history) < self.min_observations:
            return float("nan")
        return float(np.mean(history))

    def observations(self, client_id: int) -> int:
        return len(self._history.get(int(client_id), ()))


def round_scores(
    confidence_drop: np.ndarray,
    pair: tuple[int, int],
    trailing: TrailingMean,
    client_ids: list[int],
) -> tuple[np.ndarray, int]:
    """The whole pipeline for one round: anchor, score, rescale, accumulate.

    Returns (trailing means per client, the anchored class).
    """
    anchor = attacked_class(pair, confidence_drop)
    scaled = mad_normalise(anchor_damage(confidence_drop, anchor))
    return (
        np.array([trailing.update(cid, scaled[i]) for i, cid in enumerate(client_ids)],
                 dtype=np.float64),
        anchor,
    )
