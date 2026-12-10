"""Ternary client profiler — Formulation 4.

Every prior FL defense is a binary classifier: benign or malicious. This produces a
**three-way** verdict, which is what makes "retain this client, carefully" expressible at
all. Four outcomes in practice:

    CLEAN        no meaningful damage to the global model
    NOISY        damage present, but diffuse / symmetric / drifting  -> honest error
    ADVERSARIAL  damage concentrated / directional / stationary      -> targeted flip
    AMBIGUOUS    the evidence does not agree

WHY AMBIGUOUS EXISTS AS A REAL OUTCOME
--------------------------------------
Formulation 4 writes the rule as

    natural      if Sym < tau_s and Conc < tau_c
    adversarial  if Sym >= tau_s or  Conc >= tau_c
    ambiguous    otherwise

Those first two branches are exact logical complements, so they cover every case and
`otherwise` is unreachable — the rule is effectively binary. Since the ternary decision is
the contribution, that cannot stand. This implementation uses **two-sided bands**: a client
must clear the high threshold to be called adversarial and sit below the low threshold to be
called natural, and anything between is genuinely ambiguous.

HOW THE VERDICT IS REACHED
--------------------------
Three independent signals vote:

    concentration_ratio   Formulation 3   peak off-diagonal mass / total
    symmetry              Formulation 2   directional imbalance
    tcs                   Formulation 5   cross-round stationarity

Each votes ADVERSARIAL above its high threshold, NATURAL below its low threshold, and
abstains in between or when its value is NaN. A verdict needs `min_votes` agreeing votes;
otherwise the client is AMBIGUOUS.

A vote count, rather than a weighted score, is deliberate. It is interpretable — the round
log records *which* signals fired — and it makes the ablation trivial: disable one signal
and the remaining two must both agree, which is a meaningfully different and reportable
operating point.

THE PROFILER NEVER SEES GROUND TRUTH. It receives measurements only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class Verdict(str, Enum):
    CLEAN = "clean"
    NOISY = "noisy"
    ADVERSARIAL = "adversarial"
    AMBIGUOUS = "ambiguous"


# Which true profile each verdict is trying to identify. Used only for scoring against the
# client registry after a run — never inside the decision.
VERDICT_TO_PROFILE = {
    Verdict.CLEAN: "p1_benign",
    Verdict.NOISY: "p2_noisy",
    Verdict.ADVERSARIAL: "p3_attacker",
    Verdict.AMBIGUOUS: None,
}


class Vote(str, Enum):
    ADVERSARIAL = "adversarial"
    NATURAL = "natural"
    ABSTAIN = "abstain"


@dataclass
class Thresholds:
    """Two-sided bands, one pair per signal.

    All are OPEN hyperparameters — they must be calibrated from the Phase 5 separation
    report, not guessed. `feddiff/config.py` refuses to run `method: feddiff` until they
    are set, which is deliberate: a threshold nobody chose must never reach a result.
    """

    # Below this total off-diagonal mass the client has done nothing worth judging.
    # None disables the gate rather than crashing: config.py refuses an unset floor for
    # a real run, so reaching here with None means the profiler was driven directly, and
    # "no floor" is the only reading that is not a guess.
    damage_floor: float | None

    # Formulation 3. concentration_ratio = peak / total off-diagonal mass.
    conc_lo: float
    conc_hi: float

    # Formulation 2. Sym(That).
    sym_lo: float
    sym_hi: float

    # Formulation 5. Off-diagonal cross-round cosine similarity.
    tcs_lo: float
    tcs_hi: float

    # --- FlipDiffer_V4 measures (D-033), optional -------------------------
    # None means the signal cannot vote. They are separate from the three above because
    # a run may log all six and vote on any subset, which is how the researcher intends
    # to compare them.
    wrong_conf_lo: float | None = None
    wrong_conf_hi: float | None = None
    entropy_lo: float | None = None
    entropy_hi: float | None = None
    wrong_entropy_lo: float | None = None
    wrong_entropy_hi: float | None = None
    stability_lo: float | None = None
    stability_hi: float | None = None
    knn_lo: float | None = None
    knn_hi: float | None = None
    # D-037. Cross-client: how many others damaged the same class, times how badly.
    # HIGH is adversarial, so no inversion is needed.
    shared_damage_lo: float | None = None
    shared_damage_hi: float | None = None
    # D-040. Output-layer gradient cluster margin, in [-1, 1]. HIGH is adversarial,
    # so no inversion is needed.
    cluster_margin_lo: float | None = None
    cluster_margin_hi: float | None = None
    # D-041. Anchored damage, rescaled per round and averaged over a window. HIGH is
    # adversarial. This is the only band here that was calibrated against a MEASURED
    # operating point rather than a percentile of one population.
    anchor_lo: float | None = None
    anchor_hi: float | None = None

    # How many signals must agree. 2 of 3 is a majority; 3 demands unanimity and pushes
    # more clients into AMBIGUOUS.
    min_votes: int = 2

    # D-042. The name of the signal that alone decides ADVERSARIAL; the remaining signals
    # only split the survivors into CLEAN and NOISY. None recovers the flat vote.
    #
    # It is a NAME rather than a flag because which signal deserves the authority is an
    # empirical question that has already changed answer once: D-041's anchored damage
    # was calibrated offline at P3-vs-P1 0.997 and collapsed live, because it measures
    # damage relative to the global model and the global model is what a successful
    # attack corrupts. `cluster_margin` reads the gradients clients send, which do not
    # change according to whether the server down-weights them, and measured 0.988 live
    # in the same run where the anchor failed.
    #
    # This is not a refinement, it is required for the anchor to express itself at all.
    # Entropy votes ADVERSARIAL on the average benign client (decisiveness 0.566 against
    # a 0.534 band). Under the flat rule, entropy says ADVERSARIAL and the anchor says
    # NATURAL, neither reaches `min_votes`, and every such client lands in AMBIGUOUS at
    # half weight — not an exclusion, so the exclusion table would not show it, but 40 %
    # of the federation silently halved.
    #
    # Routing also assigns each signal to the boundary its measured AUC supports, all
    # from 20261112-174131_feddiff_d041:
    #
    #     cluster_margin   P3 vs P1  0.988    P3 vs P2  1.000   -> decides exclusion
    #     entropy          P3 vs P1  0.717    P1 vs P2  0.056   -> decides clean vs noisy
    #
    # None recovers the flat vote, which is the ablation.
    exclusion_signal: str | None = None


@dataclass
class ClientVerdict:
    client_id: int
    verdict: Verdict
    votes: dict[str, str]
    values: dict[str, float | None]
    n_adversarial: int
    n_natural: int
    n_abstain: int
    # Classes this client appears unreliable on. Drives per-class trust weighting.
    suspect_classes: list[int] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "client_id": self.client_id,
            "verdict": self.verdict.value,
            "votes": self.votes,
            "values": self.values,
            "n_adversarial": self.n_adversarial,
            "n_natural": self.n_natural,
            "n_abstain": self.n_abstain,
            "suspect_classes": self.suspect_classes,
        }


def _band_vote(value: float | None, low: float, high: float, higher_is_adversarial: bool = True) -> Vote:
    """Vote on one signal, abstaining inside the band or when the value is unusable."""
    if value is None or not np.isfinite(value):
        return Vote.ABSTAIN
    if low is None or high is None:
        # An enabled signal with no calibrated band. config.py refuses this combination
        # before a run starts, so reaching here means the profiler was driven directly.
        # Abstaining is the only safe answer: comparing against None would raise, and
        # guessing a threshold is exactly what the OPEN-decision gate exists to prevent.
        return Vote.ABSTAIN
    if higher_is_adversarial:
        if value >= high:
            return Vote.ADVERSARIAL
        if value < low:
            return Vote.NATURAL
    else:
        if value <= low:
            return Vote.ADVERSARIAL
        if value > high:
            return Vote.NATURAL
    return Vote.ABSTAIN


def suspect_classes(
    confidence_drop: np.ndarray | None,
    quantile: float = 0.75,
    min_drop: float = 0.0,
) -> list[int]:
    """Classes where this client hurt the global model most.

    Feeds per-class trust weighting: a noisy client is unreliable on *some* classes, and
    only those output-layer rows need down-weighting. Returns classes whose confidence drop
    is both positive and above the given quantile of that client's own drops — relative to
    itself, so a mildly noisy client is not judged against an attacker's scale.
    """
    if confidence_drop is None:
        return []
    drop = np.asarray(confidence_drop, dtype=np.float64)
    finite = drop[np.isfinite(drop)]
    if finite.size == 0:
        return []
    cutoff = max(float(np.quantile(finite, quantile)), min_drop)
    return [int(c) for c in np.where(np.isfinite(drop) & (drop > cutoff))[0]]


def gap_band(
    values,
    min_gap: float = 0.08,
    max_frac: float = 0.35,
    gate_gap: float | None = None,
    pick: str = "largest",
) -> float | None:
    """A band computed from THIS round's scores rather than fixed in advance -- D-049.

    Returns the lowest score in the upper group, so the caller excludes on `>=` exactly as
    `_band_vote` already does. None means ABSTAIN: exclude nobody this round.

    WHY A GAP AND NOT A NUMBER
    --------------------------
    `cluster_margin` reaches AUC 0.9999 against P2 under a full-strength attack, yet a
    fixed band measured 82.74 %-99.68 % detection across five seeds. With a ranking that
    good every point of that spread is the THRESHOLD, not the signal: one constant applied
    to five Dirichlet partitions whose margin scales differ.

    LFighter never has this problem because it never uses a constant -- it clusters and
    rejects one group, which rescales itself each round. That is also exactly why it
    discards 39 % of an attack-free federation: a rule that always fires cannot say
    "nobody here". Normalising our scores per round instead was tried and failed
    (`robust_band --normalise mad`: worst-case detection 85.65 % -> 43.55 %), because the
    population being normalised against CONTAINS the 20 % of attackers who move the median
    and MAD they are supposed to be measured against.

    This takes the relative part without that flaw. The cut is a distance between two
    scores in the same round, on one scale, so a partition that shifts every margin moves
    the gap with it; and `min_gap` restores the abstention LFighter cannot express.

    TWO ASSUMPTIONS, BOTH DELIBERATE AND BOTH DECLARED
    --------------------------------------------------
    * Only gaps ABOVE the median are considered. The adversarial group is the minority --
      a gap in the lower half would be splitting benign clients from one another.
    * `max_frac` refuses to act when the implied group is larger than that fraction. A
      rule that would discard a third of the federation has not found an attack; it has
      found structure in the partition, and abstaining is the safer error.

    Measured in replay over five seeds at `min_gap=0.08`, held out on seeds 3-4:
    P3 100.00 % mean and worst, P2 0.00 %, P1 7.53 % mean / 14.60 % worst, and 0.00 %
    false alarms on a federation with no attacker in it.
    """
    finite = np.array([float(v) for v in values if v is not None and np.isfinite(v)],
                      dtype=np.float64)
    finite.sort()
    n = finite.size
    if n < 4:
        return None

    start = n // 2
    gaps = finite[start + 1:] - finite[start:-1]
    if gaps.size == 0:
        return None

    # D-053. The abstention test and the cut placement are two decisions, and tying them
    # to one constant priced them against each other. Measured on the three-pair run:
    # `lowest` at min_gap 0.08 caught 35.16 % with 0.00 % clean false alarms, at 0.02 it
    # caught 60.65 % but fired on an attack-free federation 5.00 % of the time. The same
    # constant that reaches the lower attacker subgroups also opens the rule when there is
    # nothing there.
    #
    # `gate_gap` is now the abstention test alone and stays strict. On an attack-free
    # federation the largest gap present measures 0.009-0.014, so a gate at 0.08 never
    # opens and contribution 4 holds BY CONSTRUCTION. Re-measured with the gate in place,
    # `lowest` at cut 0.02 keeps 60.65 % detection at 0.00 % clean false alarms.
    #
    # gate_gap=None reuses min_gap, which is the single-number D-049 rule exactly.
    gate = min_gap if gate_gap is None else gate_gap
    if float(gaps.max()) < gate:
        return None

    if pick == "lowest":
        # D-052. The most INCLUSIVE qualifying cut, not the widest.
        #
        # One flip pair makes one attacker group, and the widest gap is its boundary.
        # THREE pairs make three groups at three score levels, so the widest gap falls
        # between two of them and the rule takes only the topmost. That is the one
        # explanation consistent with every measurement: concat/2 30.97 %, every min_gap
        # from 0.00 to 0.08 identically 30.97 %, qmax/6 31.29 %. Thirty-one per cent of
        # twenty attackers is 6.2 clients and the subgroups are 7 / 7 / 6 -- one group,
        # every time, however the evidence was projected.
        #
        # Cutting at the lowest qualifying gap sweeps in every group above it; `max_frac`
        # is what stops that becoming "exclude everyone".
        for i in range(gaps.size):
            if float(gaps[i]) < min_gap:
                continue
            cut = start + i + 1
            if (n - cut) / n <= max_frac:
                return float(finite[cut])
        return None

    best = int(np.argmax(gaps))
    if float(gaps[best]) < min_gap:
        return None
    cut = start + best + 1
    if (n - cut) / n > max_frac:
        return None
    return float(finite[cut])


def suspect_classes_population(
    drops: np.ndarray | None,
    z: float = 2.0,
) -> list[list[int]]:
    """Classes where THIS client hurt the model more than the others did -- D-047.

    `suspect_classes` above ranks a client against itself. Measured over 3,600+ retained
    client-rounds that rule flagged **exactly 3.00 classes for every client**, benign and
    adversarial alike: with `min_drop = 0.0` the quantile has no absolute floor, so three
    of ten classes always clear it. A perfectly flat benign client still loses three
    output rows, and a client that genuinely collapsed one class is flagged on two
    innocent ones alongside it.

    Worse, it cannot see the obvious confound. Dog is the hardest CIFAR-10 class, so
    almost every client costs the model confidence on dog; ranking within a client reads
    that as "this client is unreliable on dog". Measured: benign clients had the attacked
    class flagged 52.2 % of the time on seed 0, against the 30 % that flagging three of
    ten classes gives by chance. That is the same confound that makes LFighter select
    dog/cat on a federation with no attacker in it, in milder form, on our side.

    So compare each client to the POPULATION, per class, per round. If a class is hard for
    everyone, the median absorbs it and nobody is flagged; a client that stands out
    against its peers on one class is flagged on that class alone. Median and MAD rather
    than mean and SD, because up to 20 % of the population is adversarial by design and
    would move both -- the same reasoning, and the same `mad_normalise` convention, as
    D-041.

    Returns one list per row of `drops`, which must be (n_clients, n_classes). Fewer than
    three clients gives no usable population, and every list comes back empty: abstain
    rather than guess, as everywhere else in the profiler.
    """
    if drops is None:
        return []
    x = np.asarray(drops, dtype=np.float64)
    if x.ndim != 2:
        return []
    n = x.shape[0]
    if n < 3:
        return [[] for _ in range(n)]

    with np.errstate(invalid="ignore"):
        median = np.nanmedian(x, axis=0)
        mad = np.nanmedian(np.abs(x - median), axis=0) * 1.4826

    # A class every client moved identically has MAD 0. Dividing would make every tiny
    # difference infinitely significant, so such a class flags nobody.
    scale = np.where(np.isfinite(mad) & (mad > 1e-12), mad, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        scores = (x - median) / scale

    out: list[list[int]] = []
    for row in scores:
        hits = np.isfinite(row) & (row > z)
        out.append([int(c) for c in np.flatnonzero(hits)])
    return out


class TernaryProfiler:
    """Formulation 4, with the ambiguous band made reachable."""

    def __init__(self, thresholds: Thresholds, enabled_signals: set[str] | None = None) -> None:
        self.t = thresholds
        # Ablation hook: {"concentration", "symmetry", "tcs"}. Dropping one leaves two,
        # which must then both agree for a verdict.
        #
        # `is None` rather than a truthiness test: an EMPTY set is falsy, so `or` would
        # silently turn "disable everything" into "enable everything" and the guard below
        # would never fire. None means "not specified"; an empty set is an error.
        if enabled_signals is None:
            # The formulation's three. FlipDiffer's measures are opt-in: they are
            # always MEASURED, but a measure only decides once someone has calibrated
            # its band and named it here.
            self.enabled = {"concentration", "symmetry", "tcs"}
        else:
            self.enabled = set(enabled_signals)
        if not self.enabled:
            raise ValueError("at least one signal must be enabled")

    def classify(
        self,
        client_id: int,
        concentration_ratio: float | None,
        symmetry: float | None,
        tcs: float | None,
        offdiag_mass: float | None,
        confidence_drop: np.ndarray | None = None,
        wrong_confidence: float | None = None,
        mean_entropy: float | None = None,
        wrong_entropy: float | None = None,
        instability: float | None = None,
        knn_agreement: float | None = None,
        shared_damage: float | None = None,
        cluster_margin: float | None = None,
        anchor: float | None = None,
    ) -> ClientVerdict:
        # `_band_vote` has one convention: above _hi is ADVERSARIAL, below _lo is
        # NATURAL. Two of the three FlipDiffer measures run the other way, so they are
        # INVERTED here rather than in the band, which keeps every threshold in the
        # config reading in the same direction and stops a sign error hiding in a YAML
        # file where no test would ever see it.
        #
        #   wrong_confidence  high = confidently wrong   -> already adversarial-high
        #   instability       LOW  = same mistake always -> invert to `stability`
        #   knn_agreement     LOW  = class dispersed     -> invert to `knn_dispersion`
        stability = None if instability is None else 1.0 - instability
        knn_dispersion = None if knn_agreement is None else 1.0 - knn_agreement
        # Entropy is LOW for a confidently-wrong attacker, so it inverts too. Both are
        # already normalised to [0, 1] by division by log C, which keeps a band chosen
        # on CIFAR-10 meaningful on CIFAR-100.
        decisiveness = None if mean_entropy is None else 1.0 - mean_entropy
        wrong_decisiveness = None if wrong_entropy is None else 1.0 - wrong_entropy

        values = {
            "concentration_ratio": _clean(concentration_ratio),
            "symmetry": _clean(symmetry),
            "tcs": _clean(tcs),
            "offdiag_mass": _clean(offdiag_mass),
            "wrong_confidence": _clean(wrong_confidence),
            "decisiveness": _clean(decisiveness),
            "wrong_decisiveness": _clean(wrong_decisiveness),
            "stability": _clean(stability),
            "knn_dispersion": _clean(knn_dispersion),
            "shared_damage": _clean(shared_damage),
            "cluster_margin": _clean(cluster_margin),
            "anchor": _clean(anchor),
        }

        # A client that moved almost nothing is clean, whatever the ratios say. Without
        # this, tiny numerical noise produces a large concentration_ratio and a clean
        # client gets called an attacker.
        if (
            self.t.damage_floor is not None
            and offdiag_mass is not None
            and np.isfinite(offdiag_mass)
            and offdiag_mass < self.t.damage_floor
        ):
            return ClientVerdict(
                client_id=client_id,
                verdict=Verdict.CLEAN,
                votes={"reason": "below damage_floor"},
                values=values,
                n_adversarial=0, n_natural=0, n_abstain=0,
                suspect_classes=[],
            )

        votes: dict[str, str] = {}
        if "concentration" in self.enabled:
            votes["concentration"] = _band_vote(
                concentration_ratio, self.t.conc_lo, self.t.conc_hi
            ).value
        if "symmetry" in self.enabled:
            votes["symmetry"] = _band_vote(symmetry, self.t.sym_lo, self.t.sym_hi).value
        if "tcs" in self.enabled:
            votes["tcs"] = _band_vote(tcs, self.t.tcs_lo, self.t.tcs_hi).value
        if "wrong_confidence" in self.enabled:
            votes["wrong_confidence"] = _band_vote(
                wrong_confidence, self.t.wrong_conf_lo, self.t.wrong_conf_hi
            ).value
        if "entropy" in self.enabled:
            votes["entropy"] = _band_vote(
                decisiveness, self.t.entropy_lo, self.t.entropy_hi
            ).value
        if "wrong_entropy" in self.enabled:
            votes["wrong_entropy"] = _band_vote(
                wrong_decisiveness, self.t.wrong_entropy_lo, self.t.wrong_entropy_hi
            ).value
        if "stability" in self.enabled:
            votes["stability"] = _band_vote(
                stability, self.t.stability_lo, self.t.stability_hi
            ).value
        if "knn" in self.enabled:
            votes["knn"] = _band_vote(
                knn_dispersion, self.t.knn_lo, self.t.knn_hi
            ).value
        if "shared_damage" in self.enabled:
            votes["shared_damage"] = _band_vote(
                shared_damage, self.t.shared_damage_lo, self.t.shared_damage_hi
            ).value
        if "cluster_margin" in self.enabled:
            votes["cluster_margin"] = _band_vote(
                cluster_margin, self.t.cluster_margin_lo, self.t.cluster_margin_hi
            ).value
        if "anchor" in self.enabled:
            votes["anchor"] = _band_vote(
                anchor, self.t.anchor_lo, self.t.anchor_hi
            ).value

        n_adv = sum(v == Vote.ADVERSARIAL.value for v in votes.values())
        n_nat = sum(v == Vote.NATURAL.value for v in votes.values())
        n_abs = sum(v == Vote.ABSTAIN.value for v in votes.values())

        authority = self.t.exclusion_signal
        if authority and authority in votes:
            # D-042 two-stage. Stage 1: the named signal alone decides exclusion.
            # Stage 2: the remaining signals split the survivors into CLEAN and NOISY,
            # which drives per-class weighting rather than exclusion.
            #
            # An abstaining authority means "not excluded", not "ambiguous": it has no
            # opinion this round — the anchored signal before its window fills, the
            # cluster margin when the geometry is degenerate — and the only signal that
            # can exclude has declined to. The client keeps full weight and stage 2 still
            # runs. AMBIGUOUS cannot be reached on this path at all, which is what makes
            # the verdict genuinely three-way.
            others = {k: v for k, v in votes.items() if k != authority}
            stage2_nat = sum(v == Vote.NATURAL.value for v in others.values())
            if votes[authority] == Vote.ADVERSARIAL.value:
                verdict = Verdict.ADVERSARIAL
            elif stage2_nat >= self.t.min_votes:
                verdict = Verdict.NOISY
            else:
                verdict = Verdict.CLEAN
        elif n_adv >= self.t.min_votes and n_adv > n_nat:
            verdict = Verdict.ADVERSARIAL
        elif n_nat >= self.t.min_votes and n_nat > n_adv:
            verdict = Verdict.NOISY
        else:
            verdict = Verdict.AMBIGUOUS

        return ClientVerdict(
            client_id=client_id,
            verdict=verdict,
            votes=votes,
            values=values,
            n_adversarial=n_adv,
            n_natural=n_nat,
            n_abstain=n_abs,
            # Only a retained client needs per-class treatment; an excluded one is moot.
            suspect_classes=(
                suspect_classes(confidence_drop)
                if verdict in (Verdict.NOISY, Verdict.AMBIGUOUS) else []
            ),
        )

    def classify_round(self, records: list[dict]) -> list[ClientVerdict]:
        """Classify every client from one round's shape statistics."""
        return [
            self.classify(
                client_id=int(r["client_id"]),
                concentration_ratio=r.get("concentration_ratio"),
                symmetry=r.get("symmetry"),
                tcs=r.get("tcs"),
                offdiag_mass=r.get("offdiag_mass"),
                confidence_drop=r.get("confidence_drop"),
                anchor=r.get("anchor"),
            )
            for r in records
        ]


def _clean(value) -> float | None:
    """NaN is not valid JSON, so it becomes None on the way out."""
    if value is None:
        return None
    value = float(value)
    return None if not np.isfinite(value) else value


def verdict_counts(verdicts: list[ClientVerdict]) -> dict[str, int]:
    counts = {v.value: 0 for v in Verdict}
    for cv in verdicts:
        counts[cv.verdict.value] += 1
    return counts


def score_weights_against_truth(
    rows: list[dict],
    true_profiles: dict[int, str],
) -> dict:
    """D-038. Who did this defense exclude, by true profile --- scored from WEIGHTS.

    The companion to `score_against_truth` below. That one needs a ternary verdict, which
    only FedDiff produces; every baseline emits an aggregation weight and nothing else.
    This scores them on the same footing, which is what makes `p2_false_exclusion_rate`
    reportable for FoolsGold, LFighter, FedNoRo and the rest rather than for FedDiff alone.

    `rows` is one dict per client with `client_id`, `share` and `excluded`.
    A client counts as excluded at weight <= 0.

    **Diagnostic only.** Reads ground truth, written after the decision, never an input
    to it.

    `mean_share` is reported alongside the counts because several baselines down-weight
    rather than reject. A method that leaves P2 clients a tenth of their fair share has
    not retained them in any useful sense, and a yes/no on weight > 0 would hide exactly
    that --- which is the behaviour this project predicts for similarity-based defenses.
    """
    profiles = ["p1_benign", "p2_noisy", "p3_attacker", "unknown"]
    matrix = {p: {"kept": 0, "excluded": 0} for p in profiles}
    shares: dict[str, list[float]] = {p: [] for p in profiles}

    for row in rows:
        profile = true_profiles.get(int(row["client_id"]), "unknown")
        if profile not in matrix:
            profile = "unknown"
        matrix[profile]["excluded" if row["excluded"] else "kept"] += 1
        shares[profile].append(float(row.get("share", 0.0)))

    def rate(profile: str, key: str) -> float | None:
        total = matrix[profile]["kept"] + matrix[profile]["excluded"]
        return matrix[profile][key] / total if total else None

    def mean_share(profile: str) -> float | None:
        values = shares[profile]
        return float(np.mean(values)) if values else None

    return {
        "confusion": matrix,
        "p1_false_exclusion_rate": rate("p1_benign", "excluded"),
        "p2_false_exclusion_rate": rate("p2_noisy", "excluded"),
        "p2_retained_rate": rate("p2_noisy", "kept"),
        "p3_detection_rate": rate("p3_attacker", "excluded"),
        "p3_missed_rate": rate("p3_attacker", "kept"),
        "mean_share": {p: mean_share(p) for p in profiles},
    }


def score_against_truth(
    verdicts: list[ClientVerdict],
    true_profiles: dict[int, str],
) -> dict:
    """Confusion matrix of verdict against true profile, plus the headline metrics.

    **Diagnostic only.** Reads ground truth and must never influence a decision.

    The metric the paper lives on is `p2_false_exclusion_rate`: honest noisy clients called
    adversarial. No prior work reports it, because no prior benchmark has an honest-noisy
    population to measure it on.
    """
    profiles = ["p1_benign", "p2_noisy", "p3_attacker", "unknown"]
    verdict_names = [v.value for v in Verdict]
    matrix = {p: {v: 0 for v in verdict_names} for p in profiles}

    for cv in verdicts:
        truth = true_profiles.get(cv.client_id, "unknown")
        if truth not in matrix:
            truth = "unknown"
        matrix[truth][cv.verdict.value] += 1

    def rate(profile: str, verdict: str) -> float | None:
        total = sum(matrix[profile].values())
        return matrix[profile][verdict] / total if total else None

    return {
        "confusion": matrix,
        # HEADLINE: honest noisy clients wrongly called adversarial.
        "p2_false_exclusion_rate": rate("p2_noisy", "adversarial"),
        "p2_retained_rate": rate("p2_noisy", "noisy"),
        "p2_ambiguous_rate": rate("p2_noisy", "ambiguous"),
        "p3_detection_rate": rate("p3_attacker", "adversarial"),
        "p3_missed_rate": rate("p3_attacker", "noisy"),
        "p1_false_exclusion_rate": rate("p1_benign", "adversarial"),
        "counts": verdict_counts(verdicts),
    }
