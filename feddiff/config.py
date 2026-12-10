"""Configuration schema for FedDiff.

Every experiment is a YAML file. Nothing is configured in code.

The important behaviour here is `Config.validate()`. Fields that correspond to an OPEN
decision in DECISIONS.md default to ``None``, and validate() refuses to run until the
researcher has set them. This is deliberate: it makes it impossible for an FL
hyperparameter nobody chose to end up in a published result.

Do not add default values to silence validate(). Ask instead.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class UnmadeDecisionError(Exception):
    """Raised when a config leaves an OPEN decision unset."""


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


@dataclass
class ExperimentCfg:
    name: str = "unnamed"
    # "research" configs must have every OPEN decision resolved.
    # "smoke" configs may use placeholder values — they test plumbing only and
    # their results are stamped non-scientific in the run manifest.
    kind: str = "research"
    notes: str = ""


@dataclass
class DataCfg:
    # "mnist" | "cifar10" | "cifar100"
    dataset: str | None = None
    root: str = "data"
    # Where CIFAR-N human-annotated label files live (see DECISIONS.md D-005).
    cifar_n_dir: str = "data/cifar_n"
    # Which CIFAR-10N annotator set the P2 population uses.
    # One of: aggregate | random1 | random2 | random3 | worst
    # CIFAR-100N has a single set, so this is ignored for cifar100.
    cifar_n_variant: str | None = None
    num_workers: int = 2
    # Standard CIFAR augmentation: 4-pixel pad + random crop, horizontal flip.
    # HONESTY FLAG (D-022): LFighter does not report its augmentation. True is the
    # standard CIFAR recipe, not a reproduced setting. Say so in the paper.
    augment: bool = True


@dataclass
class PartitionCfg:
    # "dirichlet" | "iid"  — see DECISIONS.md D-004
    scheme: str = "dirichlet"
    # OPEN O-004. Hsu et al. arXiv:1909.06335 use 0.1 / 0.5 / 1.0.
    alpha: float | None = None
    min_samples_per_client: int = 10


@dataclass
class PopulationCfg:
    """Fractions of clients in each profile. Must sum to 1.0.

    OPEN O-005. There is no precedent for the P1/P2 split — it is this project's
    novel axis, so it is a free design choice.
    """

    p1_benign: float | None = None
    p2_noisy: float | None = None
    p3_attacker: float | None = None


@dataclass
class AttackCfg:
    """Targeted label flipping. See DECISIONS.md D-007.

    v1 is deliberately simple: all attackers share one fixed source->target pair,
    set here. No coordination logic, no adaptation.
    """

    enabled: bool = True
    # OPEN O-006. Tolpegin et al. (ESORICS 2020) use CIFAR-10 dog(5) -> cat(3).
    source_class: int | None = None
    target_class: int | None = None
    # Fraction of the attacker's source-class samples that get flipped.
    flip_rate: float | None = None

    # D-045. MULTI-PAIR label flipping. None (the default) leaves every existing run
    # bit-identical: `source_class`/`target_class` are used exactly as before.
    #
    # When set, e.g. [[5, 3], [9, 1], [4, 7]], attackers are split into subgroups and each
    # subgroup flips a DIFFERENT pair. That heterogeneity is the point. If every attacker
    # flipped all pairs they would still share one gradient direction and a k=2 clustering
    # could still isolate them; with different pairs per subgroup the attackers occupy
    # several distinct regions and no two-cluster split can separate them from the honest
    # majority.
    #
    # This is aimed squarely at a stated assumption of LFighter: `most_moved_classes`
    # returns exactly TWO classes, and the paper's rationale ("the contradicting objectives
    # are reflected in the source and target class neurons") presumes a single pair. With
    # three pairs, six classes carry attack signal and the top two capture at most one of
    # them. NOTE that `cluster_margin` inherits the same two-class projection, so FedDiff
    # is expected to degrade too; the question this setting asks is which degrades less and
    # what happens to P2 retention, not whether FedDiff is immune.
    pairs: list[list[int]] | None = None


@dataclass
class ModelCfg:
    # D-019: resnet18. "simple_cnn" kept as a fast development stand-in.
    arch: str | None = None
    num_classes: int | None = None
    # D-021: GroupNorm, not BatchNorm. BatchNorm's running statistics are estimated on
    # each client's skewed local distribution and then averaged, which corrupts them at
    # alpha=0.5. Deliberate deviation from LFighter/FedCorr - declare it in the paper.
    norm_layer: str = "groupnorm"
    # Groups for GroupNorm. Ignored when norm_layer is batchnorm.
    norm_groups: int = 32


@dataclass
class TrainCfg:
    # OPEN O-002.
    optimizer: str | None = None
    lr: float | None = None
    momentum: float | None = None
    weight_decay: float | None = None
    batch_size: int | None = None
    local_epochs: int | None = None


@dataclass
class FederationCfg:
    # OPEN O-003.
    num_clients: int | None = None
    clients_per_round: int | None = None
    num_rounds: int | None = None


@dataclass
class RootSetCfg:
    """Server-side clean root set. Approved in DECISIONS.md D-006.

    Must be disjoint from every client's data and from the test set — the data
    layer asserts this.
    """

    enabled: bool = True
    # OPEN O-007. FLTrust (arXiv:2012.13995) studies sensitivity to this size.
    size: int | None = None
    class_balanced: bool = True


@dataclass
class SignalsCfg:
    """Which profiling signals to compute, and how often.

    Signals are computed during warm-up too (D-025) — they just do not influence
    aggregation yet. That way the warm-up length itself becomes something the logs can
    settle rather than an assumption.
    """

    # Tier 2, needs root_set.enabled (D-006). FedDiff v1 stage 1.
    probe: bool = True
    # Compute every N rounds. 1 is affordable: ~100 root images per client per round.
    probe_every: int = 1
    # Group probe statistics by TRUE profile and log the result. Diagnostic only — it
    # reads ground truth, so it must never inform a decision. Answers the Phase 5
    # go/no-go question from round 1 instead of week 10.
    separation_report: bool = True
    # Formulations 2, 3 and 5: Sym, Conc and TCS from the induced transition matrix.
    transition: bool = True
    # Rounds over which TCS averages. None follows Formulation 5 and uses all rounds; an
    # integer keeps a sliding window, which reacts faster to a client that changes
    # behaviour mid-run. This is an OPEN hyperparameter - see docs/noise_formulation.
    tcs_window: int | None = None

    # --- FlipDiffer_V4 measures (deck slides 10-21), D-033 ------------------
    # Computes all three of the deck's detection methods on the clean root set:
    #   1. measures & threshold  -> strangeness, mean_entropy, wrong_confidence,
    #                               wrong_entropy
    #   2. model prediction      -> reliability, instability, systematic_error
    #   3. kNN                   -> knn_agreement, knn_disagreement
    # They share the client's single forward pass, so the marginal cost is one hook plus
    # an O(n_root^2) similarity per client - negligible against local training.
    #
    # Computing them is separate from VOTING on them. This flag fills the logs; a signal
    # only influences aggregation once it appears in aggregation.enabled_signals, which
    # in turn requires its thresholds to be set. Measure first, decide second.
    flipdiffer_measures: bool = True
    # Neighbours for method 3. At D-018's 100-sample root set (10 per class) k = 5 means
    # half a class, so agreement is coarse but interpretable. Raising k past 9 starts
    # reaching outside the class no matter how good the embedding is.
    knn_k: int = 5
    # "euclidean" is the deck's formula, d(x_i, x_j) = ||z_i - z_j||_2 (slide 20), and is
    # what anything the paper reports should use. "cosine" is the scale-free ablation.
    knn_distance: str = "euclidean"


@dataclass
class AggregationCfg:
    # "fedavg" | "median" | "trimmed_mean" | "krum" | "multikrum" | "foolsgold"
    # | "contra" | "lfighter" | "fltrust" | "fldetector" | "fedcorr" | "fednoro"
    # | "feddiff"
    method: str = "fedavg"
    # D-025: 5 rounds of plain FedAvg before the profiler influences aggregation.
    # Analogous to FedCorr's 5-round warm-up stage, not identical to it.
    warmup_rounds: int | None = None
    # Weight applied to P2 clients once profiled. 0.0 collapses FedDiff to a
    # conventional binary defense — kept as an ablation.
    p2_weight: float | None = None

    # --- Trimmed Mean / Median (Yin et al., ICML 2018, arXiv:1803.01498) ---------
    # Fraction trimmed from EACH tail, per coordinate. 0.2 drops the highest and lowest
    # 20% of clients at every parameter position. At 0.5 this becomes the coordinate-wise
    # MEDIAN, so `method: median` is just this rule at maximum trim - one implementation,
    # two baselines.
    trim_ratio: float = 0.2

    # --- Krum / Multi-Krum (Blanchard et al., NeurIPS 2017) ---------------------
    # How many clients Multi-Krum keeps and averages. 1 is plain KRUM, so again one
    # implementation covers both baselines. None -> n - f - 2, the paper's default.
    krum_selected: int | None = None
    # Krum needs an estimate f of the number of Byzantine clients. The original paper
    # GRANTS the defense this knowledge, and every comparison since follows suit, so it
    # is granted here too - as a fraction of participants.
    # NOTE FOR THE PAPER: this is an advantage the baseline gets and FedDiff does not.
    # Say so explicitly rather than letting a reviewer find it.
    assumed_attacker_fraction: float = 0.2

    # --- FedDiff: ternary profiler thresholds (Formulation 4) -------------------
    # ALL OPEN. These must be CALIBRATED from the Phase 5 separation report, not guessed,
    # so they default to None and `method: feddiff` refuses to run until they are set.
    # Two-sided bands on purpose: a client must clear the *_hi threshold to be called
    # adversarial and sit below *_lo to be called natural. Anything between is genuinely
    # ambiguous, which is what makes the third class reachable at all.
    damage_floor: float | None = None      # below this off-diagonal mass, the client is clean
    conc_lo: float | None = None           # concentration_ratio band (Formulation 3)
    conc_hi: float | None = None
    sym_lo: float | None = None            # Sym(That) band (Formulation 2)
    sym_hi: float | None = None
    tcs_lo: float | None = None            # temporal consistency band (Formulation 5)
    tcs_hi: float | None = None
    # --- FlipDiffer_V4 measure bands (D-033) -------------------------------
    # Also OPEN, and for the same reason. Each is only REQUIRED when its signal appears
    # in enabled_signals - so a measure can be logged and studied for as long as the
    # researcher wants before it is allowed to decide anything.
    #
    # Direction of each band, which is easy to get backwards:
    #   wrong_confidence  HIGH = confidently wrong = adversarial
    #   instability       LOW  = same mistake every round = adversarial
    #   knn_agreement     LOW  = class dispersed in embedding space = adversarial
    # `_band_vote` in the profiler always reads "above _hi is adversarial", so the two
    # signals that run the other way are INVERTED before voting - see the profiler.
    wrong_conf_lo: float | None = None     # method 1: confidently-wrong band
    wrong_conf_hi: float | None = None
    # Method 1 again, and empirically the strongest single signal measured so far:
    # an attacker is CONFIDENTLY wrong, so its entropy is LOW. Both the overall mean
    # entropy and the entropy restricted to wrong predictions separate; they correlate
    # at ~0.99, so enable ONE of them, not both - combining adds nothing and dilutes.
    # Bands are stated on the INVERTED quantity (1 - normalised entropy) so that, like
    # every other band here, higher means more adversarial.
    entropy_lo: float | None = None
    entropy_hi: float | None = None
    wrong_entropy_lo: float | None = None
    wrong_entropy_hi: float | None = None
    stability_lo: float | None = None      # method 2: 1 - instability, so high = rigid
    stability_hi: float | None = None
    knn_lo: float | None = None            # method 3: 1 - knn_agreement, high = dispersed
    knn_hi: float | None = None
    # D-037 - the cross-client signal. Every other band above scores one client on its
    # own, and all of them stall at ~0.77 separating adversarial from benign, because
    # coordination is not visible from inside a single client. This one asks how many
    # OTHER clients damaged the same class, weighted by how badly. HIGH is adversarial.
    shared_damage_lo: float | None = None
    shared_damage_hi: float | None = None
    # D-040 - the only band here on a signal that does NOT come from the probe. Every
    # probe-derived statistic plateaus near 0.75 separating adversarial from benign;
    # this reads the raw output-layer gradient, the channel LFighter uses, and reaches
    # an effective AUC of at least 0.933 on the same runs. Bounded in [-1, 1]; HIGH
    # means close to the suspicious cluster.
    #
    # CAVEAT for calibration: k-means always returns two clusters, so with no attacker
    # present it still splits the honest population and flags a minority. Verify the
    # band against the no-attack control before trusting it.
    cluster_margin_lo: float | None = None
    cluster_margin_hi: float | None = None
    # D-043. Rounds in the trailing mean applied to the margin BEFORE the band, and how
    # many must exist before it speaks. 1 disables smoothing and recovers the per-round
    # rule, which is the ablation.
    #
    # Measured on 20261115-182226_cm_pointB against 20261115-161112_cm_control, holding
    # clean-federation false positives, P1 and P2 all at or under 2 %:
    #
    #     K = 1   best band 0.4717  ->  P3 caught 62.74 %
    #     K = 3   best band 0.3632  ->  P3 caught 90.48 %
    #     K = 5   best band 0.3386  ->  P3 caught 94.84 %
    #     K = 10  best band 0.3227  ->  P3 caught 94.84 %
    #     K = 20  best band 0.3113  ->  P3 caught 93.87 %
    cluster_margin_window: int = 1
    cluster_margin_min_observations: int = 5

    # D-051. How many of the most-moved output-layer classes the margin is read from, and
    # how they are combined. The defaults reproduce the pre-D-051 signal exactly:
    # 2 classes, concatenated, one k = 2 split -- LFighter's projection.
    #
    #   margin_aggregate "concat"  one split on the concatenated rows. Correct for ONE
    #                              flip pair, and capped at one pair by construction.
    #   margin_aggregate "max"     one split per class on that row alone, then each
    #                              client's most incriminating class. Sees every pair,
    #                              at the cost of a maximum over `margin_classes` draws,
    #                              which lifts benign scores too.
    #
    # Multi-pair setting (3 pairs, 6 classes carrying signal): margin_classes 6,
    # margin_aggregate "max". Do NOT raise these on the single-pair runs -- those results
    # are measured and reported at the defaults.
    #   "max"    per-class k=2 splits, each client's most incriminating class. Flawed:
    #            k-means returns two clusters even on an unattacked class, so every
    #            benign client gets `margin_classes` chances at a spurious high score.
    #   "qmax"   the same, each class weighted by how well its two clusters actually
    #            separate. An arbitrary split cannot incriminate anyone. No new constant.
    #   "multi"  one clustering of the concatenated rows with k chosen by silhouette over
    #            2..margin_max_k. Three attacker subgroups plus the honest majority is
    #            FOUR groups, which k=2 cannot express -- LFighter is capped at two
    #            classes AND two clusters, and lifting only the first achieves nothing.
    margin_classes: int = 2
    margin_aggregate: str = "concat"
    # Upper bound on k for "multi" only. k is chosen, not fixed: with no structure present
    # silhouette picks 2 and the method degenerates to the shipped split, which is what
    # keeps contribution 4 reachable. 4 covers three disjoint pairs plus the honest group.
    margin_max_k: int = 4

    # D-041 - anchored damage, the band that decides exclusion. Unlike every other band
    # here, these two were read off a MEASURED operating point rather than a percentile
    # of one population: on the d038 run, 0.6995 gives 98.1 % detection at 9.9 % benign
    # false exclusion, and 0.7341 gives 92.1 % at 1.6 %. The paper quotes the second.
    anchor_lo: float | None = None
    anchor_hi: float | None = None
    # Rounds in the trailing mean, and how many must exist before the signal speaks.
    # The band is calibrated on an averaged score, so applying it to a single round would
    # judge a client on evidence the band was never set against.
    anchor_window: int = 30
    anchor_min_observations: int = 5
    # D-042. Which enabled signal is the EXCLUSION AUTHORITY. Naming it here rather than
    # hardcoding one makes the paper's core experiment a config change: the same evidence
    # decides exclusion under a ternary rule (`exclusion_signal: cluster_margin`) or under
    # the flat vote that every binary defense uses (`exclusion_signal: null`). Identical
    # signal, identical seed, different decision structure.
    #
    # null is the ablation, not a disabled feature.
    exclusion_signal: str | None = None

    # D-030 - FedCorr's weight for a client its LID-GMM flags as noisy. 0.0 is FedCorr's
    # own behaviour (full exclusion during preprocessing) and is exactly the behaviour
    # this project argues against, so it is the default here. Raise it to study a softer
    # variant; do not raise it and still call the result FedCorr.
    fnll_noisy_weight: float = 0.0

    # How many enabled signals must agree. 2 of 3 is a majority for the original three;
    # raise it as signals are added, or unanimity gets impossible and everything lands
    # in AMBIGUOUS.
    min_votes: int = 2
    # Ablation hook and the switch that lets a measure decide. Subset of
    # {"concentration", "symmetry", "tcs", "wrong_confidence", "stability", "knn"}.
    # Empty means the original three only - adding a FlipDiffer measure is deliberate.
    enabled_signals: list = field(default_factory=list)

    # --- FedDiff: trust weights -------------------------------------------------
    # Weight for a client the profiler could not classify. This is a real policy choice:
    # treating AMBIGUOUS as noisy keeps data (aligned with the project's thesis) but
    # weakens attack resistance; treating it as adversarial does the reverse.
    ambiguous_weight: float | None = None
    # Extra scaling applied to the output-layer rows of the classes a retained client is
    # judged unreliable on. THE AGGREGATION CONTRIBUTION: the feature extractor keeps full
    # weight; only the suspect classifier rows are reduced.
    suspect_class_weight: float | None = None
    # D-047. WHICH classes count as suspect.
    #   "quantile"   - each client's own top quartile of confidence drops. The shipped
    #                  rule, and measurably broken: with min_drop = 0.0 there is no
    #                  absolute floor, so it flags EXACTLY 3 of 10 classes for every
    #                  client unconditionally -- measured 3.00 across 3,600+ retained
    #                  client-rounds, benign and adversarial alike.
    #   "population" - flag class c only when this client's drop on c is an outlier
    #                  against what every OTHER client did to c this round.
    # Default stays "quantile" so no existing run changes without being asked.
    suspect_class_rule: str = "quantile"
    # Robust-z cutoff for the population rule, in MADs above the per-class median.
    suspect_class_z: float = 2.0
    # D-047. Compute suspect classes for CLEAN clients too. Under D-042 routing CLEAN is
    # the RESIDUAL bucket -- the authority did not exclude you and stage 2 could not call
    # you noisy -- so a missed attacker lands there by construction and currently keeps
    # full weight on the class it is attacking.
    suspect_classes_when_clean: bool = False

    # D-049. How the exclusion authority turns a score into a verdict.
    #   "band" - compare against the fixed `cluster_margin_hi`. The shipped behaviour.
    #   "gap"  - compute the band from THIS round's scores: cut at the largest gap above
    #            the median, and ABSTAIN when no gap is wide enough. A fixed band gave
    #            82.74-99.68 % detection across five seeds on a signal whose AUC is
    #            0.9999, so the spread was the constant, not the signal.
    # Default stays "band": the gap rule is validated in replay only until a live run
    # confirms it, and a replay cannot see that different exclusions train a different
    # model and therefore produce different margins.
    exclusion_rule: str = "band"
    # Smallest gap worth acting on. Below it the round abstains and nobody is excluded --
    # the behaviour LFighter cannot express, and the reason it discards 39 % of an
    # attack-free federation. Replay over five seeds is FLAT across 0.05-0.10, so this is
    # a plateau rather than a fitted point.
    gap_min: float = 0.08
    # D-053. The ABSTENTION gate, separate from the cut. None reuses gap_min, which is the
    # single-number D-049 rule. Measured on the three-pair run: tying both to one constant
    # forced a choice between reaching the lower attacker subgroups (cut 0.02 -> 60.65 %
    # caught) and staying silent on a clean federation (5.00 % false alarms at that cut).
    # A strict gate of 0.08 with a loose cut of 0.02 gives 60.65 % at 0.00 % -- on an
    # attack-free federation the largest gap is 0.009-0.014 and the gate never opens.
    gap_gate: float | None = None
    # D-052. "largest" is argmax over gaps, as shipped, and isolates ONE attacker group.
    # "lowest" takes the most inclusive qualifying cut and sweeps in every group above it,
    # which is what a multi-pair attack needs; `gap_max_frac` bounds it.
    gap_pick: str = "largest"
    # D-056. Rounds a cut may be reused for after the gate declines to open. 0 is the
    # D-049 behaviour exactly. The gate is a statement about this round's geometry, not
    # about whether an attacker is present -- qmax/6 + lowest fired in 71% of rounds on
    # the three-pair run and excluded nobody in the other 29%, while the same twenty
    # attackers sat in the federation. Safe on a clean run by construction: the gate never
    # opens there, so no cut is ever stored and there is nothing to carry.
    gap_hold: int = 0
    # Refuse to act when the implied group exceeds this fraction. A rule that would
    # discard a third of the federation has found partition structure, not an attack.
    gap_max_frac: float = 0.35

    # --- FedDiff: safety net ----------------------------------------------------
    # Blend the weighted result toward the coordinate-wise trimmed mean, so a missed
    # attacker cannot dominate any single coordinate. 0.0 disables it.
    safety_net: bool = True
    safety_net_weight: float = 0.0


@dataclass
class DumpCfg:
    """What to persist per client per round. See DECISIONS.md P-002.

    Full ResNet-18 updates are ~45 MB each; a Phase 5 dump would be 90-900 GB.
    The output-layer block is ~205 KB and is the only tensor the signals read.
    """

    output_layer: bool = True
    scalar_summaries: bool = True
    full_update: bool = False  # escape hatch for one short diagnostic run


@dataclass
class SimulationCfg:
    """Ray resources per client actor (D-023).

    Fractional GPUs are the point: a ResNet-18 on CIFAR-10 needs well under 24 GB, so
    packing several clients onto each RTX 3090 is what makes 100-client full participation
    fast. 0.2 gives 5 clients per GPU, so 10 concurrent across the two cards.

    Lower num_gpus_per_client to pack more; raise it if a client hits CUDA OOM.
    """

    num_cpus_per_client: float = 1.0
    num_gpus_per_client: float = 0.2


@dataclass
class LoggingCfg:
    """D-026 (supersedes D-024): CSV is the source of truth, wandb is a view.

    "csv" | "wandb" | "both". Use "both" — CSV keeps every number the paper needs on disk
    regardless of what happens to the network, and wandb draws the graphs.

    A wandb failure never stops a run: the integration disables itself with one warning and
    the run continues on CSV.
    """

    backend: str = "both"
    results_dir: str = "results"

    # wandb identity. The entity is the account or ORGANISATION that owns the runs, and
    # it is NOT necessarily your username: an account created with an academic email
    # gets an organisation entity like `you-your-university`, and the bare username is
    # then not a valid entity at all.
    # Leave EMPTY to use whatever wandb resolves as your default entity.
    # Check yours with:  python scripts/wandb_check.py --whoami
    wandb_entity: str = "suchismitamaharana2000-soongsil-university"
    wandb_project: str = "feddiff"
    # "online" | "offline" | "disabled".
    # Server outbound internet is UNVERIFIED — if it turns out to be blocked, set this to
    # "offline" and run `wandb sync results/<run>/wandb/offline-run-*` from a machine that
    # has connectivity.
    wandb_mode: str = "online"
    # Push per-client probe vectors as a wandb Table every N rounds. 0 disables it.
    # Per-client detail always lives in <run>/signals/probe_*.json either way; this is only
    # for eyeballing in the UI, and 100 clients x 100 rounds is a lot of payload.
    wandb_table_every: int = 10

    log_every: int = 1


@dataclass
class Config:
    seed: int = 0
    device: str = "cuda"
    experiment: ExperimentCfg = field(default_factory=ExperimentCfg)
    data: DataCfg = field(default_factory=DataCfg)
    partition: PartitionCfg = field(default_factory=PartitionCfg)
    populations: PopulationCfg = field(default_factory=PopulationCfg)
    attack: AttackCfg = field(default_factory=AttackCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    federation: FederationCfg = field(default_factory=FederationCfg)
    root_set: RootSetCfg = field(default_factory=RootSetCfg)
    signals: SignalsCfg = field(default_factory=SignalsCfg)
    aggregation: AggregationCfg = field(default_factory=AggregationCfg)
    dump: DumpCfg = field(default_factory=DumpCfg)
    simulation: SimulationCfg = field(default_factory=SimulationCfg)
    logging: LoggingCfg = field(default_factory=LoggingCfg)

    # -- serialisation ---------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    # -- validation ------------------------------------------------------

    def validate(self) -> None:
        """Raise if any OPEN decision is unset, or any value is incoherent.

        Smoke configs skip the OPEN check but still get the coherence checks.
        """
        if self.experiment.kind not in {"research", "smoke"}:
            raise ValueError(
                f"experiment.kind must be 'research' or 'smoke', got {self.experiment.kind!r}"
            )

        # A smoke run may use placeholder values for OPEN decisions - that is the point
        # of the kind, and it lets a plumbing test run before anything is calibrated.
        #
        # FedDiff is the exception, and it has to be. Its thresholds are not values that
        # merely affect the science; the code cannot execute without them. A smoke sweep
        # skipped this check and FedDiff crashed with
        # "'<' not supported between instances of 'float' and 'NoneType'" - a confusing
        # way to be told a decision was unmade. Check it whatever the kind.
        if self.experiment.kind == "research" or self.aggregation.method == "feddiff":
            missing = self._unset_decisions()
            if missing:
                lines = "\n".join(f"  - {path:<32} {ref}" for path, ref in missing)
                raise UnmadeDecisionError(
                    "This config leaves decisions unmade. FedDiff will not run until the\n"
                    "researcher has chosen them - see DECISIONS.md for referenced options.\n\n"
                    f"{lines}\n\n"
                    "Do not add defaults to silence this. Set them in the YAML, or run a\n"
                    "config with experiment.kind: smoke for plumbing tests."
                )

        self._check_coherence()

    def _unset_decisions(self) -> list[tuple[str, str]]:
        """Return (dotted.path, DECISIONS.md id) for every unset OPEN field."""
        checks: list[tuple[str, Any, str]] = [
            ("data.dataset", self.data.dataset, "D-005"),
            ("partition.alpha", self.partition.alpha, "O-004"),
            ("populations.p1_benign", self.populations.p1_benign, "O-005"),
            ("populations.p2_noisy", self.populations.p2_noisy, "O-005"),
            ("populations.p3_attacker", self.populations.p3_attacker, "O-005"),
            ("model.arch", self.model.arch, "O-001"),
            ("model.num_classes", self.model.num_classes, "O-001"),
            ("train.optimizer", self.train.optimizer, "O-002"),
            ("train.lr", self.train.lr, "O-002"),
            ("train.momentum", self.train.momentum, "O-002"),
            ("train.weight_decay", self.train.weight_decay, "O-002"),
            ("train.batch_size", self.train.batch_size, "O-002"),
            ("train.local_epochs", self.train.local_epochs, "O-002"),
            ("federation.num_clients", self.federation.num_clients, "O-003"),
            ("federation.clients_per_round", self.federation.clients_per_round, "O-003"),
            ("federation.num_rounds", self.federation.num_rounds, "O-003"),
            ("aggregation.warmup_rounds", self.aggregation.warmup_rounds, "O-008"),
        ]
        if self.attack.enabled:
            checks += [
                ("attack.source_class", self.attack.source_class, "O-006"),
                ("attack.target_class", self.attack.target_class, "O-006"),
                ("attack.flip_rate", self.attack.flip_rate, "O-006"),
            ]
        if self.root_set.enabled:
            checks.append(("root_set.size", self.root_set.size, "O-007"))
        # The CIFAR-10N annotator set IS the natural noise level for the P2
        # population, so it is a substantive choice, not a detail. CIFAR-100N has
        # only one set, so it does not apply there.
        if self.data.dataset == "cifar10" and (self.populations.p2_noisy or 0) > 0:
            checks.append(("data.cifar_n_variant", self.data.cifar_n_variant, "O-010"))
        # D-058. cifar100coarse has exactly one annotator set, "coarse", but naming it is
        # still required: a run that silently fell back to a default would be reporting a
        # noise level nobody chose, which is the same failure O-010 exists to prevent.
        if self.data.dataset == "cifar100coarse" and (self.populations.p2_noisy or 0) > 0:
            checks.append(("data.cifar_n_variant", self.data.cifar_n_variant, "O-010"))
        if self.aggregation.method == "feddiff":
            # Formulation 4. Every threshold must be calibrated from the Phase 5
            # separation report - a value nobody chose must never reach a result.
            agg = self.aggregation
            checks += [
                ("aggregation.p2_weight", agg.p2_weight, "O-011"),
                ("aggregation.ambiguous_weight", agg.ambiguous_weight, "O-011"),
                ("aggregation.suspect_class_weight", agg.suspect_class_weight, "O-011"),
                ("aggregation.damage_floor", agg.damage_floor, "O-012"),
                ("aggregation.conc_lo", agg.conc_lo, "O-012"),
                ("aggregation.conc_hi", agg.conc_hi, "O-012"),
                ("aggregation.sym_lo", agg.sym_lo, "O-012"),
                ("aggregation.sym_hi", agg.sym_hi, "O-012"),
                ("aggregation.tcs_lo", agg.tcs_lo, "O-012"),
                ("aggregation.tcs_hi", agg.tcs_hi, "O-012"),
            ]
            # D-033: a FlipDiffer measure needs its band ONLY once it is allowed to vote.
            # Measuring is free and always on; deciding requires a calibrated threshold.
            for signal, fields in (
                ("wrong_confidence", ("wrong_conf_lo", "wrong_conf_hi")),
                ("entropy", ("entropy_lo", "entropy_hi")),
                ("wrong_entropy", ("wrong_entropy_lo", "wrong_entropy_hi")),
                ("stability", ("stability_lo", "stability_hi")),
                ("knn", ("knn_lo", "knn_hi")),
                ("shared_damage", ("shared_damage_lo", "shared_damage_hi")),
                ("cluster_margin", ("cluster_margin_lo", "cluster_margin_hi")),
                ("anchor", ("anchor_lo", "anchor_hi")),
            ):
                if signal in agg.enabled_signals:
                    checks += [
                        (f"aggregation.{f}", getattr(agg, f), "O-013") for f in fields
                    ]

        return [(path, ref) for path, value, ref in checks if value is None]

    def _check_coherence(self) -> None:
        p = self.populations
        fractions = [p.p1_benign, p.p2_noisy, p.p3_attacker]
        if all(f is not None for f in fractions):
            total = sum(fractions)  # type: ignore[arg-type]
            if abs(total - 1.0) > 1e-6:
                raise ValueError(
                    f"populations must sum to 1.0, got {total:.6f} "
                    f"(p1={p.p1_benign}, p2={p.p2_noisy}, p3={p.p3_attacker})"
                )

        fed = self.federation
        if fed.num_clients is not None and fed.clients_per_round is not None:
            if fed.clients_per_round > fed.num_clients:
                raise ValueError(
                    f"federation.clients_per_round ({fed.clients_per_round}) exceeds "
                    f"num_clients ({fed.num_clients})"
                )

        if self.attack.enabled and self.attack.source_class == self.attack.target_class:
            if self.attack.source_class is not None:
                raise ValueError(
                    "attack.source_class and attack.target_class must differ "
                    f"(both are {self.attack.source_class})"
                )

        if self.model.num_classes is not None:
            for name in ("source_class", "target_class"):
                value = getattr(self.attack, name)
                if value is not None and not (0 <= value < self.model.num_classes):
                    raise ValueError(
                        f"attack.{name}={value} is outside [0, {self.model.num_classes})"
                    )

        # D-045. Validate multi-pair flipping hard, because a malformed pair list would
        # otherwise surface as a silently weaker attack 2.5 GPU-hours later.
        if self.attack.enabled and self.attack.pairs is not None:
            pairs = self.attack.pairs
            if not isinstance(pairs, (list, tuple)) or len(pairs) == 0:
                raise ValueError("attack.pairs must be a non-empty list of [source, target]")
            seen_sources: set[int] = set()
            for pair in pairs:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(
                        f"attack.pairs entries must be [source, target], got {pair!r}"
                    )
                source, target = int(pair[0]), int(pair[1])
                if source == target:
                    raise ValueError(f"attack.pairs entry {pair!r} has source == target")
                if self.model.num_classes is not None:
                    for value in (source, target):
                        if not (0 <= value < self.model.num_classes):
                            raise ValueError(
                                f"attack.pairs class {value} is outside "
                                f"[0, {self.model.num_classes})"
                            )
                if source in seen_sources:
                    # Two pairs sharing a source class would make the per-pair
                    # source-class recall ambiguous: one pair's damage would be scored
                    # against the other's. Disallowed rather than silently reported wrong.
                    raise ValueError(
                        f"attack.pairs reuses source class {source}; each pair needs its "
                        "own source class for per-pair metrics to be well defined"
                    )
                seen_sources.add(source)

        if self.dump.full_update:
            # Not an error — but it must be a conscious choice, so it is stamped
            # into the manifest by feddiff.run and surfaced in the console.
            pass

        agg = self.aggregation
        for name in ("conc", "sym", "tcs", "wrong_conf", "entropy",
                     "wrong_entropy", "stability", "knn",
                     "shared_damage", "cluster_margin", "anchor"):
            lo = getattr(agg, f"{name}_lo")
            hi = getattr(agg, f"{name}_hi")
            if lo is not None and hi is not None and lo > hi:
                raise ValueError(
                    f"aggregation.{name}_lo ({lo}) must be <= {name}_hi ({hi}); "
                    f"an inverted band makes the ambiguous class unreachable"
                )
        valid_signals = {
            "concentration", "symmetry", "tcs",          # Formulations 2, 3, 5
            "wrong_confidence", "entropy", "wrong_entropy",   # FlipDiffer method 1
            "stability", "knn",                               # FlipDiffer methods 2, 3
            "shared_damage",                                  # D-037, cross-client
            "cluster_margin",                                 # D-040, output-layer gradient
            "anchor",                                         # D-041, anchored damage
        }
        # D-042. An exclusion authority that is not enabled would silently fall through
        # to the flat vote — the method would run, produce numbers, and be a different
        # method than the config says. Refuse it instead.
        if agg.exclusion_signal is not None:
            if agg.exclusion_signal not in valid_signals:
                raise ValueError(
                    f"aggregation.exclusion_signal={agg.exclusion_signal!r} is not a "
                    f"signal; valid: {sorted(valid_signals)}"
                )
            if agg.exclusion_signal not in agg.enabled_signals:
                raise ValueError(
                    f"aggregation.exclusion_signal={agg.exclusion_signal!r} is not in "
                    f"enabled_signals {sorted(agg.enabled_signals)}; it cannot decide "
                    "exclusion without a vote, and leaving it out would silently fall "
                    "back to the flat vote"
                )

        unknown = set(agg.enabled_signals) - valid_signals
        if unknown:
            raise ValueError(
                f"aggregation.enabled_signals has unknown entries {sorted(unknown)}; "
                f"valid: {sorted(valid_signals)}"
            )
        if self.signals.knn_distance not in ("euclidean", "cosine"):
            raise ValueError(
                f"signals.knn_distance must be 'euclidean' or 'cosine', "
                f"got {self.signals.knn_distance!r}"
            )
        if agg.min_votes < 1:
            raise ValueError(f"aggregation.min_votes must be >= 1, got {agg.min_votes}")

        norms = {"groupnorm", "batchnorm"}
        if self.model.norm_layer not in norms:
            raise ValueError(
                f"model.norm_layer must be one of {sorted(norms)}, "
                f"got {self.model.norm_layer!r}"
            )

        archs = {"resnet18", "resnet34", "simple_cnn"}
        if self.model.arch is not None and self.model.arch not in archs:
            raise ValueError(
                f"model.arch must be one of {sorted(archs)}, got {self.model.arch!r}"
            )

        optimizers = {"sgd", "adam"}
        if self.train.optimizer is not None and self.train.optimizer not in optimizers:
            raise ValueError(
                f"train.optimizer must be one of {sorted(optimizers)}, "
                f"got {self.train.optimizer!r}"
            )

        rules = {"band", "gap"}
        if self.aggregation.exclusion_rule not in rules:
            raise ValueError(
                f"aggregation.exclusion_rule must be one of {sorted(rules)}, "
                f"got {self.aggregation.exclusion_rule!r}"
            )

        # D-051. Fail at config load, not at round 1 on a GPU. An unknown value here
        # would otherwise fall through to the concat branch and silently produce the
        # two-class signal under a name that claims otherwise.
        if self.aggregation.gap_hold < 0:
            raise ValueError(
                f"aggregation.gap_hold must be >= 0, got {self.aggregation.gap_hold}"
            )

        picks = {"largest", "lowest"}
        if self.aggregation.gap_pick not in picks:
            raise ValueError(
                f"aggregation.gap_pick must be one of {sorted(picks)}, "
                f"got {self.aggregation.gap_pick!r}"
            )
        if (self.aggregation.gap_gate is not None
                and self.aggregation.gap_gate < self.aggregation.gap_min):
            raise ValueError(
                f"aggregation.gap_gate ({self.aggregation.gap_gate}) below gap_min "
                f"({self.aggregation.gap_min}) has no effect: the gate is the stricter "
                f"test by construction. Raise the gate or lower gap_min."
            )

        aggregates = {"concat", "max", "qmax", "multi", "pairs"}
        if self.aggregation.margin_aggregate not in aggregates:
            raise ValueError(
                f"aggregation.margin_aggregate must be one of {sorted(aggregates)}, "
                f"got {self.aggregation.margin_aggregate!r}"
            )
        if self.aggregation.margin_classes < 1:
            raise ValueError(
                f"aggregation.margin_classes must be >= 1, "
                f"got {self.aggregation.margin_classes}"
            )
        if (self.aggregation.margin_aggregate == "concat"
                and self.aggregation.margin_classes != 2):
            raise ValueError(
                "aggregation.margin_classes != 2 has no effect under "
                "margin_aggregate='concat': widening the concatenation does not separate "
                "attackers who move DIFFERENT rows, because a single k=2 split has no "
                "way to express more than two groups. Use 'qmax' (per-class, weighted by "
                "split quality) or 'multi' (k chosen by silhouette)."
            )
        if self.aggregation.margin_max_k < 2:
            raise ValueError(
                f"aggregation.margin_max_k must be >= 2, "
                f"got {self.aggregation.margin_max_k}"
            )

        backends = {"csv", "wandb", "both"}
        if self.logging.backend not in backends:
            raise ValueError(
                f"logging.backend must be one of {sorted(backends)}, "
                f"got {self.logging.backend!r}"
            )

        modes = {"online", "offline", "disabled"}
        if self.logging.wandb_mode not in modes:
            raise ValueError(
                f"logging.wandb_mode must be one of {sorted(modes)}, "
                f"got {self.logging.wandb_mode!r}"
            )

        # D-058. The valid annotator sets depend on the dataset: CIFAR-10N ships five,
        # CIFAR-100N one per label granularity. Validating every dataset against the
        # CIFAR-10N list rejected 'coarse' outright, which is how this was found.
        # The table lives in cifar_n.py and is imported rather than copied, so a variant
        # added there cannot be silently rejected here.
        if self.data.cifar_n_variant is not None:
            from feddiff.data.cifar_n import CifarNError, variant_table

            try:
                variants = set(variant_table(self.data.dataset or "cifar10"))
            except CifarNError:
                variants = set()
            if variants and self.data.cifar_n_variant not in variants:
                raise ValueError(
                    f"data.cifar_n_variant must be one of {sorted(variants)} for "
                    f"dataset {self.data.dataset!r}, got {self.data.cifar_n_variant!r}"
                )


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


_SECTIONS: dict[str, type] = {
    "experiment": ExperimentCfg,
    "data": DataCfg,
    "partition": PartitionCfg,
    "populations": PopulationCfg,
    "attack": AttackCfg,
    "model": ModelCfg,
    "train": TrainCfg,
    "federation": FederationCfg,
    "root_set": RootSetCfg,
    "signals": SignalsCfg,
    "aggregation": AggregationCfg,
    "dump": DumpCfg,
    "simulation": SimulationCfg,
    "logging": LoggingCfg,
}


def _build_section(name: str, cls: type, raw: dict[str, Any]) -> Any:
    payload = raw.get(name) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"config section '{name}' must be a mapping, got {type(payload).__name__}")
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(payload) - known
    if unknown:
        raise ValueError(
            f"unknown key(s) in section '{name}': {sorted(unknown)}. "
            f"Valid keys: {sorted(known)}"
        )
    return cls(**payload)


def load_config(path: str | Path) -> Config:
    """Load a YAML config. Does not validate — call `Config.validate()` yourself."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")

    top_level = {"seed", "device", *_SECTIONS}
    unknown = set(raw) - top_level
    if unknown:
        raise ValueError(
            f"unknown top-level key(s) in {path}: {sorted(unknown)}. "
            f"Valid keys: {sorted(top_level)}"
        )

    sections = {name: _build_section(name, cls, raw) for name, cls in _SECTIONS.items()}
    return Config(
        seed=raw.get("seed", 0),
        device=raw.get("device", "cuda"),
        **sections,
    )


def format_config(cfg: Config) -> str:
    """Human-readable dump of a resolved config, for the console and the manifest."""
    return yaml.safe_dump(cfg.to_dict(), sort_keys=False, default_flow_style=False)
