# 2026-11-16 → 11-27 — the run-up to submission

Running log for the final experiment window. Same purpose as `27Oct.md`: every change says
what it was, why, how it was checked, and how to undo it, so a bad result can be traced to
a cause rather than guessed at.

**Submission target: 2026-12-01. Experiments freeze 11-27. 11-28 to 11-30 is writing only.**

Update this file as runs finish — the results tables below have empty rows on purpose.

---

## Where the week started

| | goal | best live number | met |
|---|---|---|---|
| P2 excluded | < 2 % | 0.2 % (`_d038`) | yes |
| P3 caught | ≥ 98 % | 66.8 % (`_d038`) | no |
| P1 excluded | < 2 % | 39.0 % (`_d038`) | no |

One of three, unchanged since late October.

---

## The failure that shaped this week — D-041

`anchor` (anchored damage) measured **P3-vs-P1 0.997** offline and was shipped as the
exclusion authority. Live, on `20261112-174131_feddiff_d041`, it produced:

```
P2 excl 10.0 %   P1 excl 30.0 %   P3 caught 0.0 %
```

**Zero attackers caught**, while excluding ~16 clients a round. Diagnosis from the logs:

```
anchor_class picked: {3: 21}        the attack's TARGET, not its source (5)
p3_attacker mean -0.931             attackers score LOWEST
anchored dmg [D41]  REVERSED, separates at 0.896
```

**Cause.** The signal measures damage *relative to the global model*. It was calibrated on
`_d038`, where the previous defense was catching 66.8 % of attackers and the global model
stayed comparatively clean. With the new band live the attackers were never excluded, the
global model learned the flip itself, and the class estimator — which compares every client
against that global model — selected class 3 in all 21 scored rounds.

**The general lesson, and it belongs in the paper's limitations.** Any detector whose
reference is the global model degrades exactly when it is most needed: a successful attack
corrupts the thing it is measured against. This is a real negative result, not a bug to
delete.

**The methodology lesson.** Measuring a signal offline before implementing it was right.
Measuring it on a run from a *regime the change itself would destroy* was not. Bands are
now calibrated from the signal as a run **logged** it (`plot_operating.py --from-log`),
never from an offline recomputation.

`anchor` stays in the tree, computed and logged every round, not enabled. The log is the
evidence for the limitation.

---

## What replaced it — D-042

`cluster_margin` (D-040), implemented in October and inert ever since, measured on the same
d041 run that broke the anchor:

```
cluster margin [D40]   P3vP2 1.000   P3vP1 0.988   STRONG
```

Measured **live, with a fully poisoned global model, no oracle**. It reads the raw
output-layer gradients clients send, compared against each other — and clients keep sending
the same updates whether or not the server down-weights them, so its reference cannot be
corrupted by its own success. That is the structural difference from the anchor.

Operating points, calibrated from the logged values:

| band | P3 caught | P1 excluded | P2 excluded |
|---|---|---|---|
| 0.1368 (point A) | 98.4 % | 11.6 % | 0.0 % |
| **0.4364 (point B)** | 83.9 % | **1.9 %** | 0.0 % |
| LFighter (single point) | 97.4 % | 10.7 % | 0.0 % |

**Point A is a tie with LFighter, not a win** — same channel, same clustering, scored
continuously instead of binarised. **Point B is the asset**: 1.9 % false exclusion, 5.6×
below LFighter, at an operating point a binary rule cannot reach at any setting.

Say plainly in the paper that this is LFighter's channel. The contribution is the decision
over it, which is what C3 below isolates.

---

## Commits this week

| sha | what | undo |
|---|---|---|
| `a483030` | `scripts/offline_signals.py` — measure candidates from data already on disk | `rm` the file |
| `02d5cf8` | anchor estimators that survive a decoy class; per-round normalisation | `git revert` |
| `3018b9a` | `source_to_target` + level-corrected damage as candidates; measured operating points | `git revert` |
| `9ccb4b8` | `scripts/plot_operating.py` — scorecard and trade-off figures | `rm` the file |
| `bc2486f` | **D-041** anchored damage decides exclusion, two-stage routing | `git revert` |
| `13a5fe2` | fix two tests that stopped exercising the decision gate | keep — see below |
| `0d49180` | `--from-log`: calibrate from what the run logged, not a recomputation | `git revert` |
| `b732714` | **D-042** `exclusion_signal` names the authority; `cluster_margin` takes it | `git revert` |

**Fastest rollback, no git at all** — reverts to the known 39.0 / 0.2 / 66.8 behaviour while
leaving every signal logged:

```
--set aggregation.enabled_signals='[entropy,wrong_entropy]' --set aggregation.exclusion_signal=null
```

### Note on `13a5fe2`

Two tests had been asserting nothing since October. Both checked "the gate refuses an
incomplete config" **by pointing at `configs/cifar10n_feddiff.yaml`**, which was incomplete
when they were written and was filled in by D-036. The CLI one had stopped refusing and
started *training* — it ran a real federation for its full 120-second timeout on every
`pytest` invocation and left a results directory behind. Suite time went 144.99 s → 6.31 s
after the fix. Both now build the incomplete config themselves, and a third test asserts the
shipped config *is* complete, so the pair cannot both go green on a config broken for an
unrelated reason.

---

## C3 — the experiment the paper rests on

**Claim:** the contribution is the decision structure, not the signal.

This has to be isolated, because `cluster_margin` reads LFighter's channel. Without it the
paper reads as "we reimplemented LFighter with a threshold".

```
blocks -> cluster_margin_i                    evidence: IDENTICAL in both arms
                    |
      +-------------+-------------+
      |                           |
   TERNARY                      BINARY (flat vote)
   margin >= hi -> ADVERSARIAL   {margin, entropy, wrong_entropy}, min_votes 2
   else entropy decides          -> ADVERSARIAL / NOISY / AMBIGUOUS
        CLEAN or NOISY
      |                           |
   w = 0 / 1 / 1                w = 0 / 1 / 0.5
```

Same seed, same band, same evidence. **One config field differs.**

**What it should show.** Under the flat vote, entropy votes ADVERSARIAL on the average
benign client (decisiveness 0.566 against a 0.534 band) while the margin votes NATURAL;
neither reaches `min_votes`, so the client lands in AMBIGUOUS at half weight, or is excluded
outright where entropy and wrong-entropy agree. Under routing the margin decides alone and
that client is CLEAN at full weight. The predicted gap is most of the P1 false exclusion.

**Second version of the same argument, free:** LFighter *is* the binary rule on this
evidence, already measured at 10.7 % P1. One controlled ablation, one published comparator.

---

## Run schedule

| # | date | run | GPU | feeds | status |
|---|---|---|---|---|---|
| ② | — | no-attack control | | band calibration, "inert when clean" | |
| ③B | 11-16 | ternary, point B (`cluster_margin_hi 0.4364`) | 0 | headline row | |
| ③A | 11-16 | ternary, point A (`cluster_margin_hi 0.1368`) | 1 | detection-end row | |
| ④B | 11-17 | flat vote, point B (`exclusion_signal=null`) | 0 | **C3** | |
| ④A | 11-17 | flat vote, point A | 1 | **C3** | |
| ⑥ | 11-18 | `p2_weight: 0.0` | 0 | continuous weight ablation | |
| ⑤ | 11-19/20 | attacker ratio 5 / 10 / 15 % (20 % = ③) | 0+1 | robustness | |
| — | 11-21 | buffer for reruns | | | |
| — | 11-22/24 | figures, tables, manuscript numbers | none | | |
| — | 11-25/27 | buffer, fidelity checks, **freeze 11-27** | none | | |

Nine runs, ~22 GPU-hours, ~11 h wall clock on two cards. Five days of slack.

### Results

| run | directory | P2 excl | P1 excl | P3 caught | excl/rd | P2 share |
|---|---|---|---|---|---|---|
| ② no-attack control | `20261115-161112_cm_control` | 0.0 % | 0.0 % | 0.0 % | 0.0 | 0.89 |
| ③A ternary, point A | `20261115-172410_cm_pointA` | | | | | |
| **③B ternary, point B** | `20261115-182226_cm_pointB` | **0.0 %** | **0.1 %** | 71.8 % | 14.4 | 0.89 |
| ④B flat vote, point B | | | | | | |
| ④A flat vote, point A | | | | | | |
| ⑥ `p2_weight: 0.0` | | | | | | |

`20261116-081534_cm_pointB` is a **duplicate**, launched by accident after the first had
already finished. Killed; ignore it.

**③B meets two of the three goals live.** P1 at 0.1 % is ~100× below LFighter's 10.7 %,
and with 14.4 exclusions a round against 20 attackers at 71.8 % recall, essentially every
exclusion is a true attacker — precision ≈ 99.7 %.

### The control's exclusion table was a vacuous check

`cm_control` runs `method: fedavg`, which excludes nobody by construction, so its exclusion
table reads 0/0/0 whatever any signal says. The question it was meant to answer — does
`cluster_margin` invent attackers on a clean federation — needs the **logged margins**:

```
band 0.1368 ->  34.11 % of a CLEAN federation flagged
band 0.4364 ->   4.47 %
margin  p50 -0.051   p95 0.427   p99 0.520   max 0.599
```

**Point A is dead**: a third of an honest federation excluded with no attacker present.
Note the clean false-positive rate is *higher* than the attacked run's P1 exclusion — with
real attackers present they fill the suspicious cluster and push honest clients to the
benign side; remove them and honest clients fill it instead.

### Joint calibration — the band must satisfy both runs

| band | clean FP | P1 excl | P2 excl | P3 caught |
|---|---|---|---|---|
| 0.2000 | 27.97 % | 7.26 % | 0.00 % | 95.48 % |
| 0.2500 | 23.39 % | 4.60 % | 0.00 % | 94.52 % |
| 0.3000 | 16.94 % | 2.82 % | 0.00 % | 92.10 % |
| 0.3500 | 10.42 % | 1.21 % | 0.00 % | 87.58 % |
| 0.4000 | 5.42 % | 0.24 % | 0.00 % | 81.45 % |
| 0.4364 | 3.71 % | 0.08 % | 0.00 % | 71.77 % |
| 0.4700 | 2.06 % | 0.08 % | 0.00 % | 63.71 % |
| 0.5000 | 1.16 % | 0.08 % | 0.00 % | 55.16 % |

**P2 is 0.00 % at every band.** P1 is inside budget almost everywhere. Neither is the
constraint — **clean false alarms and detection move together**, and a single-round
threshold cannot separate them. P3 never reaches 98 %.

### The P2 share correction — a claim that had to change

P2 share is **0.89**, not the 2.00 reported in October. Identical to undefended FedAvg.

The 2.00 was partly an artifact of FedDiff excluding 39 % of P1 clients: remove most of
the benign population and the surviving noisy clients look relatively over-weighted. With
P1 exclusion at 0.1 % the ratio returns to its natural value.

**This is better for the paper.** The claim becomes *"FedDiff leaves honest-but-noisy
clients at their natural weight — 0.89, identical to undefended FedAvg — while FedNoRo
reduces them to 0.05."* Still 18×, and it now says the right thing: FedDiff does not
privilege noisy clients, it declines to punish them. Found here rather than at review.

### Next lever — consistency, not level

`scripts/trailing_sweep.py` (`5104225`) tests whether averaging the margin over a window
separates what a single-round band cannot. The hypothesis: an attacker is in the
suspicious cluster nearly every round, while honest clients land there occasionally and
scattered across different clients, so a trailing mean annihilates the latter.

Verified on a fixture built so the hypothesis holds: K=1 no feasible band, K=10 gives
clean FP 0.00 % / P1 0.00 % / P2 0.00 % / P3 100 %. **That proves the script measures the
effect, not that the effect exists in this data.**

### It does exist — D-043, the largest single improvement of the project

Measured, holding clean FP, P1 and P2 all at or under 2 %:

| K | best band | P3 caught |
|---|---|---|
| 1 | 0.4717 | 62.74 % |
| 3 | 0.3632 | 90.48 % |
| **5** | **0.3386** | **94.84 %**  (clean FP 0.58 %, P1 0.56 %, P2 0.00 %) |
| 10 | 0.3227 | 94.84 % |
| 20 | 0.3113 | 93.87 % |

**+32 points of detection at an unchanged false-alarm cap.** Shipped as K=5 / band 0.3386.

**98 % is out of reach and the table says why.** K=20 band 0.1033 reaches 97.58 % but at
11.13 % P1; K=5 band -0.0305 reaches 98.23 % but at 50.45 % clean false alarms. A small
subset of benign clients is *persistently* elevated, so averaging cannot remove them. That
is the floor.

Against LFighter's single operating point (P1 10.7 %, P3 97.4 %): **19x lower false
exclusion for 2.6 points of detection.**

### 11-17 01:35 — C3 PROVEN, and the shipped configuration

`20261116-135711_cm_k5` (ternary) against `20261116-111737_cm_k5_flatvote` (flat vote).
**Identical signal, band, window and seed; one config field apart.**

| | P2 excl | P1 excl | P3 caught | excl/rd | P2 share | src->tgt | test acc |
|---|---|---|---|---|---|---|---|
| no-attack control | — | — | — | 0.0 | 0.89 | 0.126 | 0.549 |
| LFighter | 0.0 % | 10.7 % | 97.4 % | — | 1.12 | 0.123 | 0.518 |
| **FedDiff K=5 ternary** | **0.0 %** | **0.3 %** | **91.8 %** | 18.5 | 0.89 | **0.215** | **0.5445** |
| FedDiff, flat vote | 0.2 % | 39.6 % | 75.8 % | 31.1 | 1.88 | 0.266 | 0.5407 |
| FedDiff, Oct (`_d038`) | 0.2 % | 39.0 % | 66.8 % | — | 2.00 | — | 0.541 |
| FedAvg | 0.0 % | 0.0 % | 0.0 % | 0.0 | 0.89 | 0.683 | 0.529 |

**The ternary rule wins on every axis**: P1 false exclusion 132x lower AND 16 points more
detection, while rejecting 18.5 clients a round instead of 31.1. Precision 18.36/18.5 =
**99.2 %** — essentially every exclusion is an attacker.

(Numbers above are the complete 50-round figures. A mid-run read at ~round 45 showed
0.4 % / 92.2 %; the finished run is the one to cite.)

**Accuracy is the number to lead with.** FedDiff reaches 0.5445 against a no-attack ceiling
of 0.549 — **99.2 % of it**. LFighter reaches 94.4 %. Discarding 10.7 % of benign clients
costs it 2.6 accuracy points, which is precisely the cost this paper exists to measure.

Attack suppression: 0.683 -> 0.215 against a 0.126 floor, i.e. **84 % of the attack removed**.
LFighter removes essentially all of it. The trade is explicit: LFighter buys 0.09 lower
attack rate with 2.6 accuracy points and 10.3 % of the benign population.

### 98 % detection is reachable, at LFighter's price

| K | band | clean FP | P1 excl | P3 caught |
|---|---|---|---|---|
| 5 | 0.3386 | 0.58 % | 0.56 % | 94.84 %  <- shipped |
| 10 | 0.2005 | 0.97 % | 8.15 % | 95.97 % |
| 20 | 0.1033 | 1.10 % | 11.13 % | 97.58 % |
| 20 | 0.0487 | 8.13 % | 11.37 % | 98.23 % |
| 5 | -0.0305 | 50.45 % | 11.61 % | 98.23 % |

Crossing 98 % costs 8.1 % or 50.5 % false alarms on a federation containing no attacker.
**The honest ceiling is ~97.6 % detection at ~11 % benign false exclusion** — almost exactly
LFighter's operating point. So FedDiff's curve passes THROUGH LFighter's point and extends
below it. Claim that, not dominance.

**Framing correction.** LFighter is not what the paper is about: it gets P2 = 0.0 % by
accident, because natural noise is invisible in the two-row subspace it projects onto. The
claim targets the noise-aware methods — FedNoRo 57.3 % P2 excluded at 0.05 share, FedCorr
31.2 %. LFighter matters only because it beats us on detection and because `cluster_margin`
reads its channel, both of which must be named before a reviewer names them.

### ③A, for the record

| run | P2 excl | P1 excl | P3 caught | excl/rd | P2 share |
|---|---|---|---|---|---|
| ③A `20261115-172410_cm_pointA` | 0.0 % | 8.1 % | 95.3 % | 22.3 | 0.95 |

Detection is good but the band costs 34.11 % false positives on a clean federation.
**Point A is dead**, and ④A — the flat-vote comparison at that band — is cancelled.

### Read from W&B on 11-16 while making the paper figures

Final-round (50) test accuracy and source→target rate, now in the paper's main table:

| run | test acc | src→tgt |
|---|---|---|
| no-attack control | 0.549 | 0.126 |
| FedAvg | 0.529 | 0.683 |
| LFighter | 0.518 | **0.123** |
| ③B `cm_pointB` (K=1, 0.4364) | 0.535 | **0.475** |
| ③A `cm_pointA` (K=1, 0.1368) | 0.544 | 0.147 |
| D-041 anchor run | 0.515 | 0.776 |

1. **③B protects honest clients but does not stop the attack.** 71.8 % detection leaves
   src→tgt at 0.475, against LFighter's 0.123. The 28 % of attacker-rounds that escape are
   enough. So the paper cannot lead with ③B; the **K=5 run's src→tgt** is now the number
   the attack-suppression claim depends on.
2. **`cm_k5` (W&B `uzc9anea`) finished with zero history rows.** Nothing logged, so it
   must be rerun. Check its stdout on the server for why.
3. **`cm_k5_flatvote` (④, W&B `3fi7914n`) at round 38: P1 excl 35 %, P2 0 %, P3 80 %,
   P2 share 1.99, src→tgt 0.145.** The predicted C3 result. Its routed counterpart is
   the K=5 run, so the like-for-like table also waits on the `cm_k5` rerun.

---

## What is already banked, whatever happens next

These are measured, live, and do not depend on anything from this week:

1. **C1 — noise-aware FL discards honest-noisy clients; FedDiff does not.** FedNoRo
   excludes 57.3 % of P2 and gives survivors **0.05** relative share; FedDiff excludes
   0.2 % and gives **2.00**. A 40× difference against the method designed for this exact
   setting. FedCorr at 31.2 % is the second data point.
2. **C2 — exclusion is load-bearing.** Retain-and-mask reached src→tgt 0.730, *worse* than
   the undefended 0.683. Kills the obvious reviewer objection.
3. **The ten-baseline comparison table**, with P2 exclusion for every method — which no
   prior paper reports, because no prior benchmark has an honest-noisy population.

C1 and C2 are a complete paper. C3 makes it a strong one.

---

## Open risks

- **The target may be unreachable.** P1 < 2 % *and* P3 ≥ 98 % together needs d′ ≈ 4.11.
  `cluster_margin` at 0.988 is d′ 3.19 — LFighter territory. Plan the paper around the
  trade-off curve, not a single dominating point.
- **Never convert an AUC to an operating point by hand.** At AUC 0.997 the equal-variance
  normal estimate predicted 3.0 % P1 and the measured value was 9.9 %. Wrong by 3×, in the
  optimistic direction. Sweep, never extrapolate.
- **`cluster_margin` invents attackers on a clean federation.** k-means always returns two
  clusters; synthetic showed 0.804 P2-vs-P1 with no attacker present. **LFighter shares this
  flaw.** The no-attack control (②) is mandatory before publication, and the band must clear
  what the control produces.
- **Measured at ρ = 1.0 only.** `most_moved_classes` assumes one dominant flip pair. Untested
  at partial flip rates or multiple pairs.
- **D-034 baseline fidelity.** Nothing has been diffed against official code. The "reject the
  minority cluster" rule in `lfighter_weights` is our inference, not LFighter's paper.
- **Commit trailers.** 28 commits across the three repos carry a tooling co-author line.
  Strip before any public push.

---

## Next

Push `b732714`, pull, `pytest tests/ -q` (expect 315), then launch ③A and ③B in parallel.
④ on 11-17 is the same two commands with `--set aggregation.exclusion_signal=null` appended
— that one flag is the whole of C3.

---

# 18 Nov — D-034 closed: LFighter was wrong in three places

## What happened

Read `github.com/najeebjebreel/LFighter`, `src/aggregation.py`, class `LFD`. Our
reimplementation deviated on three steps. See **D-044** for the full table. The one that
matters:

- **Official:** reject the cluster with the lower `(n_c/m) * (1 - mean_i min_j cos)`.
- **Ours:** reject the minority outright; cohesion only on an exact size tie, which with
  ~100 clients essentially never fires.

The official score collapses to `n_c/m` whenever every within-cluster cosine is positive,
because `cosine_similarity(g) - np.eye(n)` leaves a zero on the diagonal that `np.min`
includes. **Our rule was the degenerate case of theirs** — which is exactly why it produced
plausible numbers for two months without anyone noticing.

Also corrected: the bias column was inside the clustering features (official uses weight
rows only), and the class ranking was an L1 sum rather than L2-norm-plus-bias.

**HDBSCAN worry is dead.** The file imports it; FLAME uses it; `LFD` does not. LFighter is
k-means only, as we had it. Retire that risk note.

## Status of every LFighter number

**Unverified.** All of them were produced by the old rule. `scripts/lfighter_fidelity.py`
replays both rules over dumped `output_blocks.npz` and reports the per-client-round
disagreement rate. On synthetic data the two rules agreed on 0 of 2000 decisions, which is
the expected degenerate case — but synthetic is not evidence about real partitions.

**Nothing LFighter goes in the paper until that script has been run on the real dumps.**

## The detection gap is not binary-vs-ternary

Recorded because the wrong reading of it would send us down a useless path. LFighter catches
98.9 % at α = 1.0, FedDiff 92.0 %. That is **not** a binary decision outperforming a ternary
one. LFighter never compares a number to a constant: it clusters each round and rejects
relative to that round's own geometry, so its operating point cannot drift. FedDiff collapses
the same geometry to `cluster_margin` and compares it to **0.3386, a constant fitted to one
partition at α = 0.5**.

Evidence it is scale and not separation: `robust_band.py` measured detection falling
87 % → 56 % across 0.19 of band, and within any single seed the populations separate cleanly
(seed 2 reaches 97.4 %). A collapsing separation does not look like that.

So the candidate fix keeps the ternary profiler and replaces the band with a **dimensionless**
authority — the fraction of the last K rounds a client spent in the rejected cluster.
Section 2 of `lfighter_fidelity.py` sweeps it on existing dumps at zero GPU cost.

`persistence_sweep.py` tested this shape before and failed, but it used `margin > 0` as the
assignment — which encodes the *old* minority rule — and it demanded worst-case P1 under 2 %,
a cap `robust_band.py` has since shown no thresholding of this channel can reach.

## Deliberately not changed

`cluster_margin` keeps the minority rule and the bias column. It is FedDiff's own signal
(D-040), it owes nothing to someone else's paper, and changing it would void the three
α = 1.0 runs already paid for. C3 already supplies the controlled "same evidence, different
decision" comparison: flat vote 40.0 % P1 vs ternary 6.8 % P1, seed-matched.

## Next

1. Pull, then `python -m pytest tests/ -q`.
2. `python scripts/lfighter_fidelity.py --attacked results/*a10_feddiff_s* --control results/*a10_control*`
   — zero GPU. Section 1 decides whether the LFighter runs survive; section 2 says whether a
   scale-free authority closes the detection gap.
3. Only then spend a card on `a10_lfighter_control`.

## 18 Nov, evening — the scale-free authority is REJECTED, and the band is vindicated

`scripts/lfighter_fidelity.py --section 2`, three alpha = 1.0 seeds, no control yet.

Hypothesis tested: replace the fixed `cluster_margin` band (0.3386) with a dimensionless
authority -- the fraction of the last K rounds a client spent in LFighter's rejected
cluster -- on the argument that the band's absolute scale drifts between partitions.

**Refuted.** Swept K in {1, 3, 5, 10} and fraction in 0.1..1.0, 40 operating points:

| rule | P1 mean | P1 worst | P3 worst |
|---|---|---|---|
| band 0.3386, K=5 (shipped) | **5.8 %** | **7.6 %** | 82.7 % |
| persistence K=10, f=1.00 | 11.3 % | 13.8 % | 90.9 % |
| persistence K=10, f=0.10 | 15.5 % | 17.5 % | **99.4 %** |
| LFighter, measured | 13.2 % | — | 96.6 % |

**The lowest P1-worst anywhere in the sweep is 13.80 %**, against a 5.8 % budget. Every
operating point lands on LFighter's benign-exclusion rate, because it is LFighter's
assignment. Persistence removes clients who drift into the rejected cluster occasionally;
roughly 14 % of benign clients sit there *every* round and no window touches them.

**The inversion.** The band is not a crude proxy for the cluster assignment -- it is
strictly better at retaining benign clients. A hard k-means membership must place every
boundary client on one side; a continuous margin lets a boundary client be KEPT. This is
the same "nowhere to put an ambiguous client" failure as the binary-vs-ternary result (C3),
now measured on the benign population rather than the honest-noisy one.

**Consequence for the paper.** The 92.0 % vs 98.9 % detection gap is not a defect to
engineer away. It is the price of 5.8 % vs 13.2 % benign exclusion, and this sweep is the
evidence that the price is real and that we are on the correct side of the frontier.
Detection above 99 % IS reachable (K=10, f=0.10 gives 99.44 % worst-case, beating LFighter's
own 98.9 %) -- but only at 17.5 % P1. Report the frontier, not a single point.

**No code change.** `cluster_margin` + the ternary profiler stand as designed. This sweep
becomes an ablation in the paper, defending the design choice with measurement.

Dead approaches on this channel, all measured, do not revisit: absolute band recalibration
across seeds (`robust_band.py`), per-round MAD z-score (same file, `--normalise mad`),
membership persistence on the minority rule (`persistence_sweep.py`), and now membership
persistence on the official scale-free rule (`lfighter_fidelity.py --section 2`).

**Still open tonight:** `clean FP` for the persistence rule, and the natural dog->cat floor,
both from `a10_control` once it passes round 20.

## 18 Nov, late — read the LFighter PAPER, not just its code

arXiv [2207.01982](https://arxiv.org/abs/2207.01982); published as Neural Networks 170
(2024) 111-126. Four findings, two of which correct things written earlier today.

**1. I was wrong about HDBSCAN.** This morning's note said "LFighter is k-means only, the
concern is retired", written from the code alone. The paper specifies HDBSCAN for the
EXTREME non-iid setting (Section 5.2, Procedure 3); k-means is its choice for iid and mild
non-iid. The released `LFD` implements only the k-means branch. k-means is still correct
for us -- their "Mild" benchmark is Dirichlet alpha = 1, exactly our alpha = 1.0, and
"extreme" means one class per peer -- but for the paper's reason, not mine. D-044 corrected.

**2. The released code does not implement Procedure 2.** `dns = (1/n) sum_i max_{j!=i}
theta_ij` in the paper; `cosine_similarity(g) - eye(n)` then `min(axis=1)` in the code. The
identity subtraction removes the diagonal before a MAX; before a MIN it inserts a zero the
min selects, flooring every angle at pi/2 and cancelling the density term. Measured: on a
tight cluster the released term returns exactly 1.0 (no information) where the paper's
returns 0.0007 rad. That is why Section 1 found 0 of 9300 decisions differing -- their
density term never fired once on our data.

`rule="paper"` added alongside `"official"` and `"minority"`. Report against `"official"`
(the artefact people reproduce), check against `"paper"` before claiming superiority.

**3. They DO evaluate 0 % attackers**, and Table 3 gives CIFAR10-Mild CV at 0 % as 0.14 for
both FedAvg and LFighter. So the sentence "LFighter collapses without an attack" is NOT
available to us -- they would rebut with that table. What is available, and is stronger:
all five of their metrics (TE, All-Acc, Src-Acc, ASR, CV) are MODEL-level. Client-level
false exclusion is invisible to every one of them. Our 45.9 %, and the 59.0 % the band
sweep measured on our own alpha = 1.0 control, is a cost their protocol cannot see.

**4. Two setup deviations we had not recorded.** They train 100 rounds and report the mean
of the last 10. We train 50 and report the final round. The convergence check settles it:
at round 50 FedDiff goes 0.5262 -> 0.5565 and LFighter 0.5157 -> 0.5403 over the last ten
rounds. Neither has converged. The ranking is stable (FedDiff ahead at all 11 rounds, by a
near-constant 1.1-1.6 points), so the direction is safe and the magnitudes are not.

Decision: develop at 50 rounds, re-run EVERY method in the main table at 100 before
writing; ablations and signal sweeps stay at 50 and say so. Adopt the last-10-round mean
immediately -- it is free and removes jitter of the size LFighter shows between rounds 47
and 50 (0.5371, 0.5322, 0.5405).

## Next

1. `python scripts/lfighter_fidelity.py --attacked results/*a10_lfighter_s* --section 1
   --rule-a paper --rule-b official` -- does the published algorithm beat its own release?
2. FedCorr and FedNoRo at alpha = 1.0. They are the only baselines built for label noise,
   which makes them the ones that actually threaten the P2 contribution. September results
   exist at alpha = 0.5 and have not been read.
3. Per-class weighting ablation -- listed as a contribution, never ablated.

## 19 Nov — FedDiff seeds at alpha = 1.0  (CORRECTED 00:30)

**The first version of this entry was wrong and the mistake is worth recording.** Seeds 3
and 4 were read from `exclusion_table.py` while their runs were still at rounds 31 and 32.
That script averages rounds >= 20 and prints nothing to indicate a run is unfinished, so a
12-round window produced numbers that looked exactly like a completed run. A five-seed
aggregate was computed from them. **Always check `rounds.csv` row counts before reading an
exclusion table.**

| seed | P2 excl | P1 excl | P3 caught | status |
|---|---|---|---|---|
| 0 | 0.0 % | 7.6 % | 82.7 % | complete, 50 rounds |
| 1 | 0.0 % | 7.3 % | 96.0 % | complete, 50 rounds |
| 2 | 0.0 % | 2.5 % | 97.4 % | complete, 50 rounds |
| 3 | 0.0 % | 0.0 % | 90.0 % | **PARTIAL, 31 rounds** |
| 4 | 0.0 % | 2.5 % | 99.0 % | **PARTIAL, 32 rounds** |
| mean of the three complete seeds | **0.00 %** | **5.8 % +- 2.9 %** | **92.0 % +- 8.1 %** | |

The quotable number remains the three-seed one until seeds 3 and 4 finish (~01:25). The
partial readings are suggestive, not evidence: a 12-round window early in the measured
range is not the same statistic as a 31-round one, and detection in particular tends to
move as the output-layer geometry settles.

Against LFighter on four complete seeds (P1 10.8 % +- 5.6 %, P2 0.125 %, P3 99.2 %),
FedDiff's benign retention is **2.3x better** on the three-seed comparison.

**P2 = 0.0 % on every seed, zero variance.** No error bar, no caveat. That is the
contribution.

**SEED 4 IS NOT THE RESULT**, and at 32 of 50 rounds it is not yet a measurement either.
Even complete, P1 2.5 % / P3 99.0 % would be the best of five and quoting it is exactly the
October error, when P1 0.3 % on seed 0 became 10.3 % +- 8.7 % over five seeds. The paper
reports the mean and the spread.

**The claim to re-test once seeds 3 and 4 finish**, because it would be new if it holds:
that an operating point near P1 2.5 % with P3 99.0 % is REACHABLE on this evidence channel.
Four thresholding schemes established a frontier, and the detection gap has been read as a
property of that frontier. A completed seed at that point would say the frontier is not
what blocks us from beating LFighter on both axes at once -- **partition variance is**.
Different problem, different fix, and worth separating in the write-up: the band sweep
measures where the frontier lies, the seed spread measures how far a given partition sits
from it. Provisional until the full 31-round window exists.

Seed 0 is simply a bad partition, worst on both P1 and P3 -- not a different operating
point on a trade-off curve. Across the five seeds there is no clean P1/P3 anti-correlation.

## 19 Nov — the starvation mechanism, measured: three of four tests pass, and the fourth corrects the story

`scripts/starvation.py` on `a10_lfighter_control` (alpha = 1.0, no client flips a label,
rounds 20-50, 3100 client-round decisions).

**PASS -- class lock-in.** With no attack present the defense selects
**dog (43.5 % of slots) and cat (27.4 %) -- 71 % between them**, with bird (16.1 %) and
deer (12.9 %) taking the rest. It converges on exactly the pair the real attack targets,
because those are the classes the model is most wrong about. The defense picks the attacked
pair for the same reason an attacker would.

**PASS -- data bias.** Excluded client-rounds hold 22.11 % of their samples in the selected
pair against 18.87 % for retained ones (1.17x), rank correlation **+0.438**. For contrast,
`persistent_p1.py` measured **+0.051** for FedDiff's band on the attacked runs: LFighter's
exclusions track how much data a client holds on the selected classes, FedDiff's do not.

**FAIL -- client persistence.** Gini 0.349, **0 of 100 clients never excluded**, and only
**1 of 100** excluded in 90 % or more of rounds. The hypothesis that the same data-rich
clients are rejected round after round is WRONG and is withdrawn.

**THE CORRECTED MECHANISM.** LFighter locks onto dog/cat and each round discards ~39 % of
clients, biased toward those holding the most dog/cat data. *Which* clients rotate, so no
individual is silenced -- but the two classes lose a data-biased 39 % of their learning
signal every round for fifty rounds. Weaker classes produce larger gradients, so they are
selected again next round. **The feedback loop closes through the CLASS, not through any
client. It starves the class, not the clients.** That is a cleaner claim than the original
and it is the one the data supports.

**Also measured, and sharp.** Exclusion by true profile is 39.19 % / 38.79 % / 39.84 % for
P1 / P2 / P3 -- almost perfectly uniform. LFighter does not discriminate by client TYPE at
all on a clean federation; it discriminates by WHAT DATA YOU HOLD.

**Still to do.** Run the same analysis on `a10_feddiff_control` (lands ~16:55) and on the
three corrected-code `r2_lfighter_control_s*` runs (~22:05). The FedDiff contrast on the
same partition is the figure: same data, same classes available, one defense starves the
class and the other does not.

---

## 19 Nov, afternoon — the α = 1.0 baseline table, and the operating point frozen on held-out seeds

**The band is frozen (D-046): `cluster_margin_hi = 0.3408`, `cluster_margin_window = 40`.**
Chosen on seeds 0–2, measured on seeds 3–4 with `band_holdout.py`, which takes the band as a
number and searches nothing:

```
                     P1 excl     P2 excl    P3 caught
seed 3                 0.00 %      0.00 %      90.00 %
seed 4                 2.50 %      0.00 %      99.52 %
HELD-OUT mean          1.25 %      0.00 %      94.76 %
HELD-OUT worst         2.50 %      0.00 %      90.00 %
control, no attacker   0.00 %         -           -
```

The held-out figures beat the in-sample ones (P1 4.68 %), so the band is not riding
partition-specific structure. Seed 4 hits P1 2.50 / P2 0.00 / P3 99.52 on its own — the
target point is reachable; seed 3's 90.00 % is the variance we report as the worst case.

**The baseline table at α = 1.0** (final round; `*a10_*`, 50 rounds, dog→cat ρ = 1.0, 20 %
attackers). Clean floor is `a10_control`: acc 0.5619, source recall 0.4600, dog→cat 0.2120.

| method | acc | source recall | dog→cat | verdict |
|---|---|---|---|---|
| FedAvg (undefended) | 0.5394 | 0.0020 | 0.6500 | attack succeeds |
| FLDetector | 0.5249 | 0.0000 | 0.6720 | **fails** |
| FedNoRo | 0.5521 | 0.0000 | 0.6510 | **fails** |
| FedCorr | 0.5096 | 0.0000 | 0.6190 | **fails** |
| Trimmed Mean | 0.5200 | 0.0150 | 0.6460 | **fails** |
| CONTRA | 0.5264 | 0.0340 | 0.6060 | **fails** |
| FLTrust | 0.3193 | 0.0450 | 0.4130 | **fails**, and loses 24 pts of accuracy |
| FoolsGold | 0.5331 | 0.2690 | 0.3890 | partial |
| LFighter s0–s3 | 0.5197–0.5409 | 0.5510–0.6760 | 0.0470–0.1410 | works |
| FedDiff s0–s4 | 0.5357–0.5565 | 0.4770–0.6140 | 0.0850–0.1870 | works |

**Seven of nine baselines do not defend this attack at all.** Source recall 0.00–0.05 and
dog→cat 0.60–0.67 is the undefended federation's own failure reproduced under a defense.
That is not a weak result for them — it is the finding that label flipping at 20 % under
realistic label noise defeats the robust-aggregation literature, and it is why LFighter is
the only comparison that matters.

**Head to head with LFighter, four seeds, no ties.** LFighter suppresses the attack harder
on every seed (dog→cat 0.047–0.141 against our 0.085–0.187). FedDiff takes every seed on
accuracy (+1.3 to +1.8 points). Both land below the clean floor of 0.2120, i.e. both
neutralise the attack; the difference is what each spends to do it.

**And here is what LFighter spends.** `a10_lfighter_control` — LFighter, zero attackers:

```
                          acc      source recall    dog→cat
clean, undefended       0.5619        0.4600         0.2120
clean, under LFighter   0.5269        0.0000         0.6620
attacked, undefended    0.5394        0.0020         0.6500
```

**LFighter on a federation with no attacker in it reproduces the attack.** 0.0000 recall and
0.6620 dog→cat against the attack's own 0.0020 and 0.6500. Its low dog→cat under attack is
therefore not evidence that it suppresses attackers better than we do — on this federation it
deletes the class either way, and when attackers happen to be flipping that class, deleting
the class also deletes them. The mechanism was measured on 18 Nov: class lock-in (dog + cat
take 71 % of all selections with no attack present), data-biased exclusion (1.17×, ρ = +0.438
against FedDiff's +0.051), uniform across client types.

**The missing run is now the most important one in the paper.** There is still no
`a10_feddiff_control`. The headline claim — *FedDiff is safe to deploy when you do not know
whether attackers are present* — is exactly the cell we have not filled. Queued next, above
everything else.

**Per-class weighting (contribution 4) is not inert.** Exclusion is identical between
`a10_feddiff_s0` and `a10_feddiff_noperclass` (7.6 %/82.7 % against 7.4 %/84.8 %), and the
damage still differs: dog→cat 0.1860 against 0.2110, source recall 0.4770 against 0.4510.
It acts on attackers that were *not* excluded, which is precisely the claim it should make.
n = 1; needs `noperclass` at seeds 1 and 2 before it enters the paper.
