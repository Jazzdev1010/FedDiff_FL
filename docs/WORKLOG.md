# WORKLOG — FedDiff

A running record of what was done, what it showed, and what to do next. Newest entry first.
Design *decisions* live in `DECISIONS.md`; this file is the narrative that led to them, so a
decision here always carries its D-number.

Read the top entry first. It always ends with **Where this leaves us**.

---

## 2026-11-16 · ASIA CCS 2027 paper: initial draft written

The manuscript lives in its **own repository**, not in this one: locally `E:\FedDiff-paper`,
to be pushed to a private `Jazzdev1010/FedDiff-paper` and synced with Overleaf. This repo
stays code, configs and logs only. First full draft (ACM `sigconf`, anonymous review);
every section is written; nothing is compiled yet, because the laptop has no LaTeX. A static
check passed: every `\cite` is in `references.bib` and every `\ref` has a label.

### How the paper is framed

- **Claim:** the contribution is the *decision*, not the evidence. The paper says plainly
  that `cluster_margin` reads LFighter's channel (D-040).
- **Headline:** P2 false exclusion for all ten baselines (30Oct table) plus FedDiff
  `cm_pointB` live: 0.0 % P2, 0.1 % P1, 71.8 % P3, P2 share 0.89.
- **Windowed point (D-043)** is in the paper as *projected* until the live K=5 run exists.
- **Negative results kept as results:** D-041 anchored damage (0 % caught live), and
  retain-and-mask being worse than no defense.
- **Trade-off curve, not a single dominating point:** 98 % detection is out of reach.

### What is still owed

44 `\pending{}` markers, listed in the paper repo's `README.md`: the K=5 live run, ④B flat vote,
⑥ `p2_weight 0`, the attacker-ratio sweep, ≥ 3 seeds, accuracy and src→tgt for every row,
the trade-off figure.

### Where this leaves us

The draft is complete enough to read end to end. The runs scheduled in `16Nov.md` now map
directly onto red placeholders in the PDF.

---

## 2026-11-13 · D-041: the P1 problem is solved offline. Measure first, then implement.

### What changed about how we work

Nine signals had been implemented and eight measured as failures *after* the work. This
session inverted that. `scripts/offline_signals.py` recomputes candidate statistics from
data already on disk — `signals/probe_*.json` carries `confidence_drop` per client per
class, `updates/round_*/output_blocks.npz` carries the raw output-layer deltas — so a
signal is now scored **before** a line of it enters the live path. Every number below cost
zero GPU time.

### What it found

| signal | P3-vs-P1 | P3-vs-P2 | verdict |
|---|---|---|---|
| `shared_argmax` (D-037, as shipped) | 0.528 | 0.655 | reproduces the logged value — the read-correctness check |
| anchored on mean damage | 0.469 | 0.515 | **below chance** |
| anchored on p90 − median | 0.489 | 0.557 | chance |
| **anchored on the output-layer pair** | **0.997** | **1.000** | ships as D-041 |
| flip-direction projection | 0.966 | 1.000 | +0.83 correlated with the above; redundant |
| `source_to_target` | 0.858 | 0.871 | weaker than expected, but the most independent (+0.54) |

D-037 was not a dead end, it was a **class-selection bug**. It scored 0.901 at α = 1.0 and
0.528 at α = 0.5 because each client picked its own worst class, which under skew is one it
holds no data for. Anchoring the class round-wide repairs it.

**Only the output layer can find the attacked class.** Both probe-based estimators were
wrong in essentially every round (class 8 and class 0 against a true source of 5), for the
same reason: a mean over 100 clients is dominated by the 80 honest ones and finds the
hardest class, not the attacked one.

### The correction that matters most

An AUC is not an operating point. At 0.997 the equal-variance normal conversion predicted
**3.0 %** P1 false exclusion at 98 % detection. Measured by sweeping the actual scores:
**9.9 %**. Wrong by a factor of three, in the optimistic direction, because P3 sits in a
0.09-wide band while P1 trails a long tail into it. `scripts/plot_operating.py` now sweeps
rather than extrapolates, and no band in this project should be set any other way again.

### Where the paper stands

| | goal | point A | point B |
|---|---|---|---|
| P2 excluded | < 2 % | **0.0 %** | **0.0 %** |
| P3 caught | ≥ 98 % | **98.1 %** | 92.1 % |
| P1 excluded | < 2 % | 9.9 % | **1.6 %** |

**No single band meets all three, and that is settled — it will not change by tuning.**
Against LFighter's one available point (10.7 % / 97.4 %), A is a tie inside noise and B is
a 6.7× improvement in false exclusion for 5 points of detection. B ships.

The honest claim is the *curve*, not either point: a binary cluster-rejection defense
exposes a single operating point, a ternary one exposes a trade-off, and the low-exclusion
end of that trade-off is a region no binary method can reach.

### Implemented (D-041, not yet run)

`feddiff/signals/anchor.py` holds the signal; the profiler now **routes** instead of
voting, because leaving entropy in the exclusion vote would park benign clients in
AMBIGUOUS at half weight — invisible to a metric that counts `weight <= 0`.

Verified on the laptop: the live rescaling is byte-identical to the offline one the band
was calibrated with; the trailing window abstains for exactly `min_observations − 1`
rounds; the config gate refuses an unset or inverted band; the routing table behaves as
designed and `anchor_routes: false` reproduces the old exclusion.

**Not verified here — no `flwr`, no `pytest` on the laptop.** Run `pytest tests/ -q` on the
server before any GPU time.

### Where this leaves us

**One live run away from the paper's table.** Everything above is offline, measured on
`_d038` where the old defense was still acting. Next: `pytest`, then FedDiff at α = 0.5 /
N = 100 with `anchor` voting, then the no-attack control, then the binary-vs-ternary
ablation (`anchor_routes: false`) which is the experiment that isolates the contribution.

---

## 2026-10-13 · D-037: the cross-client signal. Four hypotheses dead, one alive.

### What the evidence eliminated, in order

| Hypothesis | How it died | Cost |
|---|---|---|
| **A** the band is too low | arithmetic: at AUC 0.750 no threshold gives an acceptable point. At 10 % P1 exclusion, P3 detection falls to 35 % | free |
| **B** the partition (alpha, N) | run at alpha=1.0, 20 clients: exclusion **unchanged** at ~56 %, proportionally worse (65 % of the federation vs 39 %) | one run |
| **C** a better residual statistic | `residual_preview.py` over 10 variants of confidence/accuracy drop: best **0.768** against 0.750 | free |
| **D** the support mask | proxy AUC **0.138** — backwards; and only 6.1 % of client-class pairs are empty | free |

Three of those four cost nothing because the data was already on disk.

### The diagnosis that followed

The alpha=1.0 run produced the clearest evidence of the session:

```
p1_benign     adversarial 8 of 8      100% excluded
p2_noisy      adversarial 1, ambiguous 7
p3_attacker   adversarial 4 of 4      100% caught
```

The profiler separated P2 perfectly and could not distinguish P1 from P3 **at all**.
The arithmetic says why — the band sits between P2 and everyone else:

```
P2  decisiveness 0.435   BELOW the 0.534 band   correct
P1  decisiveness 0.566   ABOVE                  WRONG
P3  decisiveness 0.621   ABOVE                  correct
```

**It was classifying uncertain-vs-confident, not attacker-vs-honest.** Entropy is
permutation-invariant: a benign model with p[dog]=0.75 and an attacker with p[cat]=0.75
have *identical* entropy, 0.483. Only the label distinguishes them, and entropy never
sees it. Worse, the better a benign client trains the more confident it becomes, so
exclusion got **worse** at alpha=1.0 — 39 % to 65 %.

### The structural insight

Every statistic tried — entropy, wrong-entropy, wrong-confidence, loss, confidence drop,
accuracy drop, Conc, Sym, TCS — is computed for **one client in isolation**, and every
one lands between 0.72 and 0.77 on P3-vs-P1.

That ceiling is structural. **An attack is not a property of a client; it is a property
of a group.** Several attackers damage the SAME class every round; honest clients are
each weakest wherever they happen to be weakest, and it moves. No per-client scalar can
express "three other clients agree with me".

### Measured, on the real run

```
cross-client signal        P3:P2   P3:P1
shared x depth             0.950   0.901    <- clears the ceiling
persist x shared           0.902   0.901
shared count               0.844   0.771    <- agreement ALONE is not enough
own persistence            0.680   0.739

worst-class, last round
  p1_benign   n=8   class 5: 3   class 1: 3   class 0: 1     scattered
  p2_noisy    n=8   class 0: 2   class 1: 2   class 5: 1     scattered
  p3_attacker n=4   class 5: 4                               UNANIMOUS
```

The gap between `shared count` 0.771 and `shared x depth` 0.901 is the finding: the
attacked class is genuinely hard for everyone, so three honest clients are also weakest
there. Counting heads cannot separate "a few are mediocre here" from "several destroyed
this". Weighting by damage can.

### Implemented (97 lines, 5 files)

```
signals/probe.py        +59   worst_class(), shared_damage() on ProbeResult
config.py                +8   shared_damage_lo/_hi, valid_signals, gated requirement
profiler/ternary.py     +10   band fields, parameter, the vote
federated/feddiff.py     +9   computed once per round, passed in
federated/strategies.py +11   logged for calibration
```

`shared_damage_i = (clients sharing i's worst class) x depth_i`, computed once over all
clients because agreement does not exist inside one. **Reverted** the 197-line residual
patch from 2026-10-07 — hypothesis C killed it.

### Verified on synthetic data

```
attackers all pick the attacked class; honest clients scatter over 6
AUC   P3 vs P1  1.000     P3 vs P2  1.000
4 of 4 attackers caught, 0 of 16 honest clients excluded
config gate demands the band only when the signal is enabled
```

**Two test bugs, both mine, both in the test.** The first placed `hi` at P3's 5th
percentile, which by definition lets 5 % of attackers through — with four attackers that
is one. **Lesson for the real calibration: when the populations separate cleanly, put the
band in the GAP, not at the 5th/95th percentiles.**

### Enabling it — the config that actually works

Adding `shared_damage` to the current `enabled_signals` would change **nothing**. With
`[entropy, wrong_entropy, shared_damage]` and `min_votes: 2`, the entropy pair still
carries every verdict and still flags all of P1.

| enabled_signals | min_votes | P1 | P3 |
|---|---|---|---|
| `[entropy, wrong_entropy, shared_damage]` | 2 | entropy pair agrees → **still excluded** | caught |
| `[entropy, shared_damage]` | 2 | they disagree → **ambiguous**, 0.5 weight | caught |
| **`[shared_damage]`** | **1** | low → **NOISY → full weight, KEPT** | high → **excluded** |

Only the third gives the stated objective. `shared_damage` scores 0.950 against P2 on its
own, so dropping entropy costs little — it covers both boundaries.

### Expected outcome, stated in advance

**P1 exclusion from 100 % to roughly 10-25 %.** Not to zero: three of eight benign clients
genuinely had the attacked class as their worst, which is why the measurement is 0.901 and
not 0.99. P3 detection should stay high.

The feedback loop runs the favourable way this time, which is worth recording:

```
confidence_drop = global - client
global POISONED on dog (p=0.30), attacker p=0.03  ->  drop 0.27   weak
global CLEAN    on dog (p=0.70), attacker p=0.03  ->  drop 0.67   STRONG
```

Excluding attackers cleans the global model, which makes the rest MORE visible. The P1
spiral measured on 2026-09-30 reinforced downward; this reinforces upward.

### HOW TO REMOVE THIS, if it does not work

It is **one commit**, additive, and nothing existing depends on it.

```bash
git log --oneline -5                      # find the sha of "cross-client shared-damage"
git revert <sha>                          # creates an undo commit
git push
```

On the server: `git pull`.

Partial removal is also safe — the signal is inert unless `shared_damage` appears in
`enabled_signals`, which it does not by default. **Leaving the code in place while not
enabling it changes no result**, so there is no need to revert in a hurry; removal is
housekeeping, not a rollback.

Files touched, if reverting by hand:

```
feddiff/signals/probe.py         worst_class(), shared_damage()
feddiff/config.py                shared_damage_lo/_hi, valid_signals, gate
feddiff/profiler/ternary.py      band fields, parameter, vote
feddiff/federated/feddiff.py     computes and passes it
feddiff/federated/strategies.py  logs it
```

### Where this leaves us

Implemented, verified, pushed. **Not enabled** — the band is unset so the config gate
refuses it until calibrated.

---

## 2026-10-07 · Four measurement changes implemented (NOT yet enabled)

### The governing rule for this change

**Every new quantity is emitted ALONGSIDE the existing ones, never in place of them.**

No verdict changes. No band changes. `enabled_signals` is still
`[entropy, wrong_entropy]`, every D-036 threshold still means what it meant, and a run
made after this change produces the same decisions as one made before it. The only
difference is that eleven more columns appear in `signals/shape_*.json`, where
`characterise.py` can rank them.

This is deliberate. The last two attempts to improve the method were built on reasoning
that a measurement later contradicted — the support-mask proxy was backwards, and the
"missing classes" diagnosis covered 6 % of pairs rather than the large share assumed. So
nothing is allowed to decide anything until it has been measured on real data and ranked
against what is already there.

### What changed, file by file

**`feddiff/signals/probe.py`** (+103)

| Where | Change | Effect |
|---|---|---|
| `ProbeResult`, 4 new fields | `confusion_soft`, `global_confusion_soft`, `per_class_loss`, `global_per_class_loss` | all default `None`; existing constructions unaffected |
| `ProbeResult.transition_soft(i)` | new | That from the soft matrix |
| `ProbeResult.residual_transition(i)` | new | client That minus global That |
| `ProbeResult.loss_residual(i)` | new | per-class loss above global |
| `_per_class_stats` | returns 6 values instead of 4 | adds soft confusion and per-class loss |
| `_probe_once` | `[:4]` added | keeps its original four-tuple contract |
| `compute_probe` | collects and passes the new arrays | — |

**`feddiff/federated/strategies.py`** (+94)

| Where | Change | Effect |
|---|---|---|
| `_shape_and_temporal` | one call added | emits the extra statistics per client per round |
| `_extra_shape_statistics` | new static method | computes 11 new columns; NaN-fills on failure so the CSV schema stays fixed |
| `_persist_matrices` | new method | writes `signals/confusion_NNNN.npz` |

**`scripts/characterise.py`** (+15) — registers the 11 new names so they appear in the
ranking table. Read-only; affects no run.

### The eleven new signals

```
conc_soft  sym_soft  concratio_soft
    soft That: same statistics without the 1/support quantisation

maxdamage_residual  conc_residual  sym_residual  concratio_residual  offdiag_residual
    residual That: client minus global, negatives clipped to zero (damage only)

rootloss_residual_max  rootloss_residual_mean
    per-class loss above the global model's
```

### Verified before any GPU time

A synthetic 4-class world with one benign, one noisy and one attacker client:

| Check | Result |
|---|---|
| soft confusion preserves row sums | identical — `induced_transition` unaffected |
| soft removes quantisation | **hard Conc 1.0000 (saturated), soft Conc 0.6000** |
| residual widens separation | attacker/benign **1.42x -> 2.50x** |
| residual loss splits them | attacker **+2.64**, benign **+1.20**, ratio **2.2x** |
| accessors wired | all three return correct values |

Also checked: whole repo parses, the modules import, and every `cfg.<section>.<field>`
access in `strategies.py` resolves against the real dataclass (14 accesses, 0 invalid).

### What this is expected to change — and what it is not

**Will not change:** any verdict, any band, P1/P2/P3 exclusion rates, clean accuracy, the
attack metrics. A run after this change should reproduce the previous run's decisions.

**Will change:** `signals/shape_*.json` gains 11 columns; `signals/confusion_*.npz`
appears (~16 MB per 100-round run); `characterise.py` ranks 25 signals instead of 14.

**The open question this is built to answer:** does any residual or soft statistic beat
0.750 on P3-vs-P1? Nothing is enabled until that table says so.

**The honest caveat:** the synthetic check gave residual loss a 2.2x split, not the 15x
modelled on 2026-10-04. The difference is the support mask, whose proxy failed its test.
The benign client's residual loss on a class it lacks was **+1.20** against the attacker's
+2.64 — most of the gap. So residual loss alone may not suffice, and that is precisely
why all eleven are measured together and ranked before one is chosen.

### How to revert

Nothing is committed. Per file:

```
git checkout feddiff/signals/probe.py
git checkout feddiff/federated/strategies.py
git checkout scripts/characterise.py
```

After committing, `git revert <sha>` undoes all of it; the changes are additive, so
reverting cannot break anything that depended on them.

### Where this leaves us

Implemented and verified on synthetic data; **not pushed, not run, nothing enabled**.
Next is one 50-round run, then `characterise.py` on it, then a decision about which
signal — if any — earns a band.

---

## 2026-10-04 · The support-mask assumption fails, and the diagnosis with it

### What was proposed

To fix the 57.5 % P1 false exclusion, **residual per-class loss combined with a support
mask**. The modelled case:

```
residual loss alone              ~2.2x separation   ->  P3-vs-P1 ~0.78
residual loss + support mask    ~15x separation    ->  P3-vs-P1 ~0.93-0.97
```

Reasoning: entropy fails on P1 because it measures confidence, not correctness. Loss uses
the true label, which the server legitimately owns for its own root set. But a benign
client's loss on classes it lacks is high too — so the gain only survives if those classes
are masked out. The mask would estimate per-class support from the classifier-row norm
`||delta_fc[c]||`.

**Before writing it, the assumption was tested.** A standalone script correlated the row
norm against the registry's true `class_counts`, using dumps a finished run already wrote.
Free, no training. It ran outside the repo and was deleted afterwards.

### Result: the assumption is false

```
AUC, held vs absent classes    0.138
mean norm, classes HELD        0.124
mean norm, classes ABSENT      0.253      <- 2x LARGER
Spearman rho (norm vs count)   +0.220
```

**Three findings, in order of consequence.**

**1. The relationship is inverted, and the mechanism is sound.** AUC 0.138 is not absence
of signal; flipped it is 0.862. A classifier row for class *c* receives positive gradient
from samples of *c* and negative gradient from everything else. When the client holds *c*
those partly cancel; when it holds none of *c*, every sample pushes the row down coherently
with nothing opposing. **Absent classes therefore produce larger updates, not smaller.**

**2. Only 6.1 % of (client, class) pairs are empty** — 244 of 4000. The diagnosis for the
57.5 % was *"under alpha = 0.5 a client holds almost none of several classes."* That holds
for 6 % of pairs, not the large share assumed. **It cannot explain the observed exclusion
rate.** The diagnosis was wrong, or at best incomplete.

**3. The test itself was badly cut.** Splitting at `count > 0` records a client with three
fox samples as "holds fox", when three samples teach a ResNet nothing. The real variable is
*low* support, not *zero* support, and a binary cut cannot see it. The weak graded
correlation (rho +0.220) is consistent with that. Per-profile output confirms the test was
crude: `p2_noisy` returned NaN because it has no empty classes at all.

### Three candidates for the real cause

| | Hypothesis | Cost to test |
|---|---|---|
| **A** | **The band is simply too low.** `entropy_hi = 0.5340` sits 0.48 sigma below P1's mean; the normal approximation predicts 68.5 % P1 exclusion from the threshold alone, with no deeper cause required. | config value, one run |
| **B** | Low support rather than zero support | re-run the check with a graded cut — free |
| **C** | The feedback loop: exclusion degrades the global model, which makes the excluded look worse next round | fits the rising 30 % -> 57.5 % curve; hard to isolate |

**A should have been checked first.** It is the cheapest and the arithmetic already points
at it.

### Incidental

While writing the check, a tie-handling bug was found in a draft AUC and the project's own
`separation.py:57-62` was audited as a result — **it averages ranks within ties correctly,
so every published AUC in this project is sound.**

### Where this leaves us

**Nothing was implemented.** No method was added to the codebase; the session was modelling
and one free test, and the test rejected the plan before any code was written. That is the
intended order and it saved roughly 35 lines and two runs.

**Next**, in order of cost:
1. Raise `entropy_hi` and re-run — tests hypothesis A, no code change
2. Re-cut the support check at a meaningful support level — tests B, free
3. Only then decide between residual loss, Delta T-hat, or a two-stage rule

---

## 2026-09-30 · First FedDiff runs, and the P1 false-exclusion problem

### What happened

FedDiff ran for the first time. It had never executed before this date — the config gate
(`config.py:449`) had been refusing to start because fourteen thresholds were unset.

Two runs, 50 rounds each, ~2.9 min/round, ~145 min apiece:

| Run | Signals voting | Directory |
|---|---|---|
| method | `entropy`, `wrong_entropy` | `20260930-044022_sweep_feddiff` |
| Eq-20 ablation | `+ concentration, symmetry, tcs` | `20260930-044131_feddiff_eq20_ablation` |

The method run was launched through `run_all.sh`, which stamps `experiment.kind=smoke`
(`run_all.sh:92`) — the numbers are real but the manifest marks them as not-for-publication.
A research-stamped rerun is still owed.

### Result — one success, one failure

**Worked.** The attack is suppressed, at half the training rounds FedAvg had:

```
                        FedAvg @100      FedDiff-ablation @50
source→target rate         0.584              0.220
source-class recall        0.156              0.390
P2 wrongly excluded          n/a              0.0%
P3 detected                  n/a             80.0%
```

`best P3-vs-P2 AUC 0.993` held to round 50. **Zero honest-noisy clients excluded** — the
headline metric, and no baseline attempts it.

**Failed.** `n_rejected` reached **39** against only 20 true attackers:

```
39 rejected − 16 true attackers (80 % of 20) − 0 P2 = 23 benign clients
23 / 40 = 57.5 % of the clean population thrown away
```

And it worsens over time — ~30 % of P1 at round 6, ~42 % at round 20, ~57 % at round 50. That is
a feedback loop: excluded benign clients stop contributing, the global model degrades on their
classes, they look more anomalous, more get excluded. `test_accuracy` ended at 0.5426.

Also confirmed across all 50 rounds: **`n_clean = 0`, every round.** The only route to a CLEAN
verdict is the `damage_floor` check (`ternary.py:258`), and no client ever falls below it.
P1 and P2 are indistinguishable to the profiler.

### Why — the diagnosis

Every implemented signal separates P3 from **P2** well and from **P1** badly:

```
             P3 vs P2    P3 vs P1
H(x)           0.991       0.750
wrong-entropy  0.987       0.747
wrong-conf     0.964       0.732
```

Entropy measures **confidence, not correctness**. An attacker is confident and wrong; a benign
client under Dirichlet α = 0.5 is *also* confident and wrong on the classes it barely holds. The
measure cannot tell "confident because I never saw this class" from "confident because I was
trained to lie."

The shape signals fail for a related reason. A client with no samples of class *j* has its whole
*j* row collapse onto one prediction, giving `Conc = 1.0` — the textbook adversarial signature,
from an honest client. Measured: `Conc` P1 p95 = 1.0000, equal to the adversarial threshold.

And TCS fails for a third reason worth stating in the paper: §3.3 property 4 assumes annotator
errors are *"random from round to round."* CIFAR-10N labels are assigned once and never change,
so a P2 client's mistakes are identical in round 7 and round 47. Measured TCS: P1 0.892,
P2 0.905 — indistinguishable. Eq 21 predicts ≈ 0 for natural noise; it measures 0.746. This is
not a bug; no real deployment re-annotates every round.

### Decisions recorded

- **D-035** — median and krum dropped from the sweep (5.1 h saved at 50 rounds)
- **D-036** — all fourteen thresholds calibrated; entropy pair decides

### Proposed next — five changes, none yet implemented

Each targets the P1 problem. Ordered by expected effect per unit of work.

1. **Residual confusion $\Delta\widehat{T} = \widehat{T}_i - \widehat{T}_{\text{global}}$.**
   Subtracts the non-IID confusion every client shares. Worked example: honest client's peak
   goes 0.70 → 0.10, attacker's 0.80 → 0.62. `probe.py:58` already stores `global_confusion`
   and never uses it. ~10 lines, low risk.
2. **Two-stage decision.** Entropy answers "is this client uncertain?" (0.991 — near-perfect);
   residual damage answers "is the confidence systematic?" A flat vote averages a strong signal
   with weak ones, which is why every combination scored below the best single.
3. **Support masking.** Estimate per-class support from `‖Δ_i,fc[c]‖` and score a client only on
   classes it actually holds. Removes the confound at its source rather than correcting
   downstream. `dump.output_layer: true` already saves what's needed.
4. **Per-class verdicts.** The attack lives on one class; calling a client adversarial globally
   is a category error. Completes the per-class aggregation that is already FedDiff's
   contribution.
5. **Argmax-cell persistence** replacing TCS. Track *which* residual cell is largest across
   rounds rather than the whole matrix's cosine similarity. Survives static labels.

Changes 1 and 2 also remove `ambiguous` as a verdict — a three-branch rule returns
CLEAN / NOISY / ADVERSARIAL, matching the three client profiles, which was the stated objection
to the current four-way output.

### Where this leaves us

**One problem away from a complete result.** P2 false exclusion (0 %) and attack suppression
(0.22 vs 0.584) are already there. Clean accuracy is losing only because 57 % of benign clients
are discarded. Fix P1 false exclusion and all three numbers hold at once.

**Immediate next steps**
1. `compare_runs.py` on the two finished runs — does entropy-only reject fewer than 39?
2. Implement change 1 ($\Delta\widehat{T}$), re-run `characterise.py` on the existing sweep, and
   check whether P3-vs-P1 lifts off 0.750. One hour, and it decides whether 2–5 are worth doing.
3. Research-stamped rerun of the method (not through `run_all.sh`).
4. `*.out` into `.gitignore` so the 100-round paper runs are reproducible from a commit.

---

## Open items carried forward

- **FedNoisy protocol** (third part of D-030) — not started.
- **Reimplementation fidelity** (D-034) — no baseline has been diffed against official code.
- **50 vs 100 rounds for the paper table.** §8.2 of the formulation fixes R = 100; every baseline
  ran at 50. Either rerun at 100 (~47.5 h for 10 methods) or document 50 as the evaluation budget.
- **Commit trailers.** 28 commits across the three repos carry a tooling co-author line. Harmless
  while the repos are private; strip before any public push.
