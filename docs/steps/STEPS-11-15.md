# Steps 11–15 — The Method, Comparison, Evaluation, Write-up

Everything still to build. **None of this is implemented.** Steps 11 and 12 are the
contribution — they were missing from the original 0–8 plan entirely.

| Step | Status | Depends on |
|---|---|---|
| 11 Ternary profiler | not started | step 10 go/no-go |
| 12 FedDiff aggregator | not started | step 11 |
| 13 FedCorr / FedNoRo under attack | not started | step 8 |
| 14 Full grid + ablations | not started | steps 12, 13 |
| 15 Write-up | not started | step 14 |

---

## Step 11 — Ternary profiler  ·  Formulation 4

**Planned file:** `feddiff/profiler/ternary.py`

The three-way decision — clean / honest-noisy / adversarial — that every prior defense
lacks. Currently **absent from the code**: registered aggregators are `fedavg`, `median`,
`trimmed_mean`, `multikrum`, `krum`, and there is no `feddiff`.

### Input features, all already computed

| Feature | Source | Step |
|---|---|---|
| `confidence_drop[c]` | probe | 6 |
| `concentration` (probe-based) | probe | 6 |
| `source_to_target[c]` | probe | 6 |
| `symmetry` | transition | 9 |
| `concentration` (T̂-based) | transition | 9 |
| `concentration_ratio` | transition | 9 |
| `dominant_target` | transition | 9 |
| `tcs` | transition | 9 |

### The decision rule

Formulation 4 as written:

```
natural      if Sym < τ_s and Conc < τ_c
adversarial  if Sym ≥ τ_s or  Conc ≥ τ_c
ambiguous    otherwise
```

**This is broken as written.** The first two branches are exact logical complements, so they
cover every case and `ambiguous` is unreachable — the rule is effectively **binary**. Since
the three-way decision *is* the contribution, the middle band needs its own condition.
Two-sided thresholds:

```
natural      if Sym < τ_s_lo and Conc < τ_c_lo
adversarial  if Sym ≥ τ_s_hi or  Conc ≥ τ_c_hi
ambiguous    otherwise
```

### Hyperparameters — all uncalibrated

| Name | Range | Role | How to set |
|---|---|---|---|
| `τ_s_lo`, `τ_s_hi` | [0,1] | Symmetry band | From the step-10 separation report |
| `τ_c_lo`, `τ_c_hi` | [0,1] | Concentration band | Same |
| `τ_TCS` | [−1,1] | Above it, the pattern is stationary hence adversarial | Same |
| Feature weighting | — | Whether the three signals vote, or combine into one score | **Open design choice** |

**Build the rule/threshold version first.** It is interpretable, it is a baseline for a
learned classifier, and thresholds read off the separation plots are defensible in a way a
fitted model is not.

### Cases that must be handled

| Case | Why it breaks naive code |
|---|---|
| Cold start | Rounds 1–5 are dominated by initialisation. D-025 warm-up covers this. |
| `tcs` is NaN | Every client's TCS is NaN on round 1 — there is no previous round. |
| Empty population | An all-clean or all-malicious round must not manufacture clusters. |
| Class absent from the root set | `T̂` has NaN rows; the profiler must not propagate them. |

### The rule the profiler must obey

**It never sees a client's true profile.** `select_and_weight` deliberately does not expose
it. `separation_report` reads ground truth but is a diagnostic and is never on a decision
path.

---

## Step 12 — FedDiff aggregator  ·  per-class continuous trust weighting

**Planned file:** `feddiff/federated/feddiff.py`, registered as `method: feddiff`

### Why filtering is not enough

Every implemented defense is a **filter** — a client is in or out. That representation cannot
express "include this client, carefully", which is the stated core objective. Two changes:

**1. Continuous trust weights.**

```
w_i ∝ n_i · τ_i
```

**2. Per-class trust weights — the aggregation contribution.**

A noisy client is unreliable on *some* classes, not all. Down-weight client *i* only on the
**output-layer rows of the classes its profile flags**, and keep full weight on its **feature
extractor**. The features it learned are fine; only its labels are suspect. Cheap, the precise
expression of "reduce unnecessary data loss", and not seen in the LFA literature.

**3. Trimmed mean underneath**, as a safety net, so a missed attacker still cannot dominate.

### Hyperparameters

| Name | Value | Note |
|---|---|---|
| `p2_weight` | **open** | Weight for honest-noisy clients. **0.0 collapses FedDiff to a conventional binary defense — the ablation is therefore free.** |
| Per-class vs whole-client | ablation axis | |
| Safety-net rule | trimmed mean | |

---

## Step 13 — FedCorr and FedNoRo under attack

The **missing third literature**. Federated noisy-label learning assumes every client is
honest; running these methods under a targeted attack is half the motivation section.

| Method | Reference | Mechanism |
|---|---|---|
| FedCorr | Xu et al., CVPR 2022 | LID of prediction subspaces to detect noisy clients, then correct labels |
| FedNoRo | IJCAI 2023 | Per-class loss + GMM to detect, then distance-aware aggregation |
| FedNoisy | arXiv 2306.11650 | Benchmark protocol — extend rather than rebuild |

**Expected result:** both flag P2 and P3 identically, because neither has an adversary in its
threat model. That plot argues directly for the paper.

**Reproduction note:** their value here is as *motivation*, so partial reproduction is
acceptable — document the setup honestly rather than claiming a faithful reimplementation.

---

## Step 14 — Full evaluation grid and ablations

### Metrics

| Metric | Role |
|---|---|
| **P2 false-exclusion rate** | **HEADLINE.** No paper in the literature reports it. |
| P3 detection rate (TPR) | Must *match* LFighter, not beat it |
| Profile confusion matrix (3×3) | Natural object for a ternary classifier |
| Source-class recall | Attack efficacy. **Not** "backdoor ASR" — there is no trigger |
| Source→target misclassification rate | Attack efficacy, directional |
| Global accuracy on **clean** test labels | Utility, against an all-clean ceiling |
| Accuracy on naturally-noisy samples | Proves hard data is not destroyed |
| Server overhead | Wall-clock and memory vs FedAvg |

### Grid

| Axis | Values |
|---|---|
| Dataset | CIFAR-10 + CIFAR-10N; CIFAR-100 + CIFAR-100N (headline) |
| Malicious fraction | 0, 10, 20, 30, 40 % |
| Natural noise | CIFAR-10N: 9 / 17 / 18 / 40 %; CIFAR-100N: 40.2 % |
| Dirichlet α | **0.5 main**, 0.1 and 1.0 sensitivity |
| Attack | targeted · untargeted · **flip-rate-matched control** · within-superclass adaptive |
| Defense | 14 methods |
| Seeds | **3 minimum, mean ± std** |

Single-seed FL results are not credible.

### Ablations

Each profiler feature removed in turn · `p2_weight` sweep including 0 · per-class vs
whole-client weighting · warm-up length · `tcs_window` · root-set size (100/200/500) ·
BatchNorm instead of GroupNorm · adaptive attacker.

### The critical control

An adversarial client whose **flip rate matches** a P2 client's natural noise rate. Same
quantity of wrong labels, opposite intent. Separating those two is the claim.

**Budget GPU-hours before starting.** Two RTX 3090s, and seeds can run side by side with
`CUDA_VISIBLE_DEVICES`.

---

## Step 15 — Write-up

### Framing

Lead with the gap: federated noisy-label learning assumes every client is honest,
label-flipping defenses assume every deviation is hostile, and **neither literature evaluates
inside the other's threat model**. Show the cost with a table of how many P2 clients each
baseline discards.

### Deviations from LFighter to declare

| Axis | LFighter | FedDiff | Reason |
|---|---|---|---|
| Clients | 20 | 100 | P2 false-exclusion resolution; FedCorr also uses 100 |
| Participation | unstated | full | temporal stationarity needs per-client history |
| Dirichlet α | 1 | 0.5 | more heterogeneous, most common main setting |
| Normalisation | BatchNorm (presumed) | GroupNorm | unreliable at α = 0.5 |
| Populations | benign + attackers | + honest-noisy | the contribution |

**Matched exactly:** ResNet-18 · SGD lr 0.01 momentum 0.9 · batch 32 · 3 local epochs ·
100 rounds · dog→cat · attacker-ratio sweep.

### Honesty flags to carry into the text

1. **Weight decay 0.0** is our reading of a value LFighter does not report, not a reproduced number.
2. **Augmentation** is the standard CIFAR recipe, also unstated in LFighter.
3. **BatchNorm is presumed**, not confirmed, for LFighter and FedCorr.
4. **Krum is granted knowledge of *f***, an advantage FedDiff does not get.
5. **`T̂` is the induced confusion matrix, not `T`.** Define it; do not claim it is `T`.
6. **TCS is computed off-diagonal**, which departs from Formulation 5 as written — with a
   measured reason (raw TCS > 0.97 even for a drifting client).
7. **Warm-up is *analogous to* FedCorr's**, not identical.
8. Symbol collision: the original notation used `t` for both target class and round index.

### Reproducibility

Release the repo with configs and seeds. Every table and figure generated by a script from
logged results, not assembled by hand. A fresh clone must reproduce the headline table.

---

## Risks

| Risk | Mitigation |
|---|---|
| P2 and P3 do not separate | Step 10 finds out early; pivot options recorded there |
| Novelty too close to LFighter | Reframed to ternary + retention metric |
| Adaptive within-superclass attacker defeats the method | A clean boundary result is still publishable |
| `ambiguous` band never fires in practice | Two-sided thresholds; if the band is empty, say so |
| GPU contention | `nvidia-smi` before launching; two GPUs available |
