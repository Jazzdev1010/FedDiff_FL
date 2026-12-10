# Steps 6–10 — Signals, Defenses, Characterisation

The measurement layer: everything that turns a client update into a number, plus the
baselines those numbers must beat.

| Step | Status | Verified by |
|---|---|---|
| 6 Probe accuracy signal | done | 12 signal tests |
| 7 First real runs | **NEXT — the gate** | nothing has run yet |
| 8 Defense set | partial (6 of 8) | 35 defense tests |
| 9 `Sym` and `TCS` | **done** | 28 transition tests |
| 10 Phase 5 characterisation | not started | — |

---

## Step 6 — Per-class probe accuracy

**Files:** `signals/probe.py`

Apply each client's update to the global model, evaluate **per class** on the server's clean
root set. The shape of the resulting length-*C* vector is the signal.

| Profile | Expected shape |
|---|---|
| P1 benign | flat and high |
| P2 honest-noisy | broadly, mildly depressed |
| P3 attacker | **one class collapses** (the source class) |

### What is computed, per client, per round

| Quantity | Type | Meaning |
|---|---|---|
| `probe_accuracy[c]` | [0,1]^C | Hard per-class accuracy |
| `probe_confidence[c]` | [0,1]^C | Mean softmax probability on the true class |
| `accuracy_drop[c]` | R^C | global − client |
| `confidence_drop[c]` | R^C | global − client |
| `source_to_target[c]` | [0,1]^C | Fraction of class-*c* root samples sent to the attack target |
| `worst_class_by_confidence` | int | argmax of the drop |
| `concentration` | [0,1] | `max(drop) / sum(drop)` over positive drops |

### Why confidence as well as accuracy

D-018 fixed the root set at 100 samples — **10 per class on CIFAR-10** — so hard accuracy
moves in 10-percentage-point steps. That is coarse for a discriminator. Mean confidence is
continuous and gives usable resolution at the same root-set size, mitigating the known cost
of D-018 without weakening the assumption. Both are logged; Phase 5 decides which separates
better.

### Parameters

| Parameter | Value | Note |
|---|---|---|
| `signals.probe` | true | |
| `signals.probe_every` | 1 | ~100 root images per client per round; ~10k/round at 100 clients |
| `signals.separation_report` | true | **diagnostic only** — reads ground truth, never decides |
| `aggregation.warmup_rounds` | **5** (D-025) | signals computed from round 1, but decide only after round 5 |

The warm-up is *analogous to* FedCorr's 5-round warm-up stage, **not identical** — FedCorr
warms on clients it has already detected as clean. Write it that way.

### Cost

One forward pass over the root set per client. At 100 samples × 100 clients that is ~10k
images per round — negligible next to local training.

---

## Step 7 — First real runs  ·  **THE GATE**

**Nothing in this project has ever executed.** Every test is a unit test on synthetic data.
Steps 9–12 all assume P2 and P3 separate on the probe vector, and that has never been
observed.

### What must be true to proceed

| Check | Expected |
|---|---|
| Attack works | Source-class recall collapses toward 0 while overall accuracy stays near the no-attack baseline |
| Signal separates | P1 / P2 / P3 show visibly different probe vectors |
| Concentration separates | P3 concentration ≫ P2 concentration |
| Dump size | ~205 MB, not 450 GB |

### How to run one

`feddiff/cli.py`, reached as `python -m feddiff`. Written late — for a while the
project had every component and no way to start them, and an invented command
(`python -m feddiff.run`) imported a module with no `__main__` block, did nothing and
exited 0. That is indistinguishable from a run that succeeded quietly. `feddiff/run.py`
now refuses that invocation by name.

```bash
# check the wiring first: builds config, federation and model, then stops
python -m feddiff --config configs/cifar10n_fedavg_baseline.yaml --dry-run

# the real thing
python -m feddiff --config configs/cifar10n_fedavg_baseline.yaml
```

| Flag | Use |
|---|---|
| `--dry-run` | build everything, stop before the simulation — catches config and data errors in seconds |
| `--set a.b=value` | one field, repeatable, recorded in the manifest: `--set seed=1` |
| `--tag NAME` | suffix for the run directory |
| `--no-download` | fail rather than fetch the dataset |

A typo in `--set` **raises** rather than being ignored: a silently-dropped override would
run one experiment and record another in the manifest.

Exit codes: `0` ok · `1` the run raised (traceback in `FAILED`) · `2` no such config ·
`3` config invalid or a decision unmade · `130` interrupted.

### Runs to make

```
configs/cifar10n_fedavg_baseline.yaml   ← no defense, the reference
configs/cifar10n_median.yaml
configs/cifar10n_trimmed_mean.yaml
configs/cifar10n_multikrum.yaml
configs/cifar10n_krum.yaml
```

### What each run leaves behind

`results/<utc-stamp>_<name>/`

| File | Contents |
|---|---|
| `manifest.json` | resolved config, git commit + **dirty flag**, host, GPU, library versions, seed |
| `config.resolved.yaml` | the config after overrides — what actually ran |
| `registry.json` | **the answer key**: which client is P1, P2 or P3. Written *before* the run, so a crash still leaves an analysable directory |
| `rounds.csv`, `separation.csv` | per-round metrics |
| `history.json` | the same, as the strategy saw it |
| `partition.png` | Dirichlet class distribution per client |
| `run.log` | everything the console printed |
| `FAILED` | traceback, if the run raised |

**If P2 and P3 do not separate**, the profiler in step 11 has nothing to profile. Pivot
options: a robustness-under-natural-noise study (still publishable as *"existing FL defenses
discard honest noisy clients"*), or a different signal such as per-class confusion structure.

---

## Step 8 — Defense set (partial)

**Files:** `federated/robust.py` (pure NumPy maths) `federated/defenses.py` (Strategy wrappers)

### Implemented

| Defense | Reference | Key parameter |
|---|---|---|
| **Trimmed Mean** | Yin et al., ICML 2018 | `trim_ratio = 0.2` per tail |
| **Median** | Yin et al., ICML 2018 | Trimmed Mean at maximum trim |
| **Multi-Krum** | Blanchard et al., NeurIPS 2017 | `krum_selected = n − f` |
| **Krum** | Blanchard et al., NeurIPS 2017 | Multi-Krum with m = 1 |
| FedAvg | McMahan et al., AISTATS 2017 | reference, no defense |

**Two implementations, four baselines.** Median *is* Trimmed Mean at maximum trim; Krum *is*
Multi-Krum with m = 1. Registered as subclasses that pin the parameter, so a bug cannot exist
in one variant and not the other. There is a test asserting the equivalence.

### The two-hook design

| Hook | Used by |
|---|---|
| `select_and_weight` → per-client weights | Krum, Multi-Krum, FoolsGold, LFighter, FedDiff |
| `combine` → coordinate-wise aggregate | Median, Trimmed Mean |

Two hooks are necessary: Median and Trimmed Mean sort **across clients at every parameter
position independently**, and no set of per-client scalar weights reproduces that.

### Parameters

| Parameter | Value | Note |
|---|---|---|
| `trim_ratio` | 0.2 | drops top and bottom 20 % per coordinate |
| `krum_selected` | `None` → n − f | 1 for plain Krum |
| `assumed_attacker_fraction` | **0.2** | **an advantage the baseline gets and FedDiff does not** |

### Scale

Multi-Krum is O(n²) in pairwise distances. At 100 clients × 11.2 M params a flattened
float32 matrix is ~4.5 GB, and the deltas are already resident — building it would roughly
double peak memory. The Gram matrix is therefore **accumulated layer by layer**, holding at
most one tensor at a time. A test monkeypatches `np.stack` to assert nothing gets flattened
whole, plus a 100-client timing test.

### Two honesty notes for the paper

1. **Median and Trimmed Mean discard sample counts.** Coordinate-wise order statistics have
   no *n_i* weighting, so a client with 50 samples counts as much as one with 5000. That is
   the published rule, but a real disadvantage under Dirichlet α = 0.5.
2. **Krum is told how many attackers exist.** Blanchard et al. grant it *f*; every comparison
   since follows suit. Granted here via `assumed_attacker_fraction`. Say so explicitly.

### Also implemented — stateful defenses

`federated/advanced.py`. Kept apart from the classical rules because both carry state across
rounds, which the coordinate-wise rules do not.

| Defense | Reference | Mechanism | Why it matters here |
|---|---|---|---|
| **FLTrust** | Cao et al., NDSS 2021 | Server trains on the root set for a reference update g0; clients scored `ReLU(cos(g_i, g0))` and rescaled to `\|\|g0\|\|` | **The mandatory comparison for the root-set assumption** FedDiff also adopts (D-006, D-018) |
| **FLDetector** | Zhang et al., KDD 2022 | Predicts each client's update from its own history via Cauchy MVT + L-BFGS; flags persistent residual | **Closest published method to the temporal axis**, so the key baseline for the TCS claim |

**Honest deviations, both for tractability at 100 clients × 11 M params:**

- FLTrust's server update runs the same local procedure on the *root-set loader*, which is
  unshuffled and unaugmented because it was built for evaluation. Immaterial at 100 samples
  over 3 epochs, but state it.
- FLDetector accumulates suspicion as a running mean over a 10-round window rather than
  re-scoring the full history each round, and flags by a fixed quantile rather than the
  paper's Gap-statistic k-means. The quantile comes from `assumed_attacker_fraction` — the
  same knowledge Krum is granted.

**A bug the tests caught.** The standard L-BFGS two-loop recursion returns the **inverse**
Hessian product `H⁻¹v`, but FLDetector's Cauchy-MVT prediction needs `Hv`. Getting this
backwards inverts the curvature, so the prediction is wrong by roughly the squared curvature
and the suspicion score becomes meaningless — while still running and producing plausible
numbers. Fixed using BFGS duality: feeding the recursion the **swapped** pairs (y, s) yields
`Hv`. Guarded by `test_lbfgs_recovers_a_scalar_hessian`.

### Also implemented — similarity and clustering defenses

`federated/similarity.py` (pure NumPy scoring) + wrappers in `federated/advanced.py`.
Selected by the researcher as the comparison set (D-029). All three key on the
**output-layer block** — 5 130 numbers per client instead of 11.2 M — which is what the
papers do and what makes them affordable at 100 clients.

| Defense | Reference | Mechanism | Why it matters here |
|---|---|---|---|
| **FoolsGold** | Fung et al., RAID 2020 | Pairwise cosine similarity of **accumulated** updates, with pardoning and a logit stretch; weight = 1 − max similarity | **Produces the motivating figure.** Human confusions are shared, so P2 clients look mutually similar for the same reason sybils do. If it down-weights them, the paper's premise is measured, not asserted. |
| **CONTRA** | Awan et al., ESORICS 2021 | FoolsGold's similarity plus a persistent reputation: top-k similarity above threshold erodes `r_i` by `(1−δ)`, below restores it | The only defense besides FLDetector that uses history — the right comparison for showing **reputation ≠ transition stationarity** (Formulation 5). |
| **LFighter** | Jebreel et al., Neural Networks 170, 2024 | Finds the two most-moved classes, clusters those two output-layer rows with k = 2, rejects the malicious cluster | **Closest prior work.** It reads the same tensor FedDiff does — it *clusters* that tensor, FedDiff *characterises its shape*. Match on P3 detection, beat on P2 retention. |

**Reimplementation notice.** All three are reimplemented from their papers. Official code
exists for FoolsGold and LFighter; CONTRA's public repo is marked "initial code" only.
Diff the scoring functions against the official releases before publishing and describe
them as *our reimplementation* in the text.

**Three places where a reimplementation can silently differ:**

1. **Which LFighter cluster is malicious.** Here: the smaller cluster (attackers assumed a
   minority), ties broken by intra-cluster cosine cohesion since a coordinated group is
   tighter than a diverse honest one. This is the step most likely to differ from the
   official repo — check it.
2. **CONTRA's `threshold` is dimensionality-sensitive.** Random vectors have cosine
   ≈ `1/√d`. At d = 5 130 that is ~0.014 and a threshold of 0.1 separates coordinated
   clients cleanly; at d = 32 the same threshold flags *everyone*. A test pinned this after
   it produced identical reputations for all clients. **Re-derive the threshold if the
   feature dimension changes** — do not carry the value over.
3. **FoolsGold needs accumulated history, not the current round.** A single round is too
   noisy to judge; `_HistoryDefense` maintains the running sum. Scoring one round in
   isolation would look like it works and quietly not.

### Parameters

| Parameter | Value | Note |
|---|---|---|
| `contra.k` | 3 | top-k mean is more robust than FoolsGold's single maximum |
| `contra.threshold` | 0.1 | **calibrated for d = 5 130** — see above |
| `contra.delta` | 0.1 | reputation erosion/restoration rate per round |
| `lfighter.n_init` | 10 | k-means restarts; best inertia wins |
| `lfighter.seed` | 0 | restarts must not make the defense irreproducible |

k-means is written out by hand (k-means++ seeding, 100 iterations max) rather than pulled
from scikit-learn, so the defense adds no dependency and its seeding obeys the project's
own RNG discipline (`seeding.py`).

### The defense set is now complete

| | |
|---|---|
| Coordinate-wise | Median, Trimmed Mean |
| Distance-based | Krum, Multi-Krum |
| Root-set | FLTrust |
| Temporal | FLDetector, CONTRA |
| Similarity | FoolsGold |
| Clustering | LFighter |
| Reference | FedAvg |

Ten baselines against FedDiff. Configs: `configs/cifar10n_<name>.yaml`.

**MCDFL and FLAME were considered and declined** (D-029): FLAME is a backdoor defense whose
threat model is a stealthy weight-space perturbation rather than a label flip, and MCDFL has
no public code and too little procedural detail to reimplement faithfully. Cite both as
related work; do not run them.

---

## Step 9 — `Sym(T)` and `TCS`  ·  **done**

**Files:** `signals/transition.py`

Implements Formulations 2, 3 and 5 of `docs/noise_formulation.tex`.

### What is actually measured — read this before writing it up

The formulation defines `T[j,k] = P(received label = k | true label = j)`, which conditions
on the true label and is **not observable by the server**. What is computed is the **induced
confusion matrix** of the client's model on the clean root set:

```
That[j,k] = P(model predicts k | true class is j)
```

This is the observable *effect* of having trained on labels drawn from `T`. **It is not `T`.**
The two coincide only for a model that has perfectly memorised its training labels. Call it
`T̂` in the paper, define it as above, and do not claim it is `T`.

### The diagonal problem in TCS — a real issue with the formulation as written

Formulation 5 defines TCS as `cos-sim(vec(T_r), vec(T_r+1))`. Applied to the raw matrix this
measures almost nothing: `T̂` is diagonally dominant for **every** client, benign or
malicious, so consecutive rounds score near 1 regardless of behaviour and the discriminator
collapses.

**Measured:** a deliberately drifting client scores **raw TCS > 0.97**, versus **< 0.67**
off-diagonal. The test `test_raw_tcs_fails_because_the_diagonal_dominates` pins this down so
the off-diagonal choice cannot be quietly reverted.

**Fix:** zero the diagonal before vectorising. `temporal_consistency(..., off_diag=True)` is
the default; the raw variant is kept so the difference can be demonstrated rather than
asserted.

### Quantities computed, per client, per round

| Quantity | Formulation | Definition | Expected P2 | Expected P3 |
|---|---|---|---|---|
| `symmetry` | F2 | mean over off-diagonal pairs of \|T̂_jk − T̂_kj\| | ≈ 0 | large |
| `concentration` | F3 | max off-diagonal entry | small | ≈ 1 |
| `concentration_ratio` | F3 | peak / total off-diagonal mass | ≈ 1/(C−1) | ≈ 1 |
| `offdiag_mass` | — | total off-diagonal mass | — | — |
| `max_asymmetry_source/target` | F2 | the (j,k) pair with the largest imbalance | arbitrary | **(5, 3)** |
| `dominant_target` | F3 | class receiving the most inbound mass | none | **3 (cat)** |
| `tcs` | F5 | running mean cosine similarity, off-diagonal | ≈ 0 | ≈ 1 |
| `tcs_round_similarity` | F5 | this round vs previous | — | — |
| `tcs_observations` | — | rounds contributing so far | — | — |

### Parameters

| Parameter | Value | Status |
|---|---|---|
| `signals.transition` | true | |
| `signals.tcs_window` | **`None`** = all rounds, per Formulation 5 | **OPEN** — an integer gives a sliding window that reacts faster to a client changing behaviour mid-run |
| `off_diag` | **true** | not configurable; false destroys the signal, see above |

### NaN policy — deliberate, not sloppy

| Case | Result | Why |
|---|---|---|
| Class absent from the root set | that row of `T̂` is NaN | visible, rather than looking like perfect confusion |
| Client moved nothing | cosine similarity NaN | no direction to compare; 0 or 1 would both be wrong |
| Fewer than 2 rounds | TCS NaN | nothing to compare against |
| All-NaN group in a report | `None` in JSON | `NaN` is invalid JSON |

### Output

`<run>/signals/shape_<round>.json` — one row per client per round with every quantity above.

---

## Step 10 — Phase 5 characterisation study

**Not started.** Builds no defense. Answers one question: **is honest noise measurably
different from malicious flipping?**

### What to measure, per population

Output-layer gradient magnitude and direction · transition concentration · semantic
plausibility · temporal stationarity · pairwise cosine similarity within and across
populations · local loss trajectory · per-class probe accuracy.

### Hypotheses to test explicitly

| Hypothesis | Expectation |
|---|---|
| "Flippers have artificially *low* loss" | **Doubtful.** Consistently mislabelled data raises training loss too. Report what the data shows. |
| FoolsGold down-weights honest-noisy clients | **Expected.** Human confusions are systematic and shared, so P2 clients look mutually similar for the same reason a sybil group does. |
| FedCorr's LID filter flags P2 and P3 identically | **Expected.** It has no adversary in its threat model. |

### Exit gate — decision point

- **Separable** → proceed to step 11, building around whichever feature separated best.
- **Not separable** → pivot to a robustness-under-natural-noise study, or a different signal.

Either way this is known with weeks left, not days.

---

## Open items from these steps

| Item | Needs |
|---|---|
| **Step 7 has not run** | Everything from step 10 onward is unvalidated until it does |
| `tcs_window` | Your decision — all rounds, or a sliding window |
| Naming of `T̂` | Confirm you are comfortable calling it the induced confusion matrix rather than `T` |
| FoolsGold / LFighter | You said the code is available |
