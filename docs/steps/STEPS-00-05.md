# Steps 0–5 — Foundation, Data, Model, Attack

Everything from an empty repository to a runnable federated simulation with a live attack.

| Step | Status | Verified by |
|---|---|---|
| 0 Repo, workflow, decision log | done | 27 decisions, 10 commits |
| 1 Config schema, seeding, provenance | done | 20 config tests |
| 2 Data layer | done | 28 data tests |
| 3 Model + Flower/Ray simulation | done | 14 torch tests (server only) |
| 4 Update dumping | done | storage projection test |
| 5 Targeted label flipping | done | flip tests, realised rates |

---

## Step 0 — Repo, workflow, decision log

**Files:** `README.md` `WORKFLOW.md` `DECISIONS.md` `AGENT.md` `PROGRESS.json`
`.gitignore` `.gitattributes` `environment.yml` `conftest.py`

**Parameters — none.** This step fixes *process*, not values.

| Convention | Value | Why |
|---|---|---|
| Line endings | `* text=auto eol=lf` | Windows CRLF breaks shell scripts on the Linux server (`bad interpreter: /bin/bash^M`) |
| Never committed | `data/ results/ wandb/ *.pt` | Results are scp'd, not versioned |
| Python | 3.10 | Ray has the most reliable wheel coverage there |
| CUDA | cu124 pip wheels | Driver 560.35.03 supports CUDA 12.6; any cu12x runtime works |

**Environment, verified 2026-08-31:** DILab server, 2 × RTX 3090 (24 GB each), driver
560.35.03, CUDA 12.6, user `suchi` with no sudo. Outbound internet confirmed.

**Four bugs found during bring-up**, each recorded because each cost time:

1. `conda env create` hid a failed 2.5 GB torch download behind its spinner and still
   exited 0. Torch now installs in a separate visible step (D-027).
2. Bare `pytest tests/` could not import `feddiff` — only `python -m pytest` prepends the
   working directory. Fixed with a root `conftest.py`.
3. A stale `nvidia-nccl-cu12` from the first failed install caused
   `undefined symbol: ncclCommResume`. Requires uninstalling every `nvidia-*` wheel before
   reinstalling torch.
4. `get_weights` returned live views into the model (`Tensor.numpy()` aliases, and `.cpu()`
   is a no-op on CPU), so round-1 deltas would have used the wrong baseline. Device-dependent:
   invisible on CUDA, wrong on CPU.

---

## Step 1 — Config schema, seeding, run provenance

**Files:** `feddiff/config.py` `feddiff/seeding.py` `feddiff/run.py` `main.py`

### The guard rail

Fields corresponding to an unmade decision default to `None`, and `Config.validate()`
refuses to run, naming each missing field with its `DECISIONS.md` id. Exit code 3.
`experiment.kind: smoke` bypasses the check and stamps the run **non-scientific**.

### Seeding — every RNG that can affect a result

| What | Where |
|---|---|
| `PYTHONHASHSEED`, `random`, `numpy`, `torch`, `torch.cuda` | `seed_everything()` |
| cuDNN determinism | `deterministic=True` (default); disables autotuning |
| `CUBLAS_WORKSPACE_CONFIG` | `:4096:8` — required for deterministic CUDA matmul |
| DataLoader workers | `seed_worker()` |
| Per-client, per-round | `client_seed(base, round, client) = (base·1000003 + round·10007 + client) mod (2³¹−1)` |

The per-client seed matters: re-running one client for debugging reproduces exactly what it
did inside the full run.

### Provenance recorded per run

`manifest.json` holds the resolved config, git commit, **dirty-tree flag**, hostname,
platform, Python/torch/numpy versions, CUDA availability and GPU names. A run from
uncommitted code is flagged rather than silently implied reproducible.

---

## Step 2 — Data layer

**Files:** `cifar_n.py` `datasets.py` `partition.py` `populations.py` `registry.py`
`root_set.py` `federation.py`

### Order of operations — load-bearing

```
torchvision train set (ORIGINAL order — never shuffled)
    → clean labels
    → CIFAR-N human labels          (index-aligned to that order)
    → carve root set                (removed from the pool)
    → Dirichlet partition the rest  (disjoint client index sets)
    → per-client label construction (clean / human / flipped)
```

CIFAR-N labels are index-aligned to the unshuffled training order. Shuffling before
attaching them would give every P2 client labels belonging to other images — silent
corruption that would look like extreme noise.

### Parameters

| Parameter | Value | Decision | Source |
|---|---|---|---|
| Dataset | CIFAR-10 (+CIFAR-100 later) | D-012 | — |
| Natural noise set | CIFAR-10N `random1`, ρ ≈ **0.1723** | D-016 | Wei et al., ICLR 2022 |
| Partition | Dirichlet, **α = 0.5** | D-014 | Hsu, Qi & Brown 2019 |
| `min_samples_per_client` | 10 | — | prevents empty clients |
| Populations | **40 % P1 / 40 % P2 / 20 % P3** | D-015 | free design choice |
| Root set | **100 samples, class-balanced** (10/class) | D-018 | FLTrust, NDSS 2021 |
| Augmentation | 4-px pad + crop, h-flip | **D-022, unconfirmed** | *unstated in LFighter* |
| `num_workers` | 4 | — | |

### Published noise rates, verified on load

| Variant | Key | Rate |
|---|---|---|
| aggregate | `aggre_label` | 9.03 % |
| **random1** | `random_label1` | **17.23 %** ← in use |
| random2 | `random_label2` | 18.12 % |
| random3 | `random_label3` | 17.64 % |
| worst | `worse_label` | 40.21 % |
| CIFAR-100N | `noisy_label` | 40.20 % |

Tolerance ±0.005. A mismatch aborts the run rather than training on a misaligned file. The
loader also cross-checks the file's bundled clean labels against torchvision's.

### Micro-detail worth knowing

- **Profile assignment uses largest-remainder**, so 40/40/20 at 100 clients is exactly
  40/40/20 — `round()` can leave the total one over or under, silently dropping a client.
- **Assignment is shuffled** so profile does not correlate with client id, which would
  otherwise correlate with Dirichlet partition order.
- **Realised rates, not intended.** A client holding 4 dog images flips 4 labels, not
  `flip_rate × everything`. The registry stores what actually happened.
- **Root set carved before partitioning**, with `assert_root_set_isolated` run afterwards.
  Sampling it from the full set without removal would be data leakage and would inflate
  every Tier-2 signal.

---

## Step 3 — Model and simulation

**Files:** `models/resnet.py` `models/simple_cnn.py` `training/local.py`
`training/evaluate.py` `federated/{params,client,strategies,app}.py`

### Model

| Parameter | Value | Decision |
|---|---|---|
| Architecture | ResNet-18, 11.2 M params | D-019 |
| Stem | **3×3 stride-1 conv, no maxpool** | CIFAR variant |
| Normalisation | **GroupNorm, 32 groups** | D-021 |
| Output layer | `fc`, 512 × 10 + 10 = **5 130 params** | — |

The ImageNet stem would take 32×32 down to 8×8 before the first residual block. GroupNorm
replaces BatchNorm because BN's running statistics are estimated on each client's skewed
local distribution and then averaged, which corrupts them at α = 0.5 — a deliberate
deviation from LFighter and FedCorr, which presumably use BatchNorm.

### Training — LFighter's exact CIFAR-10 setting (D-020)

| Parameter | Value |
|---|---|
| Optimizer | SGD |
| Learning rate | 0.01 |
| Momentum | 0.9 |
| Weight decay | **0.0 — unstated in LFighter, not a reproduced number** |
| Batch size | 32 |
| Local epochs | 3 |
| Loss | Cross-entropy |

A **fresh optimizer is built every round**: momentum buffers do not persist across rounds in
FedAvg, since the client receives weights, not optimizer state. Carrying momentum over would
be a silent deviation from the algorithm.

### Federation (D-013)

| Parameter | Value |
|---|---|
| Clients | 100 |
| Participation | **full** (100/round) |
| Rounds | 100 |
| Ray resources | 1.0 CPU, **0.2 GPU** per client → 5 per GPU, 10 concurrent |

Full participation departs from the usual 10 % sampling. Reason: temporal stationarity needs
per-client history every round, and 10 % sampling gives ~10 observations per client across
a run. State this in the paper.

### Two invariants that are easy to break

1. **`aggregate_fit` sorts results by client id before anything else.** Ray returns actors in
   arbitrary order; without the sort every per-round array is permuted differently across
   runs and seed reproducibility silently dies.
2. **`select_and_weight` never sees a client's true profile.** Profiles travel in fit metrics
   for logging only. The signature does not expose them, rather than relying on discipline.

---

## Step 4 — Update dumping

**Files:** `federated/params.py` `updates.py`

| What | Size per update | 100 clients × 100 rounds |
|---|---|---|
| Full ResNet-18 delta | ~45 MB | **~450 GB** |
| **Output-layer block only** | **~20 KB** | **~205 MB** |

Policy P-002: persist the output-layer block plus scalar summaries. `dump.full_update: true`
remains as an escape hatch and warns loudly. `projected_dump_size` logs the estimate at
startup and warns past 50 GB, before any disk is consumed.

**The block is `[num_classes, in_features + 1]`** — weights plus the bias column. Row *c* is
how the client moved the decision boundary for class *c*. That row-wise view is what makes
transition-shape analysis possible.

---

## Step 5 — Targeted label flipping

**Files:** `data/populations.py` (`apply_label_flip`, `build_client_labels`)

| Parameter | Value | Source |
|---|---|---|
| Source class | **5 (dog)** | Tolpegin et al., ESORICS 2020 |
| Target class | **3 (cat)** | Tolpegin et al., ESORICS 2020 |
| `flip_rate` | **1.0** of the attacker's source-class samples | D-017 |
| Attacker fraction | 0.20 | D-015 |
| Coordination | **none** — all attackers share one fixed pair, set in config | D-007 |

**Flips are applied at partition time**, as a label-table transform — not inside the training
loop. This keeps client training code byte-identical for honest and malicious peers, so any
difference the server observes is attributable to the data rather than a different code path.

**Recorded per attacker in the registry:** `n_source_class_samples`, `n_wrong_labels`,
`intended_flip_rate`, `realised_flip_rate`, `realised_noise_rate`. The realised values are
what metrics are scored against.

**Deferred to Phase 7:** independent per-attacker pairs; the within-superclass adaptive
attacker that picks a semantically plausible pair to imitate human error.

---

## Open items from these steps

| Item | Needs |
|---|---|
| **D-022** augmentation | Your confirmation. Unstated in LFighter, so it is our choice, not a reproduction. It matters because augmentation multiplies mislabelled samples too. |
| **P-002 / P-003** | Still marked PROPOSED though both are implemented and load-bearing. |
| Server disk quota | Unverified. Bounds the Phase 5 dump. |
