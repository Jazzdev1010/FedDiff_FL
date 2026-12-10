# FedDiff

**Differentiating adversarial label flipping from natural label noise in federated learning.**

Existing FL defenses are binary: a client is benign or malicious. That framing discards honest
clients whose data carries genuine human annotation error. FedDiff makes a **ternary** decision,
benign / honest-but-noisy / adversarial, and keeps the honest-noisy clients in the aggregation.

## Quick start

From a clone to a number, on a machine with an NVIDIA GPU. Each step is expanded further down.

**1. Clone and enter the repository.**

```bash
git clone <repository url> && cd FedDiff
```

**2. Install.** Python 3.10. torch comes from the CUDA index rather than PyPI, so it goes first
and on its own; listing it in `requirements.txt` would fetch a CPU-only build.

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

**3. Fetch the human labels.** The CIFAR images download themselves on first run. The CIFAR-N
human annotations do not, and the run stops without them. Keep both filenames as they are.

```bash
mkdir -p data/cifar_n && cd data/cifar_n
curl -LO https://github.com/UCSC-REAL/cifar-10-100n/raw/main/data/CIFAR-10_human.pt
curl -LO https://github.com/UCSC-REAL/cifar-10-100n/raw/main/data/CIFAR-100_human.pt
cd ../..
```

**4. Check the install, without training.** Builds the config, federation and model, then stops.

```bash
python -m feddiff --config configs/smoke.yaml --dry-run
```

**5. Run one method.** This is FedDiff on the main CIFAR-10 setting, about five hours on an
RTX 3090. Swap the config for any other in `configs/` to run a baseline on the same federation.

```bash
python -m feddiff --config configs/cifar10n_feddiff.yaml \
    --set partition.alpha=1.0 \
    --set seed=0 \
    --set federation.num_rounds=100 \
    --set simulation.num_gpus_per_client=0.1 \
    --tag r100_feddiff_s0
```

**6. Read the numbers out.** Who each method excluded, by true client profile:

```bash
python scripts/exclusion_table.py --from-round 20 results/*r100_*
```

The P2 column is the one this project exists to report.

## Client profiles

| | Label source | Correct verdict |
|---|---|---|
| **P1** benign | Clean CIFAR labels | Aggregate at full weight |
| **P2** honest-noisy | CIFAR-10N / CIFAR-100N human labels | **Aggregate**, down-weighted per class, never dropped |
| **P3** attacker | Clean labels with source to target flips | Exclude |

The headline metric is the **P2 false-exclusion rate**: how many honest noisy clients a defense
throws away. No defense in the current literature reports it.

## How FedDiff decides

1. **Warm-up.** No client is excluded in the first 5 rounds.
2. **Cluster margin.** 2-means over the two most-moved output-layer rows of each client update
   gives a per-round margin.
3. **Trailing window.** The margin is averaged over the last `K=40` rounds in which the client had
   one. A client with fewer than 5 observations is not scored.
4. **Gap rule.** Sort the windowed margins, take the largest gap above the median. Exclude the
   clients above it only if that gap reaches `g_min=0.08` and the group is no larger than
   `f_max=0.35` of the federation. Otherwise exclude nobody.
5. **Per-class weighting.** Retained clients judged noisy keep full weight in the feature
   extractor and are scaled by 0.25 on the output-layer rows they are unreliable on.

Step 4 is what lets the method abstain. The thresholds are in `configs/cifar10n_feddiff.yaml`
under `aggregation`.

## Install

Python 3.10. torch comes from the CUDA index, not PyPI, so it is installed first and on its
own; pinning it in `requirements.txt` would fetch a CPU-only build.

With pip:

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

With conda:

```bash
conda env create -f environment.yml
conda activate feddiff
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

`scripts/setup_server.sh` does the conda route in one shot and checks CUDA afterwards. Either
way, verify before running anything:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

```bash
pytest                                                    # test suite
python -m feddiff --config configs/smoke.yaml --dry-run   # validate without training
```

## Run one experiment

```bash
python -m feddiff --config <config> [--set a.b=value] [--tag NAME] [--dry-run]
```

`--set` overrides one config field and is recorded in the run manifest. Output lands in
`results/<timestamp>_<tag>/`.

**The configs default to `partition.alpha=0.5`. Every reported result uses `alpha=1.0`, so pass
it explicitly.** This is the exact invocation behind the reported runs:

```bash
python -m feddiff --config configs/cifar10n_feddiff.yaml \
    --set partition.alpha=1.0 \
    --set seed=0 \
    --set federation.num_rounds=100 \
    --set simulation.num_gpus_per_client=0.1 \
    --tag r100_feddiff_s0
```

`simulation.num_gpus_per_client=0.1` packs ten clients onto one card and is the only tuning for
the hardware. The runs also passed `aggregation.exclusion_rule=gap` and
`aggregation.gap_min=0.08`; both are now written into the config, so the file alone reproduces
the method and the two overrides are no longer needed.

One 100-round run is about five hours on an RTX 3090.

## Reproduce the results

### CIFAR-10, all methods

Eleven baselines plus the two FedAvg brackets. The command above with one config each:

```
cifar10n_feddiff        cifar10n_lfighter     cifar10n_foolsgold    cifar10n_fltrust
cifar10n_multikrum      cifar10n_fldetector   cifar10n_fedcorr      cifar10n_fednoro
cifar10n_krum           cifar10n_contra       cifar10n_median       cifar10n_trimmed_mean
cifar10n_fedavg_baseline      (undefended floor)
cifar10n_noattack_control     (no-attack ceiling)
```

FedDiff and LFighter are run on seeds 0 to 4; every other method on seed 0.

### Variants

| What | Added to the command above |
|---|---|
| Attacker ratio 5% | `--set populations.p1_benign=0.475 --set populations.p2_noisy=0.475 --set populations.p3_attacker=0.05` |
| Attacker ratio 10% | the same three at `0.45 / 0.45 / 0.10` |
| Attacker ratio 15% | the same three at `0.425 / 0.425 / 0.15` |
| Stealthy attacker | `--set attack.flip_rate=0.1723` |
| Other noise rungs | `--set data.cifar_n_variant=aggregate` (also `worst`) |
| Multi-pair attack | `--config configs/cifar10n_multiflip.yaml` |
| CIFAR-100N coarse | `--config configs/cifar100n_feddiff.yaml` or `configs/cifar100n_lfighter.yaml`, with the three population fields set explicitly |

All three population fields move together: they must sum to 1.

### Read the numbers out

```bash
# who each method excluded, P3 / P2 / P1
python scripts/exclusion_table.py --from-round 20 results/*r100_*

# FedDiff against LFighter, seed by seed
python scripts/showdown.py --feddiff 'results/*r100_feddiff_s*' \
                           --lfighter 'results/*r100_lfighter_s*'

# figures
python scripts/make_figures.py results/<run> --out figures/
```

Reporting windows: CIFAR-10 exclusion over rounds 20 to 50, accuracy and attack metrics over
41 to 50. CIFAR-100N exclusion over 20 to 100, metrics over 91 to 100.

Run directories are named by what they are: `r100_*` is CIFAR-10 at alpha 1.0,
`c100b_a1_*` is CIFAR-100N coarse at alpha 1.0.

## Layout

| Path | What |
|---|---|
| `feddiff/` | The package. `cli.py` is the entry point; `main.py` is a deprecated shim that forwards to it |
| `configs/` | One YAML per method. `_template.yaml` documents every field |
| `scripts/` | Analysis and plotting. Each script's docstring states what it does and how to call it |
| `results/` | One directory per run: manifest, per-round CSV, `signals/`, `client_registry.json` |
| `docs/` | `WORKLOG.md` is the running record; the dated files are session notes |
| `tests/` | Run with `pytest` from the repository root |
| `requirements.txt` | pip pins; `environment.yml` is the conda equivalent |

`python -m feddiff` refuses to start until every open configuration decision has a value, so no
FL hyperparameter is ever silently defaulted.

## Tracking

The per-round CSV under `results/` is the source of truth. Weights & Biases is a view on it and
never blocks a run; set `logging.wandb_mode: offline` to skip it entirely and sync later.
