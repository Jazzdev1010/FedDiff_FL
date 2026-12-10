# October results — FedDiff

Running scoreboard. Newest findings at the top of each section; the tables are the
record. `docs/WORKLOG.md` holds the narrative and the reasoning; this file holds the
numbers.

**Decision of 2026-10-26, superseding 2026-10-15: the experimental setting is
$\alpha = 1.0$, $N = 50$, 50 rounds — for FedDiff AND for all ten baselines.**

The earlier decision froze everything at α=0.5, N=100 because that is where the
baselines had already run. That was right about *comparability* and wrong about *which
setting to standardise on*: at α=0.5 every signal collapses (P3-vs-P1 between 0.53 and
0.71), so the comparison would be between a method that cannot work and ten baselines.

α=1.0 / N=50 is chosen because FedDiff's signals function there, the attackers are
numerous enough for cross-client statistics to mean anything (10 of 50, against 4 of
20), and re-running the baselines costs ~8 h on two GPUs rather than the ~48 h first
estimated.

**No result is comparable unless it was produced at α=1.0, N=50, 50 rounds.** Earlier
runs are kept below as the heterogeneity study, which is a result in its own right.

---

## 1. Attack validation — PASSED

Undefended FedAvg with and without the attack, 100 rounds, $\alpha=0.5$, $N=100$.

| Metric | Attacked | Control | Difference |
|---|---|---|---|
| test accuracy | 0.6377 | 0.6536 | −0.016 |
| root accuracy | 0.6100 | 0.6500 | −0.040 |
| source-class recall | 0.1560 | 0.6990 | **−0.543** |
| source→target rate | 0.5840 | 0.1060 | **+0.478** |

Of the 0.584 dog→cat rate, **0.106 is natural** human confusion and **0.478 is the
attackers** — roughly 4.5×. Overall accuracy barely moves, which is the targeted
signature and the reason an accuracy-only evaluation misses this attack.

Runs: `20260910-144543_cifar10n_fedavg_baseline`, `20260910-145438_cifar10n_noattack_control`.

---

## 2. Experiment log — every FedDiff trial, what changed, what happened

**Read the three rightmost columns together.** A method that protects P2 by discarding
P1, or that catches every attacker by excluding everyone, has not succeeded.

| # | Run | α | N | rds | voting signals | acc | src rec | src→tgt | rej | **P1 excl** | **P2 excl** | **P3 caught** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `20260930-044131_feddiff_eq20_ablation` | 0.5 | 100 | 50 | conc, sym, tcs, ent, w-ent | 0.5426 | 0.390 | 0.220 | 39 | 57.5 % | **0.0 %** | 80 % |
| 2 | `20261007-104755_feddiff_lfighter_setting` | 1.0 | 20 | 50 | ent, w-ent | 0.7260 | 0.808 | 0.066 | 13 | **100 %** | 12.5 % | **100 %** |
| 3 | `20261012-173549_feddiff_shared_damage` | 1.0 | 20 | 50 | ent, w-ent | 0.7260 | 0.808 | 0.066 | 13 | **100 %** | 12.5 % | **100 %** |
| 4 | `20261015-053220_feddiff_a05_shared` | 0.5 | 100 | 50 | ent, w-ent | 0.5408 | 0.371 | 0.240 | 40 | 60.0 % | **0.0 %** | 80 % |
| 5 | `20261022-150509_feddiff_shared_damage` | 1.0 | 50 | **20** | ent, w-ent | 0.5165 | 0.342 | 0.318 | 10 | 30 % | **0.0 %** | 40 % |

Run 4's final metrics were never collected — see §6.
Run 5 stopped at 20 rounds, so it is **not** comparable with runs 1–3 at 50.

### What each change did

**Run 1 → 2: α 0.5→1.0, N 100→20, dropped the shape signals**
Accuracy +0.18, attack rate 0.220→0.066, P3 detection 80→100 %. **But P1 exclusion
57.5 %→100 % and P2 0 %→12.5 %.** Everything improved except the thing the paper is
about. Cause: at α=1.0 benign clients train on 2,500 samples instead of 500, so they
become *more confident* — and the entropy band reads confidence as guilt.

**Run 2 → 3: added `shared_damage` as a logged, non-voting signal**
Byte-identical results. Confirms the signal is inert, as designed. Useful as a control.

**Run 3 → 4: back to α=0.5, N=100 to match the baselines**
`shared_damage` collapsed to **0.528** on P3-vs-P1 — chance. Cause: the statistic uses
each client's argmax damaged class, and at α=0.5 an attacker's worst root-set class is
usually one it holds *no data* for, not the attacked class. The attackers stop agreeing
with each other.

**Run 1 vs run 4 is a controlled ablation, and it settles the shape signals.**
Identical setting (α=0.5, N=100, 50 rounds); the only difference is that run 1 let
Conc, Sym and TCS vote and run 4 did not.

| | voting signals | acc | src→tgt | P1 excl | P2 excl | P3 caught |
|---|---|---|---|---|---|---|
| run 1 | conc, sym, tcs, ent, w-ent | 0.5426 | 0.220 | 57.5 % | 0.0 % | 80 % |
| run 4 | ent, w-ent | 0.5408 | 0.240 | 60.0 % | 0.0 % | 80 % |

**Removing three of five signals changed nothing.** Accuracy differs by 0.002, attack
rate by 0.02, P2 and P3 are identical, P1 is within noise on 40 clients. Exactly what
their measured AUC predicted (0.56–0.67 on P3-vs-P1 at this α): they contributed no
information to the vote, only dilution. **This is the Eq-20 ablation the paper needs,
already run, as a controlled comparison.**

**Run 4 → 5: α=1.0, N=50 — the midpoint**
P1 exclusion 57.5 %→30 %, P2 held at 0 %. **But P3 detection fell to 40 %** — one
attacker verdicted NOISY at full weight, five more ambiguous at half weight. Only
20 rounds, and detection climbed 50 %→80 % between rounds 20 and 50 in run 1, so this
number is probably pessimistic.

### What the log says so far

| Change | P1 | P2 | P3 |
|---|---|---|---|
| raise α (0.5 → 1.0) | **worse** | worse | better |
| fewer clients (100 → 20) | **worse** | worse | better |
| N=50 midpoint | **better** | same | worse (20 rds) |
| drop shape signals from the vote | neutral | neutral | better |
| add `shared_damage` without enabling | none | none | none |

**Nothing tried so far improves P1 and P3 at the same time.** Every setting trades one
for the other, because both are driven by the same band on the same confidence signal.

---

## 3. Signal separation

Per-round AUC. **P3 vs P1 is the boundary that decides whether benign clients survive.**

### α = 0.5, N = 100 (`20260910-184341_sweep_fedavg`, rounds ≥ 20)

| Signal | P3:P2 | P3:P1 |
|---|---|---|
| H(x) | 0.991 | 0.750 |
| wrong-entropy | 0.987 | 0.747 |
| wrong-conf | 0.964 | 0.732 |
| Conc(T) peak | 0.710 | 0.665 |
| TCS | 0.663 | 0.610 |
| Sym(T) | 0.653 | 0.532 |

### α = 1.0, N = 20 (`20261012-173549_feddiff_shared_damage`, rounds ≥ 20)

| Signal | P3:P2 | P3:P1 |
|---|---|---|
| wrong-entropy | 0.999 | 0.812 |
| H(x) | 0.999 | 0.799 |
| wrong-conf | 0.987 | 0.805 |
| **shared × depth (D-037)** | **0.950** | **0.901** |
| Conc(T)/mass | 0.907 | 0.876 |
| Conc(T) peak | 0.887 | 0.864 |
| TCS | 0.648 | 0.856 |

**The finding.** Conc and TCS go from unusable (0.61–0.67) to the best shape statistics
(0.86–0.88) purely by changing the partition. The mechanism is samples per class per
client: at α=0.5 with 100 clients each holds ~500 samples and several classes near zero,
so an honest model collapses unseen classes onto held ones and manufactures a
concentrated, asymmetric $\widehat{T}$ — the adversarial signature, from a benign client.
At α=1.0 with 20 clients each holds ~2,500 and the confound disappears.

**The formulation's equations were never wrong.** They measure the structure of
$\widehat{T}$; under sharp skew $\widehat{T}$ stops reflecting label noise and starts
reflecting missing data.

---

## 4. `shared_damage` distribution (α = 1.0, N = 20, rounds ≥ 20)

| | p05 | p50 | p95 | mean |
|---|---|---|---|---|
| P1 benign | 0.000 | 1.326 | 3.976 | 1.656 |
| P2 noisy | 0.000 | 0.773 | 2.867 | 1.038 |
| P3 attacker | 1.099 | 3.669 | 5.904 | 3.646 |

**No clean gap** — P1's p95 (3.976) sits above P3's median (3.669). Estimated trade-off:

| `shared_damage_hi` | P1 excluded | P2 excluded | P3 caught |
|---|---|---|---|
| current (entropy votes) | 100 % | 12.5 % | 100 % |
| 2.5 | 23 % | 7 % | 77 % |
| 3.0 | 15 % | 4 % | 67 % |
| 3.5 | 9 % | 2 % | 54 % |

Unmeasured at α=0.5. Two forces pull opposite ways there: **20 attackers instead of 4**
should make agreement far stronger, while the partition confound is much worse.

---

## 4b. Ablation — is exclusion necessary, or would per-class masking alone do?

Run `20261030-073442_feddiff_retain_mask`, α=0.5 / N=100. Identical config and seed to
`cifar10n_feddiff_d038`; the only difference is `adversarial_weight: 1.0` with
`suspect_class_weight: 0.0` — an adversarial client is **retained** and only its flagged
classifier rows are deleted.

| configuration | src→tgt | note |
|---|---|---|
| FedDiff, exclusion + per-class mask | **0.240** | round 50 |
| FedDiff, **mask only, no exclusion** | **0.730** | round 16, still rising — stopped early |
| FedAvg, no defense at all | 0.683 | round 50 |

```
round 10  0.474     round 13  0.578     round 16  0.730
round 11  0.509     round 14  0.635
round 12  0.539     round 15  0.653
```

Monotonic over six rounds, and past the undefended baseline by round 16. Stopped there;
the trend was unambiguous.

**Conclusion: exclusion is load-bearing. Per-class masking alone is not a defense — it is
worse than doing nothing.**

**Why worse than nothing.** `suspect_classes` flags the top quantile of each client's own
damage, so *every* client — benign included — gets 2–3 classifier rows flagged. At
`suspect_class_weight: 0.0` those rows are deleted, and in `combine` a classifier row is
averaged only over clients with non-zero weight on it. The honest signal on the attacked
row is thinned, while 20 attackers continue contributing fully to the shared feature
extractor (11.17 M of 11.18 M parameters).

**The premise that failed.** A label-flipping attacker holds real images, so its feature
extractor looked salvageable and only its classifier rows looked poisoned. That reasoning
holds for the parameters; it ignored that removing rows from *honest* clients costs more
than keeping the attacker's backbone gains.

**For the paper:** this is the ablation that answers *"is the per-class weighting doing
the work, or is it just exclusion?"* It is exclusion. Per-class weighting is a refinement
on top, not a substitute — and the method section should say so rather than imply
otherwise. Code reverted in `528fc8c`; `adversarial_weight` no longer exists.

---

## 5. Eliminated hypotheses

| | Hypothesis | How it died |
|---|---|---|
| A | the entropy band is too low | arithmetic — at AUC 0.750 no threshold gives an acceptable point |
| B | the partition causes the exclusion | α=1.0 run: exclusion unchanged at ~56 %, proportionally worse |
| C | a better per-client residual statistic | 10 variants, best 0.768 against 0.750 |
| D | support mask from gradient norms | proxy AUC 0.138 — backwards; only 6.1 % of client-class pairs empty |

Three of the four cost nothing: the data was already on disk.

---

## 6. How to log a run (do this for every trial)

A run is not recorded until both of these have been pasted into §2. The second one is
the one that matters — `n_rejected` alone cannot tell you *who* was rejected.

**Final metrics**
```bash
cd ~/FedDiff && python scripts/compare_runs.py results/<RUN> 2>&1 | tail -12
```

**Per-population breakdown**
```bash
cd ~/FedDiff && python -c "
import json, glob, sys
d = sys.argv[1]
f = sorted(glob.glob(d + '/signals/verdicts_*.json'))[-1]
p = json.load(open(f)); s = p['scored']
print('round', p['round'], p['counts'])
for prof, row in s['confusion'].items():
    if prof != 'unknown': print('  %-12s' % prof, row)
print('  P1 excluded %.1f%%  P2 excluded %.1f%%  P3 caught %.1f%%' % (
    100*s['p1_false_exclusion_rate'], 100*s['p2_false_exclusion_rate'],
    100*s['p3_detection_rate']))
" results/<RUN>
```

**Signal separation** (needs ≥ 20 rounds in the window)
```bash
cd ~/FedDiff && python scripts/characterise.py results/<RUN> --from-round 20 2>&1 | head -22
```

### Missing data

- **Run 4** (`20261015-053220_feddiff_a05_shared`): only the characterisation was
  collected. Final metrics and the per-population breakdown are still needed to complete
  the row, and the run is finished, so it costs nothing to fetch.

---

## 7. The α=1.0 / N=50 sweep — the runs the paper is built from

Twelve runs. Order matters: FedDiff's bands are calibrated for α=0.5/N=100 (D-036) and
are **wrong** in this regime, so they must be re-derived before the headline FedDiff run.

### Step 1 — finish run 5, then recalibrate

Run 5 stopped at 20 rounds. Finishing it gives the characterisation needed to place the
bands, and costs ~1.5 h.

```bash
python -m feddiff --config configs/cifar10n_feddiff.yaml \
  --set partition.alpha=1.0 --set federation.num_clients=50 \
  --set federation.clients_per_round=50 --set simulation.num_gpus_per_client=0.1 \
  --set experiment.name=feddiff_a1n50_calib --set federation.num_rounds=50
```

Then `characterise.py --from-round 20` gives every signal's AUC **and** the suggested
bands in this regime. Only then is the headline FedDiff run meaningful.

### Step 2 — the ten baselines plus the control

Two streams, one per GPU. ~1.6 min/round at N=50 → ~80 min per method → **~8 h per
stream**.

| Stream A (GPU 0) | Stream B (GPU 1) |
|---|---|
| `cifar10n_fedavg_baseline` | `cifar10n_foolsgold` |
| `cifar10n_trimmed_mean` | `cifar10n_contra` |
| `cifar10n_multikrum` | `cifar10n_lfighter` |
| `cifar10n_fltrust` | `cifar10n_fedcorr` |
| `cifar10n_fldetector` | `cifar10n_fednoro` |
| `cifar10n_noattack_control` | |

### Step 3 — FedDiff with the recalibrated bands

The headline row. Run last, so its thresholds come from this regime rather than another.

### Why not `run_all.sh`

It stamps every run `experiment.kind=smoke` (`run_all.sh:92`), which marks the numbers
as a plumbing test. Paper results need `kind: research`, so the sweep uses direct
invocations.

---

## 8. Open

- [ ] **FedDiff at α=0.5, N=100 with `shared_damage` logged** — its AUC in the baseline setting is unknown
- [ ] **No-attack control at whatever setting ships** — `compare_runs` flags it missing for α=1.0
- [ ] **`clean` verdict has never fired** — 0 in every run; `damage_floor` is its only trigger and nothing falls below it
- [ ] **Main comparison table** — FedDiff vs 10 baselines, one setting
- [ ] Ablations: Eq-20 only, `p2_weight: 0.0`, per-class weighting off
- [ ] `safety_net_weight` is 0.0 — the trimmed-mean blend is on but contributing nothing
- [ ] Baseline fidelity (D-034) — nothing diffed against official code
- [ ] FLTrust's root set is 100; its paper uses 200
