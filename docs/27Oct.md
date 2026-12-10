# 2026-10-27 — per-client weight logging (D-038)

Change log for today, written so it can be reversed. Each section says what changed,
why, how it was verified, and how to undo it.

---

## Why today's change

The comparison table was assembled and one column could not be filled:

| Method | test acc | src→tgt | rejected | **P2 excluded** |
|---|---|---|---|---|
| FedDiff | 0.5408 | 0.2400 | 40 | 0.0 % |
| LFighter | 0.5182 | 0.1230 | 24 | **unknown** |
| FoolsGold | 0.5148 | 0.2360 | 19 | **unknown** |
| FedNoRo | 0.5177 | 0.7720 | 41 | **unknown** |
| Krum | 0.2504 | 0.0000 | 99 | **unknown** |

`rejected` is a count. **The headline claim of the paper — that existing defenses
discard honest-but-noisy clients — had no numbers behind it for any baseline.**
FedNoRo discarding 41 when only 20 are adversarial is either the strongest evidence
here or nothing at all, and the runs could not tell those apart.

Cause: only FedDiff wrote `signals/verdicts_*.json`. Baselines produce a weight, not a
verdict, so nothing recorded *which* clients they dropped.

---

## What changed

### 1. `feddiff/profiler/ternary.py` — new `score_weights_against_truth`

Companion to the existing `score_against_truth`. That one needs a ternary verdict; this
one keys on the aggregation **weight**, which every strategy produces.

Returns the same headline fields — `p1_false_exclusion_rate`,
`p2_false_exclusion_rate`, `p3_detection_rate` — plus `mean_share`.

**Why `mean_share`:** several baselines down-weight rather than reject. A method leaving
P2 clients a tenth of their fair share has not retained them, and a yes/no on
weight > 0 would hide precisely the behaviour this project predicts for similarity-based
defenses.

Placed in `ternary.py` rather than `strategies.py` deliberately — it is pure NumPy, and
`strategies.py` imports `flwr`, which makes anything inside it untestable on the laptop.

### 2. `feddiff/federated/strategies.py` — `_write_client_weights`

In `FedDiffBase`, so **every** strategy inherits it. Writes
`signals/weights_NNNN.json` each round:

```json
{"round": 42, "method": "foolsgold", "n_excluded": 19,
 "clients": [{"client_id": 0, "weight": 1.0, "share": 0.0123,
              "n_examples": 500, "excluded": false}, ...],
 "scored": {"p2_false_exclusion_rate": 0.0, ...}}
```

Called from `aggregate_fit` immediately after the weights are final. Diagnostic only:
the registry is read **after** the decision and never feeds back into it, and a missing
or malformed registry costs the scored block and nothing else.

### 3. `scripts/exclusion_table.py` — new

Reads those files across runs and prints the comparison:

```
method           P2 excl   P1 excl   P3 caught   excl/rd  P2 share  run
feddiff             0.0%      0.0%      100.0%      20.0      0.10  runB
foolsgold          50.0%      0.0%       75.0%      35.0      0.50  runA
```

Runs predating D-038 are listed as missing rather than silently omitted.

### 4. `DECISIONS.md` — D-038 recorded

---

## Verification (before any GPU time)

Synthetic weight vectors matching what real defenses produce:

| pattern | P1 excl | P2 excl | P3 caught |
|---|---|---|---|
| perfect defense | 0 % | 0 % | 100 % |
| **krum, keeps 1 of 100** | 97.5 % | **100 %** | 100 % |
| fedavg, rejects nobody | 0 % | 0 % | 0 % |
| similarity-style | 0 % | 50 % | 75 % |

Down-weighting check: a defense giving P2 a tenth of its share reports
`P2 excluded 0.0 %` but `mean_share` ratio **10.0×** — the column does its job.

Edge cases pass: all-zero weights, a single client, everything excluded but one.
No import cycle (`ternary.py` imports nothing from `federated/`). Whole package parses.

---

## What this does NOT change

- No verdict, band, threshold or weight used in any decision
- No existing signal
- FedDiff's own `verdicts_*.json` is untouched — `weights_*.json` is additional
- A run made today should reproduce a run made yesterday, metric for metric

Purely additive: one more file per round, ~30 KB per 50-round run at 100 clients.

---

## How to undo

```bash
git log --oneline -3          # find the sha for "per-client weight logging (D-038)"
git revert <sha>
git push
```

By file, if reverting by hand:

```
feddiff/profiler/ternary.py        score_weights_against_truth
feddiff/federated/strategies.py    _write_client_weights, its call, one import
scripts/exclusion_table.py         delete
DECISIONS.md                       D-038
```

Nothing depends on any of it. Leaving it in place while ignoring the output changes no
result.

---

## What it costs, and what it unblocks

**Costs:** every baseline must be re-run. The information was never written and cannot
be reconstructed. Ten methods × 50 rounds — about 15 h at α = 0.5 / N = 100, or ~8 h
split across the two GPUs.

**Unblocks:** the P2 false-exclusion column for every method in the comparison table —
which is the paper's central claim, and currently has no numbers behind it.

---

## Next

1. Push, pull on the server
2. One short smoke run to confirm `weights_*.json` appears for a non-FedDiff method
3. Re-run the ten baselines
4. `scripts/exclusion_table.py` across all of them → the table the paper needs
