# Noise Formulation

**Differentiating Natural Label Noise from Label-Flipping Attack Noise**

> This document reproduces the researcher's original formulation as given, with the LaTeX
> cleaned up for readability. The five formulations, their properties and their equations are
> unchanged in content. Sections 6 and 7 are additions: a symbol table and a hyperparameter
> table, so every quantity can be pointed at during a walkthrough. Section 8 records three
> issues to be aware of when presenting it — none of them contradict the formulation.

---

## Part 1 — The ground setting: what is a label, and when does it break?

Start from the most basic supervised learning setup. You have a dataset of $n$ samples:

$$\mathcal{D} = \{(x_i, y_i^*)\}_{i=1}^{n}, \qquad x_i \in \mathbb{R}^d, \qquad y_i^* \in \mathcal{Y} = \{1, 2, \ldots, C\}$$

Here $y_i^*$ is the **true latent label** — what the correct class really is. In practice, what
you observe is not $y_i^*$ but a **received label** $\tilde{y}_i$, which may or may not equal
$y_i^*$. So the dataset you actually train on is:

$$\tilde{\mathcal{D}} = \{(x_i, \tilde{y}_i)\}_{i=1}^{n}$$

The **label noise indicator** for sample $i$ is:

$$\eta_i = \mathbb{1}[\tilde{y}_i \neq y_i^*]$$

The overall **noise rate** is:

$$\rho = \frac{1}{n} \sum_{i=1}^{n} \eta_i$$

This is the shared starting point across all noise types. The crucial question this research
asks is: **why** is $\tilde{y}_i \neq y_i^*$, and does the reason matter? The answer is that it
matters enormously, and the reason is encoded in the *structure* of how $\tilde{y}_i$ was
generated from $y_i^*$.

---

## Formulation 1 — The label transition matrix: the universal language of noise

The single most important mathematical object for understanding label noise is the **label
transition matrix** $T \in [0,1]^{C \times C}$, where each entry is:

$$T_{jk} = P(\tilde{y} = k \mid y^* = j)$$

This says: given that the true class is $j$, what is the probability that the received label is
$k$? Each row sums to one:

$$\sum_{k=1}^{C} T_{jk} = 1 \quad \text{for all } j$$

The **diagonal** entries $T_{jj} = P(\tilde{y} = j \mid y^* = j)$ represent the probability of a
correct label. The **off-diagonal** entries $T_{jk}$ for $j \neq k$ represent label flip
probabilities.

**Why this is the right language.** The transition matrix $T$ is the *fingerprint* of the noise
generation process. It captures everything about which classes are confused with which, and at
what rate. Both natural noise and adversarial noise can be fully described by $T$, but they
produce qualitatively different $T$ matrices — which is the core of this research.

In the clean case $T = I$ (the identity matrix), meaning every label is received correctly.

The received label distribution relates to the true label distribution through $T$:

$$P(\tilde{y} = k) = \sum_{j=1}^{C} P(y^* = j) \cdot T_{jk}$$

This is the standard **forward model** of label noise (Patrini et al., 2017), and it is the
mathematical foundation that methods like Confident Learning use to estimate noise rates.

---

## Formulation 2 — Natural label noise: structure of the unintentional flip

Natural label noise arises from human annotator error, ambiguity in the data, sensor noise, or
crowdsourcing disagreements. It is **unintentional**, and this intent-free origin gives it a
specific mathematical character.

### Class-conditional symmetric noise

The most studied form:

$$
T_{jk}^{\text{nat}} =
\begin{cases}
1 - \rho & \text{if } k = j \\[4pt]
\dfrac{\rho}{C - 1} & \text{if } k \neq j
\end{cases}
$$

Each wrong class receives equal flip probability $\rho / (C-1)$. In matrix form:

$$T^{\text{nat}} = (1-\rho)\, I + \frac{\rho}{C-1}\left(\mathbf{1}\mathbf{1}^\top - I\right)$$

where $\mathbf{1}$ is the all-ones vector and $I$ is the identity matrix.

### Instance-dependent noise

A more realistic generalisation, where the flip probability depends on both the true label and
the feature of the sample — the closer a sample is to a class boundary, the more likely it is to
be mislabelled:

$$P(\tilde{y}_i = k \mid y_i^* = j, x_i) = T_{jk}(x_i)$$

Here the transition matrix is sample-specific: $T(x_i)$ varies per sample, but the general
structure is that **ambiguous samples** (those near decision boundaries) have higher off-diagonal
values, while clear-cut samples have $T(x_i) \approx I$.

### Key properties of $T^{\text{nat}}$

1. **Near-symmetry.** $T_{jk}^{\text{nat}} \approx T_{kj}^{\text{nat}}$ — errors between classes
   tend to be roughly mutual. If cats are confused with dogs, dogs are similarly confused with cats.
2. **Sparseness of large off-diagonal entries.** Most $T_{jk}^{\text{nat}}$ are small. Only
   semantically similar class pairs have notably higher confusion.
3. **No dominant target class.** No single target class $k$ receives a disproportionate share of
   flips from all other classes.
4. **Temporal inconsistency.** In FL, a human annotator's errors are random round to round. The
   matrix $T^{\text{nat}}$ computed from client $m$ in round $t$ and round $t+1$ will not be
   strongly correlated.

### The symmetry measure

$$\mathrm{Sym}(T) = \frac{1}{C(C-1)} \sum_{j \neq k} \left| T_{jk} - T_{kj} \right|$$

For natural noise $\mathrm{Sym}(T^{\text{nat}}) \approx 0$. For adversarial noise this value
grows substantially, because attacks are **directional**.

---

## Formulation 3 — Adversarial label-flipping noise: structure of the intentional flip

Label-flipping attack noise is **intentional**. The attacker's objective is to choose *which*
samples to flip and *where* to flip them, in order to maximise model damage or enforce a specific
misclassification. This objective introduces structure into $T$ that natural noise cannot produce.

The attacker controls a poisoned training set $\tilde{\mathcal{D}}^{\text{adv}}$ and selects a
**targeted flip**: choosing a source class $s$ and a target class $t$, then flipping as many
samples from class $s$ to class $t$ as possible. This produces a targeted transition matrix:

$$
T_{jk}^{\text{adv}} =
\begin{cases}
1 - \rho & \text{if } k = j \text{ and } j \neq s \\[3pt]
\rho & \text{if } j = s,\ k = t \\[3pt]
0 & \text{otherwise (for the attacked class)}
\end{cases}
$$

This is the **asymmetric, concentrated** pattern: one off-diagonal entry $T_{st}^{\text{adv}}$ is
very large while all others remain near zero.

### The objective that produces this structure

Following BadLabel's framing:

$$\max_{Y' \,:\, \frac{1}{n}\sum_i \mathbb{1}[y_i' = y_i^*] = 1-\rho} \;\; \mathbb{E}_{f \in \mathcal{F}} \;\; \frac{1}{n} \sum_{i=1}^n \ell\left(y_i',\, f(x_i)\right)$$

The attacker maximises the expected loss of the classifier over the hypothesis space, subject to
flipping exactly a $\rho$ fraction of labels. The solution to this optimisation is **not** a
random selection of samples — it specifically targets the samples where the loss gradient with
respect to the label is largest, which are the samples far from the decision boundary with high
model confidence.

### Key properties of $T^{\text{adv}}$

1. **Asymmetry.** $T_{st}^{\text{adv}} \gg T_{ts}^{\text{adv}}$ — the attacker flips from source
   to target, not vice versa.
2. **Concentration.** One or a few off-diagonal entries dominate; the matrix is sparse in the
   off-diagonal sense but with *one large entry* rather than many small ones.
3. **A dominant target class.** A single target class $t$ receives far more flips than any other class.
4. **Temporal stability.** The attacker's strategy is consistent. In FL, the poisoned client
   applies the same flipping strategy round after round, so $T^{\text{adv}}$ computed in round
   $t$ is highly correlated with round $t+1$.

---

## Formulation 4 — The unified generative model: one framework for both

To formally handle both noise types in a single framework, model the received label
$\tilde{y}_i$ as coming from a **mixture generation process** with a hidden origin variable
$o_i \in \{\text{nat}, \text{adv}\}$:

$$
\tilde{y}_i \sim
\begin{cases}
\mathrm{Cat}\!\left(T^{\text{nat}}_{y_i^*,\,\cdot}\right) & \text{if } o_i = \text{nat}, \text{ with probability } \pi^{\text{nat}} \\[5pt]
\mathrm{Cat}\!\left(T^{\text{adv}}_{y_i^*,\,\cdot}\right) & \text{if } o_i = \text{adv}, \text{ with probability } \pi^{\text{adv}}
\end{cases}
$$

where $\mathrm{Cat}(\cdot)$ denotes a categorical draw from the row of the transition matrix,
$\pi^{\text{nat}} + \pi^{\text{adv}} \leq 1$ (with $1 - \pi^{\text{nat}} - \pi^{\text{adv}}$
being the **clean fraction**), and $o_i$ is the unobserved variable this research wants to infer.

The **marginal observed noise distribution** is:

$$T^{\text{obs}}_{jk} = \pi^{\text{nat}} T^{\text{nat}}_{jk} + \pi^{\text{adv}} T^{\text{adv}}_{jk}$$

### Why this formulation matters

Existing methods treat $T^{\text{obs}}$ as if it came from a **single** source — either
all-natural (LNL methods like DivideMix) or all-adversarial (FL defense methods like LFighter).
This research models $T^{\text{obs}}$ as a **mixture**, and the goal is to *decompose* it:
estimate $\pi^{\text{nat}}$, $\pi^{\text{adv}}$, $T^{\text{nat}}$ and $T^{\text{adv}}$
separately, then classify each client's noise as predominantly one or the other.

### The decision criterion

$$
\hat{o} = \mathrm{NoiseDec}(T^{\text{obs}}) =
\begin{cases}
\text{natural} & \text{if } \mathrm{Sym}(T^{\text{obs}}) < \tau_s \text{ and } \mathrm{Conc}(T^{\text{obs}}) < \tau_c \\[3pt]
\text{adversarial} & \text{if } \mathrm{Sym}(T^{\text{obs}}) \geq \tau_s \text{ or } \mathrm{Conc}(T^{\text{obs}}) \geq \tau_c \\[3pt]
\text{ambiguous} & \text{otherwise}
\end{cases}
$$

where

$$\mathrm{Sym}(T) = \frac{1}{C(C-1)}\sum_{j\neq k}\left|T_{jk}-T_{kj}\right| \qquad\text{(directional asymmetry)}$$

$$\mathrm{Conc}(T) = \max_{j\neq k} T_{jk} \qquad\text{(concentration of the dominant off-diagonal entry)}$$

---

## Formulation 5 — Temporal transition consistency: the FL-specific signal

In the federated setting, the above analysis is done **per client, per round**. Let $T_m^{(t)}$
denote the empirically estimated label transition matrix of client $m$ at training round $t$.
This can be estimated from the client's local gradient pattern, or from the model's predicted
label distribution on that client's data.

For **natural noise**, $T_m^{(t)}$ is driven by random annotator error and varies across rounds:

$$\mathbb{E}\left[\cos\text{-sim}\left(T_m^{(t)},\, T_m^{(t+1)}\right)\right]_{\text{natural}} \approx 0 \qquad \text{(low temporal consistency)}$$

For **adversarial label flipping**, the attacker applies the same strategy every round to
maintain the attack's effect, so the matrix is stable:

$$\mathbb{E}\left[\cos\text{-sim}\left(T_m^{(t)},\, T_m^{(t+1)}\right)\right]_{\text{adversarial}} \approx 1 \qquad \text{(high temporal consistency)}$$

Formally, the **temporal consistency score** for client $m$ over $R$ rounds:

$$\mathrm{TCS}(m) = \frac{1}{R-1} \sum_{t=1}^{R-1} \frac{\left\langle \mathrm{vec}\!\left(T_m^{(t)}\right),\, \mathrm{vec}\!\left(T_m^{(t+1)}\right) \right\rangle}{\left\| \mathrm{vec}\!\left(T_m^{(t)}\right) \right\| \cdot \left\| \mathrm{vec}\!\left(T_m^{(t+1)}\right) \right\|}$$

where $\mathrm{vec}(\cdot)$ flattens the matrix to a vector. A high TCS (near 1) indicates
adversarial flipping; a low TCS (near 0) indicates natural random noise.

**This is the FL-specific discriminator this research uniquely contributes**, since neither
DivideMix (centralised) nor BadLabel (single-round) uses temporal cross-round information about
transition stability.

---

## 6. Symbol table

Every quantity in the formulation, in the order introduced.

| Symbol | Type | Meaning |
|---|---|---|
| $n$ | integer | Number of samples (per client, in the FL setting) |
| $d$ | integer | Input feature dimension |
| $C$ | integer | Number of classes. 10 for CIFAR-10, 100 for CIFAR-100 |
| $x_i$ | $\mathbb{R}^d$ | Input features of sample $i$ |
| $y_i^*$ | $\{1..C\}$ | **True latent label**. Unobserved by the FL server |
| $\tilde{y}_i$ | $\{1..C\}$ | **Received label** — what the client actually trains on |
| $\eta_i$ | $\{0,1\}$ | Noise indicator for sample $i$ |
| $\rho$ | $[0,1]$ | Noise rate — fraction of labels that are wrong |
| $T$ | $[0,1]^{C\times C}$ | Label transition matrix, rows sum to 1 |
| $T_{jj}$ | $[0,1]$ | Probability of a correct label for true class $j$ |
| $T_{jk},\,j\neq k$ | $[0,1]$ | Flip probability from true class $j$ to received class $k$ |
| $I$ | $C\times C$ | Identity matrix — the clean case, $T = I$ |
| $\mathbf{1}$ | $\mathbb{R}^C$ | All-ones vector |
| $T(x_i)$ | $[0,1]^{C\times C}$ | Sample-specific transition matrix (instance-dependent noise) |
| $s$ | $\{1..C\}$ | **Source class** — what the attacker flips *from* |
| $t$ | $\{1..C\}$ | **Target class** — what the attacker flips *to* |
| $t$ (superscript) | integer | Round index. Note the collision with target class — see §8.3 |
| $m$ | integer | Client index |
| $R$ | integer | Total number of rounds |
| $\ell(\cdot,\cdot)$ | $\mathbb{R}$ | Per-sample loss |
| $f$, $\mathcal{F}$ | function, set | Classifier and hypothesis space |
| $o_i$ | $\{\text{nat},\text{adv}\}$ | **Hidden origin variable** — the thing being inferred |
| $\pi^{\text{nat}}$ | $[0,1]$ | Mixture weight of natural noise |
| $\pi^{\text{adv}}$ | $[0,1]$ | Mixture weight of adversarial noise |
| $1-\pi^{\text{nat}}-\pi^{\text{adv}}$ | $[0,1]$ | Clean fraction |
| $T^{\text{obs}}$ | $[0,1]^{C\times C}$ | Observed (mixed) transition matrix |
| $\mathrm{Sym}(T)$ | $[0,1]$ | Directional asymmetry measure |
| $\mathrm{Conc}(T)$ | $[0,1]$ | Concentration — largest off-diagonal entry |
| $\mathrm{TCS}(m)$ | $[-1,1]$ | Temporal consistency score for client $m$ |

---

## 7. Hyperparameters

Quantities that must be **chosen**, not derived. This is the list to have ready when asked
"what did you tune?"

### 7.1 From the formulation

| Hyperparameter | Range | Role | How to set | Status |
|---|---|---|---|---|
| $\tau_s$ | $[0,1]$ | Symmetry threshold. Above it, noise is judged directional and therefore adversarial | Calibrate on the P1/P2/P3 separation report; sweep as a sensitivity analysis | **not yet set** — $\mathrm{Sym}$ not implemented |
| $\tau_c$ | $[0,1]$ | Concentration threshold. Above it, damage is judged targeted | Same | **not yet set** — concentration *is* implemented, threshold not calibrated |
| $\tau_{\text{TCS}}$ | $[-1,1]$ | Implied by Formulation 5 but not written explicitly. Above it, a client's transition pattern is judged stable, hence adversarial | Same | **not yet set** — TCS not implemented |
| $R$ window | integer | How many rounds TCS averages over. The formulation uses all $R$; a sliding window is the practical variant | Short window reacts faster, long window is less noisy | open |

### 7.2 Experimental parameters (fixed by decision, not tuned)

| Parameter | Value | Where set |
|---|---|---|
| $C$ | 10 (CIFAR-10) / 100 (CIFAR-100) | `model.num_classes` |
| $s \to t$ | 5 (dog) $\to$ 3 (cat) | `attack.source_class`, `attack.target_class` |
| $\rho$ for attackers | 1.0 of source-class samples | `attack.flip_rate` |
| $\rho$ for natural noise | ~0.1723 (CIFAR-10N `random1`) | `data.cifar_n_variant` |
| $\pi^{\text{adv}}$ (client level) | 0.20 | `populations.p3_attacker` |
| $\pi^{\text{nat}}$ (client level) | 0.40 | `populations.p2_noisy` |
| clean fraction | 0.40 | `populations.p1_benign` |
| Clients $M$ | 100, full participation | `federation.num_clients` |
| Rounds $R$ | 100 | `federation.num_rounds` |
| Warm-up before profiling | 5 rounds | `aggregation.warmup_rounds` |
| Non-IID skew | Dirichlet $\alpha = 0.5$ | `partition.alpha` |
| Root set size | 100 samples, class-balanced | `root_set.size` |

Note the mixture weights $\pi$ are realised at the **client** level here (a client is entirely
natural-noisy or entirely adversarial), not at the sample level as Formulation 4 permits. That is
a deliberate simplification and matches how FL defenses are evaluated in the literature.

---

## 8. Notes for presenting this

Three things worth being ready for. None of them contradict the formulation.

### 8.1 The `ambiguous` branch is unreachable as written

In the $\mathrm{NoiseDec}$ rule, the first two conditions are logical complements:

- natural requires $\mathrm{Sym} < \tau_s$ **and** $\mathrm{Conc} < \tau_c$
- adversarial requires $\mathrm{Sym} \geq \tau_s$ **or** $\mathrm{Conc} \geq \tau_c$

Together these cover every case, so `otherwise` is never reached and the rule is effectively
**binary**. To make the third class real, the middle band needs its own explicit condition — for
example two-sided thresholds:

$$
\hat{o} =
\begin{cases}
\text{natural} & \text{if } \mathrm{Sym} < \tau_s^{\text{lo}} \text{ and } \mathrm{Conc} < \tau_c^{\text{lo}} \\
\text{adversarial} & \text{if } \mathrm{Sym} \geq \tau_s^{\text{hi}} \text{ or } \mathrm{Conc} \geq \tau_c^{\text{hi}} \\
\text{ambiguous} & \text{otherwise}
\end{cases}
$$

This matters because the ternary decision *is* the contribution, so the rule that produces it
should visibly have three outcomes.

### 8.1b What Formulation 4 claims, after D-031

Formulation 4 states two separate things, and only one of them is a contribution of this work.

**The mixture is motivation.** $T^{\text{obs}} = \pi^{\text{nat}} T^{\text{nat}} + \pi^{\text{adv}} T^{\text{adv}}$
is what makes the gap visible: LNL methods assume $\pi^{\text{adv}} = 0$, FL defenses assume
$\pi^{\text{nat}} = 0$, and neither assumption holds in a real federation. Present it as the
framing.

**$\mathrm{NoiseDec}$ is the contribution.** The classification of a client's noise from
$\mathrm{Sym}$, $\mathrm{Conc}$ and $\mathrm{TCS}$ is what is implemented and what is measured.

**Nothing estimates $\pi^{\text{nat}}$, $\pi^{\text{adv}}$, $T^{\text{nat}}$ or $T^{\text{adv}}$
separately, and nothing will.** Do not write "we decompose the mixture". Decomposition would
have to run on $\hat{T}$ rather than $T$ (see 8.2), which makes it a second research problem;
it is future work, not a limitation.

**Origin is per-client, not per-sample.** The formulation writes $o_i$ over samples. The
implementation assigns a profile to each *client*, and $\pi^{\text{nat}} = 0.4$,
$\pi^{\text{adv}} = 0.2$ are the population fractions of D-015 — configured and known to the
evaluator, never inferred. This is the right granularity for FL detection, since the decision
being made is which clients to keep, but the text must say so rather than leaving $\pi$
looking like an estimated quantity.

### 8.1c How the noise is actually generated, after D-032

No transition matrix is constructed anywhere in the data layer. Both populations are produced
directly:

| Population | Generation | Relation to the formulation |
|---|---|---|
| **P1 benign** | clean CIFAR-10 labels | $T = I$ |
| **P2 honest-noisy** | **CIFAR-10N `random1` human labels, verbatim** (~17.23 %, one annotator) | an *empirical* $T^{\text{nat}}$ — real annotator confusion, not a model of it |
| **P3 adversarial** | deterministic relabel of every dog(5) as cat(3) | $T^{\text{adv}}$ with $T[5,3] = 1$, identity elsewhere — the extreme corner of Formulation 3 |

Using real human labels rather than sampling $\mathrm{Cat}(T^{\text{nat}}_{y^*,\cdot})$ is
deliberate and defensible: it is the structure Formulation 2 describes, obtained rather than
assumed, and it matches how FedCorr and FedNoRo use CIFAR-N so the FNLL comparison is
like-for-like.

Two costs to state in the paper. The P2 noise rate **cannot be swept** — it is whatever
`random1` contains, with only the coarse ladder of annotator sets (~9–40 %) available as an
alternative. And $T^{\text{nat}}$ is **never ground truth**: it can be measured post hoc from
the CIFAR-10N labels against the clean ones, but it was not set, so no experiment can report
that the detector held while the natural transition structure was varied.

### 8.2 $T$ is not directly estimable by the FL server

$T_{jk} = P(\tilde{y}=k \mid y^*=j)$ is conditioned on $y^*$, which the server never observes —
it sees no client data at all. Formulation 5 acknowledges this ("estimated from the client's
local gradient pattern, or from the model's predicted label distribution"), and both of those are
proxies rather than $T$ itself.

The route currently implemented measures $T$'s **effect** on data where $y^*$ *is* known: the
server's clean root set. $\mathrm{Conc}$ and the dominant target class follow directly from the
resulting per-class vector, and $\mathrm{Sym}$ can be read off the per-client confusion matrix on
that set. Same quantities, obtainable path.

### 8.3 Symbol collision on $t$

$t$ is used for both the **target class** (Formulations 3, 4) and the **round index**
(Formulation 5). In a paper these should differ — e.g. $t$ for the class and $r$ for the round —
or a reader will misparse $T_m^{(t)}$.

---

## References

- Patrini, Rozza, Menon, Nock & Qu. *Making Deep Neural Networks Robust to Label Noise: A Loss Correction Approach.* CVPR 2017.
- Northcutt, Jiang & Chuang. *Confident Learning: Estimating Uncertainty in Dataset Labels.* JAIR 70 (2021) 1373–1411.
- Li, Socher & Hoi. *DivideMix: Learning with Noisy Labels as Semi-supervised Learning.* ICLR 2020.
- Wei et al. *Learning with Noisy Labels Revisited: A Study Using Real-World Human Annotations.* ICLR 2022. [arXiv:2110.12088](https://arxiv.org/abs/2110.12088)
- Jebreel, Domingo-Ferrer, Sánchez & Blanco-Justicia. *LFighter: Defending against the label-flipping attack in federated learning.* Neural Networks 170 (2024) 111–126. [arXiv:2207.01982](https://arxiv.org/abs/2207.01982)
- Tolpegin, Truex, Gursoy & Liu. *Data Poisoning Attacks Against Federated Learning Systems.* ESORICS 2020.
- BadLabel — attacker-objective framing for optimised label flipping.
