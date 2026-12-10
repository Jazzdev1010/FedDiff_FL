"""Similarity- and clustering-based defenses: FoolsGold, CONTRA, LFighter.

Pure NumPy, no torch and no Flower, so the scoring functions are testable on the laptop.
Strategy wrappers live in `advanced.py`.

All three key on the **output-layer block** rather than the full update. That is what the
papers do (FoolsGold calls them "indicative features"), and it is also what makes them
affordable: 5 130 numbers per client instead of 11.2 M.

WHY THESE THREE MATTER FOR FEDDIFF
----------------------------------
* **FoolsGold** penalises clients whose updates are mutually similar. Human annotation
  confusions are *systematic and shared* — annotators confuse the same class pairs — so a
  population of honest noisy clients should look mutually similar for exactly the same
  reason a sybil group does. If FoolsGold down-weights P2 clients, that is the motivating
  figure of the paper, obtained from a published baseline rather than asserted.

* **CONTRA** is FoolsGold plus a cross-round reputation score, making it the only existing
  defense besides FLDetector that uses history. It is the right comparison for showing that
  *reputation* is not the same thing as *transition stationarity* (Formulation 5).

* **LFighter** clusters the source/target rows of the output-layer gradient. It reads the
  same tensor FedDiff does — it clusters that tensor, FedDiff characterises its shape — so
  it is the closest prior work and the one to match on detection and beat on retention.

REIMPLEMENTATION NOTICE
-----------------------
All three are reimplemented from their papers. Official code exists for FoolsGold and
LFighter; diff these scoring functions against it before publishing, and describe them as
"our reimplementation" in the text.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def cosine_matrix(features: np.ndarray) -> np.ndarray:
    """[n, n] pairwise cosine similarity of row vectors, diagonal zeroed."""
    x = np.asarray(features, dtype=np.float64).reshape(len(features), -1)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    unit = x / np.maximum(norms, EPS)
    cs = unit @ unit.T
    np.fill_diagonal(cs, 0.0)
    return np.clip(cs, -1.0, 1.0)


# ---------------------------------------------------------------------------
# FoolsGold (Fung, Yoon & Beschastnikh, RAID 2020)
# ---------------------------------------------------------------------------


def foolsgold_weights(history: np.ndarray) -> tuple[np.ndarray, dict]:
    """Per-client aggregation weights from the similarity of HISTORICAL updates.

    `history[i]` is client i's accumulated update so far, not just this round's. FoolsGold
    is explicit about that: a sybil group's *cumulative* direction is what betrays it, while
    a single round is too noisy to judge.

    The algorithm, following the paper:

    1. pairwise cosine similarity of the histories
    2. **pardoning** — rescale row i by maxcs_i / maxcs_j whenever client j looks more
       suspicious than i, so an honest client that merely resembles a sybil is not punished
       for it
    3. weight = 1 - max similarity, clipped to [0, 1] and rescaled so the most-trusted
       client gets 1
    4. a logit stretch, which pushes confidently-benign clients to 1 and confidently-sybil
       clients to 0 rather than leaving everything mid-range

    Returns (weights, diagnostics).
    """
    n = len(history)
    if n < 2:
        return np.ones(n, dtype=np.float64), {"foolsgold": "skipped", "reason": "n < 2"}

    cs = cosine_matrix(history)
    maxcs = cs.max(axis=1)

    # --- pardoning ---
    pardoned = cs.copy()
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if maxcs[i] < maxcs[j]:
                pardoned[i, j] *= maxcs[i] / max(maxcs[j], EPS)

    wv = 1.0 - pardoned.max(axis=1)
    wv = np.clip(wv, 0.0, 1.0)

    peak = wv.max()
    if peak <= EPS:
        # Every client looks maximally similar to some other client. Rather than zero the
        # whole round, fall back to uniform and record it.
        return np.ones(n, dtype=np.float64), {
            "foolsgold": "degenerate", "reason": "all clients maximally similar"
        }
    wv = wv / peak
    wv[wv == 1.0] = 0.99                     # keep the logit finite

    # --- logit stretch ---
    with np.errstate(divide="ignore", invalid="ignore"):
        wv = np.log(wv / (1.0 - wv)) + 0.5
    wv[np.isinf(wv) | (wv > 1.0)] = 1.0
    wv[wv < 0.0] = 0.0

    return wv, {
        "foolsgold_mean_weight": float(wv.mean()),
        "foolsgold_n_zeroed": int((wv <= 0).sum()),
        "foolsgold_max_similarity": float(maxcs.max()),
    }


# ---------------------------------------------------------------------------
# CONTRA (Awan, Luo & Li, ESORICS 2021)
# ---------------------------------------------------------------------------


def contra_weights(
    history: np.ndarray,
    reputation: np.ndarray,
    k: int = 3,
    threshold: float = 0.1,
    delta: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """FoolsGold's similarity idea plus a persistent per-client reputation.

    Where FoolsGold judges each round independently, CONTRA remembers: a client that keeps
    looking similar to others loses reputation round after round, and one that does not
    regains it. The final weight multiplies the round's alignment-based learning rate by
    that accumulated reputation.

    Per round:

    1. cosine similarity of historical updates
    2. `cs_i` = mean of client i's **top-k** similarities, which is more robust than the
       single maximum FoolsGold uses
    3. reputation: `r_i *= (1 - delta)` if `cs_i > threshold`, else `r_i *= (1 + delta)`,
       clipped to (0, 1]
    4. `lr_i = 1 - cs_i`, rescaled so the most-trusted client gets 1
    5. weight = `lr_i * r_i`

    Returns (weights, updated reputation, diagnostics).

    **Our reimplementation.** The public repo is marked "initial code"; `k`, `threshold` and
    `delta` are exposed as parameters because the paper does not fix them for this setting.

    **`threshold` is dimensionality-sensitive, and this is easy to get wrong.** Random
    high-dimensional vectors have cosine similarity ~ N(0, 1/d), so the baseline similarity
    between unrelated honest clients is about 1/sqrt(d). At d = 5130 (the flattened
    ResNet-18 output-layer block on CIFAR-10) that is ~0.014, and a threshold of 0.1
    comfortably separates coordinated clients at ~0.99. At d = 32 the same threshold flags
    *everyone*, because unrelated vectors already sit near 0.18. If the feature dimension
    ever changes, re-derive the threshold rather than carrying this value over.
    """
    n = len(history)
    if n < 2:
        return np.ones(n), reputation, {"contra": "skipped", "reason": "n < 2"}

    cs = cosine_matrix(history)
    kk = int(np.clip(k, 1, n - 1))
    # mean of the top-k similarities per client
    topk = np.sort(cs, axis=1)[:, -kk:].mean(axis=1)

    updated = reputation.copy()
    suspicious = topk > threshold
    updated[suspicious] *= (1.0 - delta)
    updated[~suspicious] *= (1.0 + delta)
    updated = np.clip(updated, EPS, 1.0)

    lr = np.clip(1.0 - topk, 0.0, 1.0)
    peak = lr.max()
    lr = lr / peak if peak > EPS else np.ones(n)

    weights = lr * updated
    return weights, updated, {
        "contra_mean_reputation": float(updated.mean()),
        "contra_min_reputation": float(updated.min()),
        "contra_n_suspicious": int(suspicious.sum()),
        "contra_mean_topk_similarity": float(topk.mean()),
    }


# ---------------------------------------------------------------------------
# LFighter (Jebreel, Domingo-Ferrer, Sanchez & Blanco-Justicia, NN 2024)
# ---------------------------------------------------------------------------


def top_moved_classes(blocks: np.ndarray, k: int = 2) -> list[int]:
    """The `k` classes whose output-layer rows moved most across all clients.

    `blocks` is [n_clients, num_classes, in_features + 1].

    D-051. LFighter takes exactly two (arXiv:2207.01982 Section 5.2: "it dynamically
    identifies the TWO neurons with the highest gradient magnitudes as the potential
    source and target class neurons"). Two is correct for one flip pair and structurally
    insufficient for more: with pairs (5,3), (9,1) and (4,7), six rows carry attack signal
    and a top-2 selection reaches at most one pair. Measured under exactly that attack:
    LFighter 40.6 % of attackers caught, FedDiff 31.0 % -- both approximately 7/20, which
    is one pair's worth.
    """
    magnitude = np.abs(np.asarray(blocks, dtype=np.float64)).sum(axis=(0, 2))
    order = np.argsort(magnitude)[::-1]
    k = int(np.clip(k, 1, magnitude.size))
    return [int(c) for c in order[:k]]


def most_moved_classes(blocks: np.ndarray) -> tuple[int, int]:
    """The two most-moved classes -- LFighter's selection, kept for the baseline path.

    Under a source->target flip the attacked pair dominates the aggregate gradient: the
    source row is pushed down and the target row up. LFighter finds the pair first, then
    clusters only those rows, which is what makes the signal sharp instead of drowning in
    the other C-2 classes.
    """
    top = top_moved_classes(blocks, 2)
    return top[0], (top[1] if len(top) > 1 else top[0])


def pair_margins(
    blocks: np.ndarray,
    classes: list[int],
    n_init: int = 10,
    seed: int = 0,
) -> tuple[np.ndarray | None, list[tuple[int, int]], list[float]]:
    """D-054. One k = 2 split per ORDERED class pair, on the row DIFFERENCE.

    Returns (margins [n_pairs, n_clients], the pairs, their split qualities).

    Exposed separately from `cluster_margin` because the matrix itself is the object of
    interest for a temporal rule: collapsing it to one number per client per round, and
    only then averaging over rounds, discards which pair did the incriminating. An
    attacker flips the SAME pair in every round; a benign client is flagged by a different
    arbitrary pair each time. Those are distinguishable only while the pair axis survives.
    """
    # Fewer restarts per split than the single-class paths: there are an order of
    # magnitude more splits here, and the pair difference is a far sharper feature, so
    # k-means++ seeding converges without the extra attempts.
    pair_init = max(2, n_init // 3)
    scores: list[np.ndarray] = []
    pairs: list[tuple[int, int]] = []
    quals: list[float] = []
    for s in classes:
        for t in classes:
            if s == t:
                continue
            difference = blocks[:, t, :] - blocks[:, s, :]
            margins_p, diag_p = _margin_from_features(difference, pair_init, seed)
            if margins_p is not None:
                scores.append(margins_p)
                pairs.append((int(s), int(t)))
                quals.append(diag_p["quality"])
    if not scores:
        return None, [], []
    return np.vstack(scores), pairs, quals


def _margin_from_features(
    features: np.ndarray,
    n_init: int,
    seed: int,
) -> tuple[np.ndarray | None, dict]:
    """k = 2 split on `features`, then the normalised distance ratio. [n_clients]

    Factored out of `cluster_margin` unchanged so that the per-class path and the
    concatenated path cluster by byte-identical code. D-041 was caused by a replay that
    recomputed a signal slightly differently from the live aggregator; sharing the
    function is how that is prevented rather than promised.
    """
    labels, centroids = _kmeans2(features, n_init=n_init, seed=seed)
    sizes = np.array([int((labels == c).sum()) for c in (0, 1)])
    if sizes.min() == 0:
        return None, {"reason": "one empty cluster"}

    # Same rule as lfighter_weights, kept identical on purpose: the comparison between
    # "cluster then reject" and "cluster then profile" is only meaningful if the
    # clustering itself is the same. See D-034 --- this rule is ours, not the paper's.
    if sizes[0] != sizes[1]:
        malicious = int(np.argmin(sizes))
        rule = "minority"
    else:
        malicious = int(np.argmax([_cohesion(features[labels == c]) for c in (0, 1)]))
        rule = "cohesion"
    benign = 1 - malicious

    d_mal = np.linalg.norm(features - centroids[malicious], axis=1)
    d_ben = np.linalg.norm(features - centroids[benign], axis=1)
    denom = d_mal + d_ben
    margins = np.where(denom > 1e-12, (d_ben - d_mal) / np.maximum(denom, 1e-12), 0.0)
    return margins, {
        "rule": rule,
        "minority": int(sizes[malicious]),
        "gap": float(np.linalg.norm(centroids[0] - centroids[1])),
        "quality": _split_quality(features, labels, centroids),
    }


def cluster_margin(
    blocks: np.ndarray,
    n_init: int = 10,
    seed: int = 0,
    margin_classes: int = 2,
    margin_aggregate: str = "concat",
    margin_max_k: int = 4,
) -> tuple[np.ndarray, dict]:
    """D-040. How far toward the suspicious cluster does each client sit? [n_clients]

    A CONTINUOUS score over the same evidence LFighter clusters, so that FedDiff can
    band it like any other signal instead of taking a binary verdict from someone else's
    rule.

    Why this evidence. Every FedDiff signal so far is derived from the PROBE --- apply a
    client's update to the global model, read its predictions on the root set. All of
    them plateau at P3-vs-P1 around 0.75. LFighter reads a different channel entirely,
    the raw output-layer gradient, and reaches an effective AUC of at least 0.933 on the
    same runs. The channel is the difference, not the cleverness.

        margin_i = (d_benign - d_malicious) / (d_benign + d_malicious)

    Bounded in [-1, 1]; HIGH means close to the suspicious cluster. The normalisation
    matters: raw distances scale with the learning rate and the round, so an absolute
    band calibrated at round 20 would drift by round 50. A ratio does not.

    What this does NOT inherit from LFighter is the decision. LFighter rejects the
    minority cluster outright, which forces every client into benign or malicious and is
    why it still excludes 10.7 % of benign clients --- a binary split has nowhere to put
    an honest-but-noisy population. Here the cluster geometry is only evidence, and the
    ternary profiler decides.

    Returns (margins, diagnostics). NaN margins when the geometry is degenerate, which
    `_band_vote` turns into an abstention rather than a guess.
    """
    blocks = np.asarray(blocks, dtype=np.float64)
    n = len(blocks)
    nan = np.full(n, np.nan)
    if n < 3:
        return nan, {"cluster_margin": "skipped", "reason": f"only {n} clients"}

    classes = top_moved_classes(blocks, margin_classes)

    if margin_aggregate == "concat":
        # The shipped path. With margin_classes = 2 this is byte-identical to the
        # pre-D-051 function: same two rows, same concatenation, same single k = 2 split.
        features = np.concatenate([blocks[:, c, :] for c in classes], axis=1)
        margins, diag = _margin_from_features(features, n_init, seed)
        if margins is None:
            return nan, {"cluster_margin": "degenerate", **diag}
        return margins, {
            "cluster_margin_source": classes[0],
            "cluster_margin_target": classes[1] if len(classes) > 1 else classes[0],
            "cluster_margin_rule": diag["rule"],
            "cluster_margin_minority": diag["minority"],
            "cluster_margin_gap": diag["gap"],
        }

    if margin_aggregate == "pairs":
        # D-054. Scan ORDERED CLASS PAIRS, not single classes.
        #
        # Every earlier aggregation -- LFighter's included -- clusters on class ROWS. That
        # throws away the one structure the attack actually has. A client flipping s -> t
        # pushes row s down and row t up TOGETHER; the two movements are a matched pair.
        # Clustering row s alone cannot tell "this client attacked class s" from "this
        # client has little class-s data", and under a Dirichlet partition the second is
        # common and the first is rare.
        #
        #     d_i = delta_i[t] - delta_i[s]
        #
        # Data heterogeneity is largely COMMON MODE: a client with an unusual sample
        # distribution moves its whole output layer, so the effect appears in both rows and
        # CANCELS in the difference. A flip is DIFFERENTIAL: it moves the two rows in
        # opposite directions, so it survives the subtraction at roughly double amplitude.
        # The subtraction is a matched filter for the attack model and a notch filter for
        # the nuisance.
        #
        # Scanning all ordered pairs is what removes LFighter's cap rather than widening
        # it. They pick ONE pair by gradient magnitude (Sec 5.2) and are then blind to the
        # rest; a scan asks the question separately of every pair and lets each answer.
        # Three disjoint flips produce three pairs that each answer loudly, instead of one
        # top-2 selection that can only represent whichever pair moved most.
        #
        # Quality weighting is carried over from "qmax" and matters more here: with
        # len(classes) * (len(classes) - 1) pairs the number of arbitrary splits is large,
        # and an unweighted max over them would be a lottery with many more tickets.
        stacked, labels_seen, quals = pair_margins(blocks, classes, n_init, seed)
        if stacked is None:
            return nan, {"cluster_margin": "degenerate", "reason": "no usable pair"}

        weights = np.asarray(quals, dtype=np.float64)
        peak = float(weights.max())
        weights = weights / peak if peak > EPS else np.ones_like(weights)
        shifted = (stacked + 1.0) / 2.0
        weighted = shifted * weights[:, None]
        margins = weighted.max(axis=0) * 2.0 - 1.0
        winner = int(np.bincount(weighted.argmax(axis=0),
                                 minlength=len(labels_seen)).argmax())
        return margins, {
            "cluster_margin_source": int(labels_seen[winner][0]),
            "cluster_margin_target": int(labels_seen[winner][1]),
            "cluster_margin_rule": f"pairs_{len(labels_seen)}",
            "cluster_margin_minority": int(len(labels_seen)),
            "cluster_margin_gap": float(np.mean(quals)),
        }

    if margin_aggregate == "multi":
        # D-051b. More CLUSTERS, not only more classes.
        #
        # The k = 2 objection to a wide concatenation was only half right. Three attacker
        # subgroups move three DIFFERENT sets of rows, so in the six-row space they sit in
        # three distinct directions plus the honest majority -- four groups, which k = 2
        # cannot express but k = 4 can. LFighter is capped twice over, at two classes
        # (Sec 5.2) and at two clusters, and lifting only the first achieves nothing.
        #
        # k is CHOSEN, not fixed, by silhouette over 2..margin_max_k. On a federation with
        # no structure the best k is 2 and this degenerates to the shipped split, which is
        # what keeps contribution 4 reachable: the method does not assume groups exist.
        #
        # The largest cluster is taken as honest. That is the same minority assumption the
        # exclusion rule already makes, applied once instead of per class.
        features = np.concatenate([blocks[:, c, :] for c in classes], axis=1)
        best_k, best_labels, best_centroids, best_sil = 0, None, None, -2.0
        for k in range(2, max(3, margin_max_k + 1)):
            if k >= n:
                break
            labels_k, centroids_k = _kmeans(features, k, n_init=n_init, seed=seed)
            if labels_k is None or np.unique(labels_k).size < 2:
                continue
            sil = _silhouette(features, labels_k)
            if sil > best_sil:
                best_k, best_labels, best_centroids, best_sil = k, labels_k, centroids_k, sil
        if best_labels is None:
            return nan, {"cluster_margin": "degenerate", "reason": "no usable k"}

        sizes = np.array([int((best_labels == c).sum()) for c in range(best_k)])
        honest = int(np.argmax(sizes))
        d_ben = np.linalg.norm(features - best_centroids[honest], axis=1)
        # Distance to the nearest NON-honest centroid: a client is suspicious to the
        # degree that some adversarial group explains it better than the majority does.
        others = [c for c in range(best_k) if c != honest and sizes[c] > 0]
        if not others:
            return nan, {"cluster_margin": "degenerate", "reason": "one non-empty cluster"}
        d_mal = np.min(np.stack([np.linalg.norm(features - best_centroids[c], axis=1)
                                 for c in others]), axis=0)
        denom = d_mal + d_ben
        margins = np.where(denom > 1e-12, (d_ben - d_mal) / np.maximum(denom, 1e-12), 0.0)
        return margins, {
            "cluster_margin_source": classes[0],
            "cluster_margin_target": classes[-1],
            "cluster_margin_rule": f"multi_k{best_k}_c{len(classes)}",
            "cluster_margin_minority": int(n - sizes[honest]),
            "cluster_margin_gap": float(best_sil),
        }

    # D-051, "max" and "qmax": one k = 2 split per class, on that class's row ALONE, then
    # each client takes its most incriminating class.
    #
    # Why max rather than mean. An attacker is ordinary on the eight classes it does not
    # touch. A mean over ten classes divides its one real signal by ten and buries it;
    # that is precisely the drowning effect LFighter's top-2 selection was built to avoid.
    #
    # THE FLAW IN PLAIN "max", measured before "qmax" was written: k-means always returns
    # two clusters, including on a class nobody attacked, where the split is an arbitrary
    # cut through a single blob and whoever lands in the smaller half scores high. Taking
    # the max over K classes therefore hands every benign client K chances at a spurious
    # high score. Measured: max/2 and max/4 produced 0.97 % and 1.53 % false alarms on an
    # ATTACK-FREE control while detecting nothing at all on the attacked run.
    #
    # "qmax" weights each class by `_split_quality` -- centroid separation over within-
    # cluster scatter -- normalised across the classes of that round. An arbitrary split
    # scores near zero and cannot incriminate anyone; a class carrying a real flip scores
    # high and contributes its margin in full. No new constant is introduced: the weights
    # are relative within the round, exactly as the gap rule's cut is.
    per_class, used, gaps, quals = [], [], [], []
    for c in classes:
        margins_c, diag_c = _margin_from_features(blocks[:, c, :], n_init, seed)
        if margins_c is not None:
            per_class.append(margins_c)
            used.append(c)
            gaps.append(diag_c["gap"])
            quals.append(diag_c["quality"])
    if not per_class:
        return nan, {"cluster_margin": "degenerate", "reason": "every class split empty"}

    stacked = np.vstack(per_class)
    if margin_aggregate == "qmax":
        weights = np.asarray(quals, dtype=np.float64)
        peak = float(weights.max())
        weights = weights / peak if peak > EPS else np.ones_like(weights)
        # Shift to [0, 1] before weighting. Weighting a NEGATIVE margin toward zero would
        # RAISE it, so an uninformative class would end up looking better than a clean
        # acquittal; on [0, 1] a down-weighted class correctly contributes nothing.
        shifted = (stacked + 1.0) / 2.0
        margins = (shifted * weights[:, None]).max(axis=0) * 2.0 - 1.0
        chooser = shifted * weights[:, None]
    else:
        margins = stacked.max(axis=0)
        chooser = stacked

    # The class that incriminated each client, summarised as the one that incriminated
    # the most. Reported through the existing `_source` key so the rounds.csv header
    # stays fixed -- a conditional column is what produced a sweep of unreadable CSVs.
    winners = np.asarray(used, dtype=int)[chooser.argmax(axis=0)]
    counts = np.bincount(winners, minlength=int(max(used)) + 1)
    return margins, {
        "cluster_margin_source": int(np.argmax(counts)),
        "cluster_margin_target": int(used[-1]),
        "cluster_margin_rule": f"per_class_{margin_aggregate}_{len(used)}",
        "cluster_margin_minority": int(len(used)),
        "cluster_margin_gap": float(np.mean(gaps)),
    }


def _dissimilarity(group: np.ndarray, m: int) -> float:
    """LFighter's per-cluster score:  (n/m) * (1 - mean_i min_j cos(x_i, x_j)).

    Follows `LFD.clusters_dissimilarity` in the official repository exactly, including one
    detail that changes the algorithm's character. The official code computes
    `cosine_similarity(g) - np.eye(n)`, which leaves a ZERO on the diagonal, and then takes
    `np.min(..., axis=1)` WITHOUT excluding it, so

        mincs_i = min(0, min_{j != i} cos_ij)

    Consequence: when every within-cluster cosine is positive, `mincs` is identically 0,
    the score collapses to `n/m`, and the rule degenerates to "reject the minority". Our
    earlier implementation hard-coded that degenerate case unconditionally, which is why it
    looked like a faithful port and was not one.

    A cluster scores HIGH when it is large and internally dissimilar. LFighter keeps the
    high-scoring cluster and rejects the other, so a coordinated minority is rejected and a
    diverse non-IID majority is kept.
    """
    n = len(group)
    if n == 0:
        return 0.0
    cs = cosine_matrix(group)              # diagonal already zeroed, as `- np.eye(n)` does
    return (n / m) * float(1.0 - cs.min(axis=1).mean())


def _inverse_density_paper(group: np.ndarray) -> float:
    """Procedure 2, CLUSTER_INVERSE_DENSITY, as the PAPER specifies it.

        theta_max,i = max_{j != i} theta_ij        dns = (1/n) * sum_i theta_max,i

    The released code writes `cosine_similarity(g) - np.eye(n)` and then takes a MIN along
    each row. Subtracting the identity is the idiom for removing self-similarity before a
    MAX; before a MIN it instead plants a zero that the min selects whenever every real
    pairwise cosine is positive. That floors every angle at pi/2, makes `dns` identical for
    both clusters, and cancels the density term entirely -- reducing the published rule to
    "reject the minority". Measured on our runs: it happened in 9300 of 9300 decisions.

    Here the diagonal is EXCLUDED rather than zeroed, and the angle is used directly in
    radians as Procedure 2 writes it, rather than as `1 - cos(theta)`.

    Expect this to behave differently from `_dissimilarity` only where it matters: when the
    two clusters are close in size, the density term now decides, which is exactly what the
    paper says it is for ("if the two clusters are close in size, the denser and more
    homogeneous cluster is probably the bad one").
    """
    n = len(group)
    if n < 2:
        # A singleton has no pairwise angle. The paper does not define this case. pi is the
        # maximum an angle can take, which scores the singleton as maximally dissimilar and
        # therefore maximally likely to be KEPT -- the conservative choice, since it never
        # manufactures an attacker out of one isolated client.
        return float(np.pi)
    x = np.asarray(group, dtype=np.float64).reshape(n, -1)
    unit = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), EPS)
    cs = np.clip(unit @ unit.T, -1.0, 1.0)
    np.fill_diagonal(cs, np.inf)           # excluded from the min, rather than set to zero
    return float(np.arccos(cs.min(axis=1)).mean())


def _lfighter_most_moved(blocks: np.ndarray, has_bias: bool) -> tuple[int, int]:
    """The official class ranking: summed L2 weight-row norms plus summed |bias| change.

        norms  = np.linalg.norm(dw, axis=-1)          # per client, per class
        memory = norms.sum(axis=0) + abs(db).sum(axis=0)
        top2   = memory.argsort()[-2:]

    `most_moved_classes` uses an L1 sum over the whole row, bias included. That is FedDiff's
    own statistic (D-040) and is deliberately left alone; this one exists so that the
    BASELINE is the published baseline.
    """
    blocks = np.asarray(blocks, dtype=np.float64)
    if has_bias:
        score = (np.linalg.norm(blocks[:, :, :-1], axis=-1).sum(axis=0)
                 + np.abs(blocks[:, :, -1]).sum(axis=0))
    else:
        score = np.linalg.norm(blocks, axis=-1).sum(axis=0)
    order = np.argsort(score)
    return int(order[-1]), int(order[-2])


def lfighter_partition(
    blocks: np.ndarray,
    n_init: int = 10,
    seed: int = 0,
    rule: str = "official",
    has_bias: bool = True,
) -> tuple[np.ndarray, int, dict]:
    """(labels, index of the rejected cluster, diagnostics) — LFighter's per-round decision.

    Split out of `lfighter_weights` because this partition is exactly what a persistence
    signal needs. `labels == malicious` is a SCALE-FREE assignment: it is decided relative
    to this round's own geometry, where a banded margin is compared against a constant
    fitted on some other partition. That difference, not the binary-vs-ternary decision, is
    what separates LFighter's detection rate from ours.

    `malicious = -1` means the geometry was degenerate and no cluster was rejected.
    """
    blocks = np.asarray(blocks, dtype=np.float64)
    n = len(blocks)
    if n < 3:
        return (np.zeros(n, dtype=int), -1,
                {"lfighter": "skipped", "reason": f"only {n} clients"})

    if rule in ("official", "paper"):
        source, target = _lfighter_most_moved(blocks, has_bias)
        # The official feature vector is `dw[i][top2]` -- the two WEIGHT rows only. The
        # bias enters the class ranking above and never the clustering.
        cols = slice(None, -1) if has_bias else slice(None)
    else:
        source, target = most_moved_classes(blocks)
        cols = slice(None)
    features = np.concatenate([blocks[:, source, cols], blocks[:, target, cols]], axis=1)

    labels, centroids = _kmeans2(features, n_init=n_init, seed=seed)
    sizes = np.array([int((labels == c).sum()) for c in (0, 1)])
    if sizes.min() == 0:
        return labels, -1, {"lfighter": "degenerate", "reason": "one empty cluster"}

    extra: dict = {}
    if rule in ("official", "paper"):
        if rule == "official":
            ds = [_dissimilarity(features[labels == c], n) for c in (0, 1)]
            picked = "dissimilarity"
        else:
            ds = [(sizes[c] / n) * _inverse_density_paper(features[labels == c])
                  for c in (0, 1)]
            picked = "paper_density"
        # `good_cl = 0; if ds0 < ds1: good_cl = 1`  ->  keep argmax, reject argmin, and on
        # an exact tie the official code keeps cluster 0. Identical in both variants; only
        # the inverse-density term inside `ds` differs.
        malicious = 0 if ds[0] < ds[1] else 1
        extra = {"lfighter_ds0": float(ds[0]), "lfighter_ds1": float(ds[1])}
    elif sizes[0] != sizes[1]:
        malicious = int(np.argmin(sizes))          # minority assumption
        picked = "minority"
    else:
        cohesion = [_cohesion(features[labels == c]) for c in (0, 1)]
        malicious = int(np.argmax(cohesion))       # tighter group = coordinated
        picked = "cohesion"

    return labels, malicious, {
        "lfighter_source_class": source,
        "lfighter_target_class": target,
        "lfighter_rejected": int(sizes[malicious]),
        "lfighter_rule": picked,
        "lfighter_cluster_gap": float(np.linalg.norm(centroids[0] - centroids[1])),
        **extra,
    }


def lfighter_weights(
    blocks: np.ndarray,
    n_init: int = 10,
    seed: int = 0,
    rule: str = "official",
    has_bias: bool = True,
) -> tuple[np.ndarray, dict]:
    """Cluster the two most-moved output-layer rows; zero the cluster judged malicious.

    Matched to `LFD.aggregate` in github.com/najeebjebreel/LFighter (src/aggregation.py),
    read 18 Nov 2026. See D-034. The algorithm:

    1. rank classes by  sum_i ||dw_ic||_2 + sum_i |db_ic|  and take the top two
    2. per-client feature vector = those two WEIGHT rows, flattened, bias excluded
    3. k-means, k = 2
    4. score each cluster  (n/m) * (1 - mean_i min_j cos)  and reject the LOWER-scoring one
    5. rejected clients get weight 0, kept clients share equal weight

    Three deviations in our previous reimplementation are corrected here: the cluster rule
    was a hard minority assumption rather than the dissimilarity score, the bias column was
    inside the clustering features, and the class ranking was an L1 sum rather than
    L2-norm-plus-bias.

    THREE SELECTABLE RULES, because the released code does not implement the paper:

        "official"  the released `LFD` code, byte-for-byte including the zeroed diagonal
                    that cancels its own density term. This is what the community runs.
        "paper"     Algorithm 1 and Procedure 2 as published: the density term computed
                    over `j != i` in angle units, so it actually participates in the
                    decision. See `_inverse_density_paper`.
        "minority"  our pre-18-Nov reimplementation, kept so that any number measured
                    before the correction can be regenerated on demand.

    Report against "official" (it is the artefact people reproduce) and state the
    discrepancy; check "paper" before claiming superiority, or the comparison is against
    a weaker algorithm than the one published.

    HDBSCAN, corrected 2026-11-18: the paper DOES specify HDBSCAN, but only for the
    EXTREME non-iid setting where each peer holds a single class (Section 5.2,
    Procedure 3). k-means is the paper's own choice for the iid and mild non-iid settings,
    and their "Mild" benchmark is Dirichlet alpha = 1 -- exactly our alpha = 1.0 runs. The
    released `LFD` class implements only the k-means branch; `FILTER_EXTREME` is absent
    from it. So k-means is correct here on the paper's own terms, not because HDBSCAN is
    irrelevant to LFighter.

    Returns (weights in {0, 1}, diagnostics).
    """
    n = len(np.asarray(blocks))
    labels, malicious, diag = lfighter_partition(blocks, n_init, seed, rule, has_bias)
    if malicious < 0:
        return np.ones(n, dtype=np.float64), diag
    return (labels != malicious).astype(np.float64), diag


def _pairwise(x: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix via the expansion, so n^2 and not n^2 d."""
    sq = (x ** 2).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (x @ x.T)
    return np.sqrt(np.maximum(d2, 0.0))


def _silhouette(x: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette over all points. -1 to 1; higher means better-separated clusters.

    Used to CHOOSE k rather than to fix it, which is what keeps the multi-cluster path
    free of a tuned constant: on a federation with no structure the best k is 2 and the
    behaviour degenerates to the shipped split.
    """
    uniq = np.unique(labels)
    if uniq.size < 2 or uniq.size >= len(x):
        return -1.0
    dist = _pairwise(x)
    scores = np.zeros(len(x), dtype=np.float64)
    for i in range(len(x)):
        own = labels == labels[i]
        own_count = int(own.sum())
        if own_count <= 1:
            scores[i] = 0.0
            continue
        a = float(dist[i, own].sum() / (own_count - 1))
        b = min(float(dist[i, labels == c].mean())
                for c in uniq if c != labels[i] and (labels == c).any())
        scores[i] = (b - a) / max(a, b, EPS)
    return float(scores.mean())


def _split_quality(features: np.ndarray, labels: np.ndarray,
                   centroids: np.ndarray) -> float:
    """Centroid separation divided by mean within-cluster scatter. Scale-free.

    A class nobody attacked still yields two k-means clusters -- k-means always returns
    k of them -- but they are an arbitrary cut through one blob, so separation is small
    against scatter. A class carrying a flip yields two genuinely distant groups. This
    is the number that tells those apart WITHOUT a threshold on the margin itself.
    """
    within = [float(np.linalg.norm(features[labels == c] - centroids[c], axis=1).mean())
              for c in (0, 1) if (labels == c).any()]
    scatter = float(np.mean(within)) if within else 0.0
    sep = float(np.linalg.norm(centroids[0] - centroids[1]))
    return sep / (scatter + 1e-12)


def _kmeans(x: np.ndarray, k: int, n_init: int = 10,
            seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Minimal k-means for general k, k-means++ seeding, best of `n_init` restarts.

    `_kmeans2` is deliberately NOT reimplemented in terms of this. Its RNG draw sequence
    is what every shipped single-pair result and every LFighter baseline number was
    measured under, and routing it through a generalised seeding loop would change those
    draws and silently move results that are already in the paper.
    """
    n = len(x)
    k = int(max(1, min(k, n)))
    rng = np.random.default_rng(seed)
    best_labels, best_centroids, best_inertia = None, None, np.inf

    for _ in range(n_init):
        chosen = [int(rng.integers(n))]
        for _ in range(k - 1):
            d2 = np.min(np.stack([((x - x[j]) ** 2).sum(axis=1) for j in chosen]), axis=0)
            total = d2.sum()
            chosen.append(int(rng.choice(n, p=d2 / total)) if total > EPS
                          else int((chosen[-1] + 1) % n))
        centroids = x[chosen].astype(np.float64).copy()

        labels = np.full(n, -1, dtype=int)
        for _ in range(100):
            dists = np.stack([((x - c) ** 2).sum(axis=1) for c in centroids])
            new_labels = dists.argmin(axis=0)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c in range(k):
                if (labels == c).any():
                    centroids[c] = x[labels == c].mean(axis=0)

        inertia = float(sum(((x[labels == c] - centroids[c]) ** 2).sum()
                            for c in range(k) if (labels == c).any()))
        if inertia < best_inertia:
            best_labels, best_centroids, best_inertia = labels, centroids, inertia

    return best_labels, best_centroids


def _cohesion(group: np.ndarray) -> float:
    """Mean pairwise cosine similarity within a group. Higher means tighter."""
    if len(group) < 2:
        return 0.0
    cs = cosine_matrix(group)
    n = len(group)
    return float(cs.sum() / max(n * (n - 1), 1))


def _kmeans2(x: np.ndarray, n_init: int = 10, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Minimal k-means with k = 2, k-means++ seeding, best of `n_init` restarts.

    Written out rather than pulled from scikit-learn so the defense has no dependency the
    rest of the project does not already carry, and so the seeding is reproducible under
    our own RNG discipline.
    """
    rng = np.random.default_rng(seed)
    best_labels, best_centroids, best_inertia = None, None, np.inf

    for _ in range(n_init):
        # k-means++ : first centre uniform, second weighted by squared distance
        first = rng.integers(len(x))
        d2 = ((x - x[first]) ** 2).sum(axis=1)
        total = d2.sum()
        second = (
            int(rng.choice(len(x), p=d2 / total)) if total > EPS
            else int((first + 1) % len(x))
        )
        centroids = x[[first, second]].astype(np.float64).copy()

        labels = np.zeros(len(x), dtype=int)
        for _ in range(100):
            dists = np.stack([((x - c) ** 2).sum(axis=1) for c in centroids])
            new_labels = dists.argmin(axis=0)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c in (0, 1):
                if (labels == c).any():
                    centroids[c] = x[labels == c].mean(axis=0)

        inertia = float(
            sum(((x[labels == c] - centroids[c]) ** 2).sum() for c in (0, 1) if (labels == c).any())
        )
        if inertia < best_inertia:
            best_labels, best_centroids, best_inertia = labels, centroids, inertia

    return best_labels, best_centroids
