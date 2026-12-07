"""
Measuring and preventing overfitting of the semi-supervised harmonic model.

WHAT THIS MODULE DOES (introductory paragraph)
----------------------------------------------
This module provides the instruments to *quantify* the overfitting of the harmonic
energy-minimization model (Zhu, Ghahramani & Lafferty, ICML 2003), then the rules to
*prevent* it. The specific difficulty of this model is that the usual tools do not
apply: the harmonic function satisfies the boundary condition F(x_i) = one_hot(y_i) for
every labeled point, so **the training error is identically zero, whatever the
hyperparameters**. Plotting "training error versus test error" would show nothing: the
first curve is flat at zero. Overfitting shows up elsewhere, and this module catches it
with five complementary instruments. (1) The **effective capacity of the graph**: the
harmonic solution is linear in the labels, F_U = S F_L with S = Delta_UU^{-1} W_UL and
rows summing to 1; the effective number of seeds that influence a given point, measured
by the participation ratio 1 / sum_j s_ij^2, goes from l (all seeds contribute, very
smooth model, high bias) to 1 (a single seed decides, the model degenerates into a
nearest neighbour, high variance). It is the most direct capacity measure, and it is
computed without any test label. (2) The **normalized Dirichlet energy** of the
solution, which measures how much the solution varies from one edge to the next: a
solution that peaks around the seeds has a high normalized energy.
(3) **Calibration**: an overfitting model becomes overconfident, and the gap between
mean confidence and actual accuracy (Expected Calibration Error) quantifies it. (4)
**Stability**: replaying the same protocol with other draws of the labeled set, the
disagreement rate of the predictions on the same points measures the model variance.
(5) **Sensitivity to label noise**: a growing fraction of the seeds is corrupted and the
slope of the degradation is measured. Beware of the direction of reading, which the
measurement contradicts: on these data it is the smoothest graph that collapses the most
(-0.182 at c=0.50 versus -0.051 at c=0.12), because a wrong seed is read there by every
point and shifts the class masses the CMN rule depends on, whereas at a small scale its
influence stays confined to its component. This slope therefore measures the reach of a
labeling error, not the capacity. Besides these five instruments on the model itself, the module also quantifies
the overfitting of the **procedure**: the selection optimism grows like the expectation
of the maximum of m noisy estimators, and the dedicated function traces that growth as a
function of the grid size. On the prevention side, the module provides the
**one-standard-error** rule (keep the smoothest model whose score stays within one
standard error of the best), the **group-wise** split of the seeds into a fitting set
and a validation set (essential here, because seeds taken from the same GPS trajectory
do not make an independent validation), and the pieces needed to stop the learning of
sigma on a held-out criterion rather than on the convergence of the entropy objective.

FILE LAYOUT
-----------
1. `interpolation_residual`      : checks that the training error is zero by construction.
2. `dirichlet_energy`            : energy of the solution, raw and normalized.
3. `influence_statistics`        : effective capacity (number of influential seeds, maximum influence).
4. `confidence_metrics`          : confidence, accuracy, ECE, entropy of the predictions.
5. `prediction_disagreement`     : stability of the predictions across draws.
6. `corrupt_seed_labels`         : controlled corruption of the seed labels.
7. `selection_optimism_curve`    : selection optimism as a function of the grid size.
8. `simplicity_key`              : simplicity (smoothness) order of a configuration.
9. `one_standard_error_rule`     : selection of the smoothest model within one standard error of the best.
10. `split_seeds_by_group`       : split of the seeds into fitting / validation, by disjoint groups.

Reference: X. Zhu, Z. Ghahramani, J. Lafferty, ICML 2003 (see `docs/PAPER.pdf`).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import scipy.linalg
from sklearn.metrics import accuracy_score


# =============================================================================
# 1. THE TRAINING ERROR IS ZERO BY CONSTRUCTION
# =============================================================================
def interpolation_residual(
    F: np.ndarray,
    L_idx: np.ndarray,
    y_L: np.ndarray,
    classes: np.ndarray,
) -> dict[str, float]:
    """
    Measure the gap between the harmonic solution on L and the imposed labels.

    The boundary condition of the variational problem imposes F(x_i, :) = one_hot(y_i)
    for every i in L: this function must therefore return a zero residual up to machine
    precision, and a training accuracy of 1.0, **for any value of the
    hyperparameters**. This is why the classic "training error versus test error"
    diagnostic is useless here, and why the instruments that follow are needed.
    """
    F_L = np.asarray(F)[np.asarray(L_idx)]
    target = np.zeros_like(F_L)
    for c_i, c in enumerate(classes):
        target[y_L == c, c_i] = 1.0
    residual = float(np.max(np.abs(F_L - target))) if len(F_L) else 0.0
    train_pred = np.asarray(classes)[np.argmax(F_L, axis=1)] if len(F_L) else np.empty(0)
    return {
        "max_interpolation_residual": residual,
        "train_accuracy": float(accuracy_score(y_L, train_pred)) if len(F_L) else 1.0,
        "n_labeled": int(len(F_L)),
    }


# =============================================================================
# 2. DIRICHLET ENERGY: HOW RUGGED IS THE SOLUTION?
# =============================================================================
def dirichlet_energy(W: np.ndarray, F: np.ndarray) -> dict[str, float]:
    """
    Compute the Dirichlet energy E(F) = (1/2) sum_{i,j} w_ij ||F_i - F_j||^2.

    The raw energy is not comparable from one value of sigma to another, since the
    weights w_ij change scale with sigma. The **normalized energy** E / (sum of the
    weights) is therefore returned too; it reads as the mean squared variation of the
    solution along an edge, weighted by the weight of that edge. A smooth solution has a
    low normalized energy; a solution that forms peaks around each seed, the signature of
    a high-capacity model, has a high normalized energy. The value is bounded by 2 (two
    exactly opposite classes across an edge).
    """
    W = np.asarray(W, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    # E = trace(F^T Delta F) with Delta = D - W, computed without forming Delta:
    #   trace(F^T D F) = sum_i d_i ||F_i||^2 ;  trace(F^T W F) = sum_ij w_ij <F_i, F_j>
    d = W.sum(axis=1)
    quad_d = float(np.sum(d * np.sum(F * F, axis=1)))
    quad_w = float(np.sum(F * (W @ F)))
    energy = quad_d - quad_w  # = (1/2) sum_ij w_ij ||F_i - F_j||^2
    total_weight = float(W.sum())
    return {
        "dirichlet_energy": energy,
        "dirichlet_energy_normalized": energy / total_weight if total_weight > 0 else np.nan,
        "total_edge_weight": total_weight,
    }


# =============================================================================
# 3. EFFECTIVE CAPACITY: HOW MANY SEEDS ACTUALLY DECIDE?
# =============================================================================
def influence_statistics(
    W: np.ndarray,
    L_idx: np.ndarray,
    U_idx: np.ndarray,
    epsilon_reg: float = 1e-10,
    max_seeds: int = 400,
) -> dict[str, float]:
    """
    Compute the influence matrix S = Delta_UU^{-1} W_UL and summarize its concentration.

    The harmonic solution is linear in the labels: F_U = S F_L, and the rows of S sum to
    1 when every connected component contains a seed. Row i is therefore a probability
    distribution over the seeds: it says which seed decides the fate of point i. Two
    summaries follow.

    - `effective_seeds`: the participation ratio
      (sum_j s_ij)^2 / sum_j s_ij^2 = 1 / sum_j s_ij^2 for a normalized row.
      It equals l when all seeds weigh equally (maximally smooth model, high bias) and
      1 when a single seed decides (the model degenerates into a nearest neighbour:
      maximal capacity, maximal variance). It is **the** capacity measure of this
      model, and it consumes no test label.
    - `single_seed_dominated_frac`: fraction of unlabeled points for which a single
      seed captures more than half of the influence.

    The computation needs l extra solves (one per seed) sharing the same Cholesky
    factorization; it is therefore capped at `max_seeds` seeds to stay cheap at large
    labeling budgets.
    """
    L_idx = np.asarray(L_idx)
    U_idx = np.asarray(U_idx)
    u, l = len(U_idx), len(L_idx)
    if u == 0 or l == 0:
        return {"effective_seeds_median": np.nan, "effective_seeds_p10": np.nan,
                "effective_seeds_frac": np.nan, "max_influence_median": np.nan,
                "single_seed_dominated_frac": np.nan, "n_seeds_used": 0}

    # Beyond max_seeds, a subset of the seeds is sampled: the statistics are then
    # relative to that subset (the `effective_seeds_frac` ratio stays interpretable
    # because it is relative to the number of seeds actually used).
    if l > max_seeds:
        step = int(np.ceil(l / max_seeds))
        L_used = L_idx[::step]
    else:
        L_used = L_idx
    l_used = len(L_used)

    d = W.sum(axis=1)
    A = -W[np.ix_(U_idx, U_idx)]
    A.flat[:: u + 1] += d[U_idx] + epsilon_reg
    B = W[np.ix_(U_idx, L_used)]

    try:
        c, lower = scipy.linalg.cho_factor(A, lower=True, check_finite=False)
        S = scipy.linalg.cho_solve((c, lower), B, check_finite=False)
    except (scipy.linalg.LinAlgError, ValueError):
        S = np.linalg.lstsq(A, B, rcond=None)[0]

    S = np.clip(S, 0.0, None)
    row_sum = S.sum(axis=1)
    # Points with no influence at all (seedless component) are excluded: their
    # prediction is the uniform distribution, they say nothing about the capacity.
    ok = row_sum > 1e-12
    if not np.any(ok):
        return {"effective_seeds_median": np.nan, "effective_seeds_p10": np.nan,
                "effective_seeds_frac": np.nan, "max_influence_median": np.nan,
                "single_seed_dominated_frac": np.nan, "n_seeds_used": int(l_used)}

    P = S[ok] / row_sum[ok, None]
    eff = 1.0 / np.sum(P * P, axis=1)
    max_infl = P.max(axis=1)
    return {
        "effective_seeds_median": float(np.median(eff)),
        "effective_seeds_p10": float(np.percentile(eff, 10.0)),
        "effective_seeds_frac": float(np.median(eff) / float(l_used)),
        "max_influence_median": float(np.median(max_infl)),
        "single_seed_dominated_frac": float(np.mean(max_infl > 0.5)),
        "n_seeds_used": int(l_used),
    }


# =============================================================================
# 4. CALIBRATION: IS THE MODEL OVERCONFIDENT?
# =============================================================================
def confidence_metrics(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    classes: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """
    Measure the calibration of the predictions: confidence, accuracy, ECE and entropy.

    An overfitting model becomes overconfident: it assigns probabilities close to 1 to
    wrong predictions. Three quantities detect it.

    - `mean_confidence` - `accuracy`: the mean excess of confidence. Positive = overconfidence.
    - `ece` (Expected Calibration Error): weighted mean, over `n_bins` confidence bins,
      of the gap |accuracy of the bin - confidence of the bin|. It is the standard
      measure of the mismatch between stated confidence and actual success.
    - `mean_entropy`: mean entropy of the predictions, normalized by log(C) to be
      comparable between the binary and the multiclass case. It drops when the model
      becomes peremptory; it is exactly the quantity that learning sigma by entropy
      minimization tries to reduce, which explains its tendency to push towards
      overconfident models.
    """
    P = np.asarray(probabilities, dtype=np.float64)
    if P.ndim == 1:  # binary vector f_u: probability of class 1
        P = np.column_stack([1.0 - P, P])
    y_true = np.asarray(y_true)
    classes = np.asarray(classes)
    if len(P) == 0:
        return {"mean_confidence": np.nan, "accuracy": np.nan, "overconfidence": np.nan,
                "ece": np.nan, "mean_entropy": np.nan}

    # Defensive renormalization. On a very fragmented graph (tiny sigma), a row can be
    # numerically zero: the solve failed on a component without a usable seed.
    # Semantically, the model then has NO information about this point; it is assigned
    # the uniform distribution, which avoids counting a zero confidence (which makes no
    # sense) in the calibration averages.
    row = P.sum(axis=1, keepdims=True)
    degenerate = (row <= 1e-12).ravel()
    P = np.where(degenerate[:, None], 1.0 / P.shape[1], P / np.where(row > 1e-12, row, 1.0))

    conf = P.max(axis=1)
    pred = classes[np.argmax(P, axis=1)]
    correct = (pred == y_true).astype(np.float64)
    acc = float(correct.mean())

    # ECE: split into equal-width confidence bins over [0, 1].
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if not np.any(m):
            continue
        ece += float(np.mean(m)) * abs(float(correct[m].mean()) - float(conf[m].mean()))

    P_safe = np.clip(P, 1e-15, 1.0)
    ent = -np.sum(P_safe * np.log(P_safe), axis=1) / np.log(max(len(classes), 2))
    return {
        "degenerate_frac": float(np.mean(degenerate)),
        "mean_confidence": float(conf.mean()),
        "accuracy": acc,
        "overconfidence": float(conf.mean()) - acc,
        "ece": float(ece),
        "mean_entropy": float(ent.mean()),
    }


# =============================================================================
# 5. STABILITY: DOES THE MODEL SAY THE SAME THING WHEN THE SEEDS CHANGE?
# =============================================================================
def prediction_disagreement(predictions: Sequence[np.ndarray]) -> dict[str, float]:
    """
    Measure the model variance through the disagreement between predictions obtained
    from different draws of the labeled set, on **the same points**.

    A high-capacity model depends strongly on the seeds it is given: two draws of the
    same size produce different predictions. The mean disagreement rate per pair of
    draws is a direct estimate of this variance, and it is computed **without any test
    label**: it is therefore a diagnostic usable in a real setting, where test labels
    do not exist.

    - `mean_pairwise_disagreement`: mean, over all pairs of draws, of the fraction of
      points where the two predictions differ.
    - `unstable_point_frac`: fraction of points that do not receive the same class in
      every draw.
    """
    preds = [np.asarray(p) for p in predictions]
    if len(preds) < 2:
        return {"mean_pairwise_disagreement": np.nan, "unstable_point_frac": np.nan,
                "n_draws": len(preds)}
    n = len(preds[0])
    if any(len(p) != n for p in preds):
        raise ValueError("All predictions must cover the same number of points.")

    diffs: list[float] = []
    for a in range(len(preds)):
        for b in range(a + 1, len(preds)):
            diffs.append(float(np.mean(preds[a] != preds[b])))

    stacked = np.vstack(preds)
    unstable = np.mean([len(np.unique(stacked[:, i])) > 1 for i in range(n)])
    return {
        "mean_pairwise_disagreement": float(np.mean(diffs)),
        "unstable_point_frac": float(unstable),
        "n_draws": len(preds),
    }


# =============================================================================
# 6. SENSITIVITY TO LABEL NOISE
# =============================================================================
def corrupt_seed_labels(
    y_L: np.ndarray,
    rate: float,
    classes: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """
    Replace a fraction `rate` of the seed labels by another class drawn uniformly,
    while guaranteeing that at least one seed of each class stays correct.

    The slope of the accuracy degradation as a function of `rate` measures the **reach**
    of a labeling error. Intuitively one expects a high-capacity model to memorize the
    wrong seed and therefore to be the most fragile; on Geolife the opposite happens,
    for two combined reasons. On the one hand, at a large scale every unlabeled point
    averages almost all the seeds (35.8 effective seeds out of 50 at c=0.50) and a wrong
    seed also shifts the estimated class masses the CMN rule depends on: the error is
    global. On the other hand, at a small scale the influence of a seed stays confined
    to its connected component, and a large fraction of the points receives no
    influence at all (47 % at c=0.03), so it cannot be contaminated. This slope must be
    read as a measure of reach, not of capacity, and crossed with
    `calib_degenerate_frac` to know which part of the dataset is actually propagated.
    """
    y_L = np.asarray(y_L).copy()
    classes = np.asarray(classes)
    n = len(y_L)
    n_flip = int(round(float(rate) * n))
    if n_flip <= 0:
        return y_L, 0

    # One seed per class is protected: without it, a class can vanish from L and the
    # problem changes nature (it is no longer noise, it is a missing class).
    protected: list[int] = []
    for c in classes:
        pos = np.flatnonzero(y_L == c)
        if len(pos) > 0:
            protected.append(int(pos[0]))
    candidates = np.setdiff1d(np.arange(n), np.array(protected, dtype=int))
    n_flip = min(n_flip, len(candidates))
    if n_flip <= 0:
        return y_L, 0

    flip_idx = rng.choice(candidates, size=n_flip, replace=False)
    for i in flip_idx:
        others = classes[classes != y_L[i]]
        y_L[i] = others[rng.integers(0, len(others))]
    return y_L, int(n_flip)


# =============================================================================
# 7. OVERFITTING OF THE SELECTION PROCEDURE
# =============================================================================
def selection_optimism_curve(
    scores: np.ndarray,
    grid_sizes: Sequence[int],
    n_resamples: int = 2000,
    seed: int = 42,
) -> list[dict[str, float]]:
    """
    Trace the selection optimism as a function of the number of configurations evaluated.

    Principle: if m configurations are evaluated on a test set and the maximum is
    reported, what is reported is the expectation of the maximum of m noisy estimators,
    which grows with m even when all configurations are of identical quality. The
    function draws `n_resamples` random subsets of size m among the observed scores and
    returns, for each m, the mean gap between the maximum of the subset and the score of
    a configuration drawn at random. This gap is the optimism one grants oneself by
    reporting the best point of a grid sweep.

    Parameters
    ----------
    scores : np.ndarray of shape (n_configs,) or (n_configs, n_folds)
        Observed outer scores. If 2D, the mean over the folds is used.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim == 2:
        scores = np.nanmean(scores, axis=1)
    scores = scores[np.isfinite(scores)]
    n_cfg = len(scores)
    if n_cfg < 2:
        return []

    rng = np.random.default_rng(seed)
    baseline = float(np.mean(scores))
    rows: list[dict[str, float]] = []
    for m in grid_sizes:
        m_eff = int(min(max(1, m), n_cfg))
        maxima = np.empty(n_resamples, dtype=np.float64)
        for r in range(n_resamples):
            maxima[r] = np.max(rng.choice(scores, size=m_eff, replace=False))
        rows.append({
            "grid_size": m_eff,
            "expected_max": float(np.mean(maxima)),
            "expected_single": baseline,
            "optimism": float(np.mean(maxima)) - baseline,
            "std_max": float(np.std(maxima)),
        })
    return rows


# =============================================================================
# 8-9. PREVENTION: ONE-STANDARD-ERROR RULE
# =============================================================================
def simplicity_key(sigma_factor: float, k_neighbors: int | None) -> tuple[float, float]:
    """
    Simplicity (smoothness) order of a configuration: larger = smoother.

    Two levers control the capacity of the harmonic model, and both go the same way: a
    larger sigma widens the RBF kernel and smooths the solution; a denser graph (larger
    k, the dense graph being the limit) multiplies the propagation paths and smooths as
    well. The key therefore puts sigma first and the graph density second, the dense
    graph being treated as an infinite k.
    """
    k_eff = float("inf") if (k_neighbors is None or int(k_neighbors) < 0) else float(k_neighbors)
    return (float(sigma_factor), k_eff)


def one_standard_error_rule(
    candidates: Sequence[dict[str, Any]],
    score_key: str = "score_mean",
    std_key: str = "score_std",
    n_key: str | None = "n_folds",
) -> dict[str, Any]:
    """
    Apply the one-standard-error rule: keep the **smoothest** model whose score stays
    within one standard error of the best observed score.

    Rationale: the inner-loop scores are noisy, and taking their argmax selects the
    noise as much as the signal — this is precisely the mechanism quantified by
    `selection_optimism_curve`. The one-standard-error rule, customary for choosing the
    penalty parameter in penalized regression, replaces the argmax by the most
    regularized model that stays statistically indistinguishable from the best. It
    gives up a little inner score to reduce the variance of the selection.

    Parameters
    ----------
    candidates : list of dicts holding at least `score_key`, `std_key`,
        `sigma_factor` and `k_neighbors`.
    n_key : str | None
        Key giving the number of folds; if given, the threshold uses the standard error
        std / sqrt(n) rather than the raw standard deviation.

    Returns
    -------
    dict: the selected configuration, augmented with `best_score`, `threshold` and
    `score_sacrificed` (gap to the best inner score).
    """
    cands = [c for c in candidates if c.get(score_key) is not None and np.isfinite(float(c[score_key]))]
    if not cands:
        raise ValueError("No usable candidate.")

    best = max(cands, key=lambda c: float(c[score_key]))
    best_score = float(best[score_key])
    std = float(best.get(std_key) or 0.0)
    if n_key is not None and best.get(n_key):
        std = std / np.sqrt(max(1.0, float(best[n_key])))
    threshold = best_score - std

    within = [c for c in cands if float(c[score_key]) >= threshold]
    chosen = max(
        within,
        key=lambda c: simplicity_key(float(c["sigma_factor"]), c.get("k_neighbors")),
    )
    out = dict(chosen)
    out["best_score"] = best_score
    out["threshold"] = float(threshold)
    out["score_sacrificed"] = best_score - float(chosen[score_key])
    out["n_within_one_se"] = len(within)
    return out


# =============================================================================
# 10. PREVENTION: SEED VALIDATION BY DISJOINT GROUPS
# =============================================================================
def split_seeds_by_group(
    y: np.ndarray,
    L_idx: np.ndarray,
    groups: np.ndarray,
    classes: np.ndarray,
    val_fraction: float = 0.34,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split the labeled set L into a fitting set and a validation set, **by whole
    groups** (trajectories) and keeping every class on both sides.

    Why by groups: two seeds taken from the same GPS trajectory are almost the same
    point. Validating a hyperparameter on seeds drawn at random within L would amount to
    validating on points already seen, and the resulting estimate would be as optimistic
    as the point-wise split is for the final evaluation. Splitting by trajectories
    instead provides an honest validation signal, usable to stop the learning of sigma
    or to break ties between hyperparameters without touching the test fold.

    Returns
    -------
    (L_fit, L_val): global indices, sorted, disjoint, whose union is L_idx.
    """
    y = np.asarray(y)
    L_idx = np.asarray(L_idx)
    groups = np.asarray(groups)
    classes = np.asarray(classes)
    rng = np.random.default_rng(seed)

    fit_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for c in classes:
        idx_c = L_idx[y[L_idx] == c]
        if len(idx_c) == 0:
            continue
        g_c = np.unique(groups[idx_c])
        if len(g_c) < 2:
            # A single labeled trajectory for this class: impossible to validate by
            # groups without emptying the fitting set. Everything goes to the fitting side.
            fit_parts.append(idx_c)
            continue
        n_val_g = max(1, min(len(g_c) - 1, int(round(val_fraction * len(g_c)))))
        val_g = rng.choice(g_c, size=n_val_g, replace=False)
        in_val = np.isin(groups[idx_c], val_g)
        val_parts.append(idx_c[in_val])
        fit_parts.append(idx_c[~in_val])

    L_fit = np.sort(np.concatenate(fit_parts)) if fit_parts else np.empty(0, dtype=np.int64)
    L_val = np.sort(np.concatenate(val_parts)) if val_parts else np.empty(0, dtype=np.int64)

    if len(L_val) > 0:
        g_fit = set(groups[L_fit].tolist())
        g_val = set(groups[L_val].tolist())
        if g_fit & g_val:
            raise RuntimeError(f"Group leakage between fitting and validation: {g_fit & g_val}")
    return L_fit, L_val
