"""
Leakage-free cross-validation for harmonic semi-supervised learning.

WHAT THIS MODULE DOES (introductory paragraph)
----------------------------------------------
This module implements a complete *nested* cross-validation protocol for the harmonic
energy-minimization model of Zhu, Ghahramani & Lafferty (ICML 2003) as implemented in
`src/harmonic_solver.py`. The problem is the following: the harmonic model is
**transductive** (it solves a linear system on the WHOLE graph of the n points, labeled L
and unlabeled U together) and it has sensitive hyperparameters — the scale sigma of the
RBF kernel, the degree k of the k-NN graph, and the decision rule (raw threshold 'thresh'
versus Class Mass Normalization 'cmn'). Until now, in this repository, these
hyperparameters were fixed *a priori* (sigma = c * d_med with c chosen by hand) or swept
and then compared directly on the test labels, which overestimates the real performance.
This module fixes that in three steps. (1) It builds folds that respect the dependence
structure of GPS data: two consecutive points of the same trajectory are almost
identical, so a point-wise split would mix the same trajectory between training and test
and produce an artificially high accuracy; the split is therefore made by **disjoint
groups** (trajectory, or even user) via `StratifiedGroupKFold`, the point-wise split being
kept only as a control to *measure* that leakage. (2) For each outer fold, the
hyperparameters are chosen by an **inner** cross-validation that only uses the labels of
the training subset; the outer fold, never seen during selection, is used only to
estimate performance. The labels of the test points are used only when computing the
final metric: the test points stay in the graph as unlabeled points (this is exactly the
transductive setting), and both d_med and the weights W depend only on X, so no label
information leaks through the graph construction. (3) Since the regime of interest for
the method is the one with very few labels, the protocol is repeated for several labeling
budgets l (for example l = 10, l = 50, then "all training points"), with several random
draws of the labeled subset to measure the variance due to that draw. On top of the
unbiased nested estimate, the module returns (a) the complete inner score surface (useful
to see where the optimum lies in sigma and in k), (b) an "oracle" bound obtained by
selecting the hyperparameter directly on the test fold, which quantifies the optimism of
the selection, and (c) a supervised 1-NN reference trained on the same labeled sets. All
functions are deterministic for a fixed seed and free of side effects: the orchestration,
the CSV/JSON files and the figures are produced by `experiments/appendix6_geolife_cv.py`.

FILE LAYOUT
-----------
1. `GraphConfig`            : one point of the hyperparameter grid (sigma_factor, k, implicit rule).
2. `make_cv_folds`          : cross-validation folds, by disjoint groups or point-wise.
3. `describe_folds`         : audit of the fold composition (classes, groups, sizes).
4. `select_labeled_indices` : draw of the labeled set L inside a training fold.
5. `fold_metrics`           : metrics of a fold (accuracy, balanced accuracy, macro-F1, recalls).
6. `evaluate_harmonic_fold` : one harmonic solve + evaluation of both decision rules.
7. `one_nn_fold`            : supervised 1-NN reference on the same fold.
8. `nested_cross_validate`  : the complete nested loop (core of the module).
9. `cross_validate_fixed`   : plain (non-nested) CV with fixed hyperparameters, to compare protocols.

Reference: X. Zhu, Z. Ghahramani, J. Lafferty, "Semi-Supervised Learning Using Gaussian
Fields and Harmonic Functions", ICML 2003 (see `docs/PAPER.pdf`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from src.harmonic_solver import HarmonicSolver

# Metrics available as the selection criterion of the inner loop.
METRIC_KEYS = ("acc", "bal_acc", "macro_f1")

# The two decision rules of the paper: raw threshold (argmax of F_U) and
# Class Mass Normalization (reweighting by the priors estimated on L).
DECISION_RULES = ("thresh", "cmn")


# =============================================================================
# 1. HYPERPARAMETER GRID
# =============================================================================
@dataclass(frozen=True)
class GraphConfig:
    """
    One point of the graph hyperparameter grid.

    Parameters
    ----------
    sigma_factor : float
        Factor c such that sigma = c * d_med, where d_med is the median Euclidean
        distance between pairs of points of X. The grid is expressed in multiples of
        d_med (and not in absolute value) so that it stays comparable from one dataset
        to another; d_med depends only on X, never on the labels.
    k_neighbors : int | None
        None  -> dense RBF graph (every pair has a non-zero weight).
        k >= 1 -> sparse symmetrized k-NN graph (far fewer edges, better conditioned
        Laplacian, but risk of connected components without a seed).
    knn_symmetrization : {'average', 'union'}
        Symmetrization mode of the k-NN graph (ignored if k_neighbors is None).
    """

    sigma_factor: float
    k_neighbors: int | None = None
    knn_symmetrization: Literal["average", "union"] = "average"

    @property
    def graph_label(self) -> str:
        """Short, readable label of the graph type, for the CSV files and the figures."""
        if self.k_neighbors is None:
            return "dense"
        return f"knn{self.k_neighbors}"

    @property
    def label(self) -> str:
        """Full label of the configuration, unique within the grid."""
        return f"c={self.sigma_factor:.2f}|{self.graph_label}"


def build_graph_grid(
    sigma_factors: Sequence[float],
    k_values: Sequence[int | None],
    knn_symmetrization: Literal["average", "union"] = "average",
) -> list[GraphConfig]:
    """
    Return the Cartesian product (sigma_factor x k) of the hyperparameter grid.

    The decision rule ('thresh' / 'cmn') is NOT part of this product: both rules are
    derived from the same harmonic vector F_U without recomputation, so they are
    evaluated for free for every configuration and selected at the same time.
    """
    return [
        GraphConfig(sigma_factor=float(c), k_neighbors=k, knn_symmetrization=knn_symmetrization)
        for c in sigma_factors
        for k in k_values
    ]


# =============================================================================
# 2. FOLD CONSTRUCTION (the critical anti-leakage step)
# =============================================================================
def make_cv_folds(
    y: np.ndarray,
    groups: np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> list[np.ndarray]:
    """
    Build `n_splits` cross-validation folds and return the TEST indices.

    Two regimes:
    - `groups` given (e.g. `traj_id` or `user_id`): `StratifiedGroupKFold` is used,
      which puts each group entirely in a single fold while balancing the class
      proportions as well as possible. This is the correct protocol for GPS time
      series: no point of a test trajectory can serve as a training seed.
    - `groups=None`: point-wise `StratifiedKFold`. This protocol is *deliberately
      optimistic* and is kept only as a control, to quantify the leakage introduced
      by ignoring the trajectory structure.

    Returns
    -------
    folds : list[np.ndarray]
        `folds[k]` holds the (sorted) indices of the test points of fold k.
        The folds are disjoint and their union is {0, ..., n-1}.
    """
    y = np.asarray(y)
    n = len(y)
    X_dummy = np.zeros((n, 1))  # sklearn splitters require an X, unused here

    if groups is None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = [np.sort(test_idx) for _, test_idx in splitter.split(X_dummy, y)]
    else:
        groups = np.asarray(groups)
        n_groups = len(np.unique(groups))
        if n_groups < n_splits:
            raise ValueError(
                f"n_splits={n_splits} > number of available groups ({n_groups}). "
                "Reduce n_splits or use a finer grouping."
            )
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = [np.sort(test_idx) for _, test_idx in splitter.split(X_dummy, y, groups=groups)]

    # Explicit check: exact partition of the set of points.
    concat = np.sort(np.concatenate(folds))
    if not np.array_equal(concat, np.arange(n)):
        raise RuntimeError("The generated folds do not form a partition of {0,...,n-1}.")

    # Anti-leakage check: no group may appear in two folds.
    if groups is not None:
        for k, test_idx in enumerate(folds):
            g_test = set(np.unique(groups[test_idx]).tolist())
            train_idx = np.setdiff1d(np.arange(n), test_idx, assume_unique=False)
            g_train = set(np.unique(groups[train_idx]).tolist())
            if g_test & g_train:
                raise RuntimeError(f"Group leakage detected in fold {k}: {g_test & g_train}")

    return folds


def describe_folds(
    y: np.ndarray,
    folds: Sequence[np.ndarray],
    groups: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """
    Audit the composition of each fold: size, number of groups, counts per class.

    Used to check a posteriori (and to archive in the results JSON) that every test
    fold does contain all the classes, a necessary condition for the balanced accuracy
    and the macro-F1 to be interpretable.
    """
    y = np.asarray(y)
    classes = np.unique(y)
    n = len(y)
    rows: list[dict[str, Any]] = []
    for k, test_idx in enumerate(folds):
        train_idx = np.setdiff1d(np.arange(n), test_idx)
        row: dict[str, Any] = {
            "fold": k,
            "n_test": int(len(test_idx)),
            "n_train": int(len(train_idx)),
            "n_classes_in_test": int(len(np.unique(y[test_idx]))),
            "all_classes_in_test": bool(len(np.unique(y[test_idx])) == len(classes)),
            "all_classes_in_train": bool(len(np.unique(y[train_idx])) == len(classes)),
        }
        if groups is not None:
            groups = np.asarray(groups)
            row["n_groups_test"] = int(len(np.unique(groups[test_idx])))
            row["n_groups_train"] = int(len(np.unique(groups[train_idx])))
        for c in classes:
            row[f"n_test_class_{int(c)}"] = int(np.sum(y[test_idx] == c))
        rows.append(row)
    return rows


# =============================================================================
# 3. DRAW OF THE LABELED SET L INSIDE A TRAINING FOLD
# =============================================================================
def select_labeled_indices(
    y: np.ndarray,
    train_idx: np.ndarray,
    budget: int | None,
    groups: np.ndarray | None = None,
    sampling: Literal["points", "groups"] = "points",
    seed: int = 0,
) -> np.ndarray:
    """
    Choose the labeled set L inside the training fold.

    Semi-supervised learning is only worthwhile when l is small: the whole training
    fold is therefore not labeled, only `budget` points are. The training points that
    are not kept are NOT removed from the graph: they stay in it as unlabeled points
    (they contribute to the geometry of the manifold), they are simply neither labeled
    nor scored. This is the realistic transductive regime.

    Parameters
    ----------
    budget : int | None
        None -> the whole training fold is labeled ("many labels" regime).
        int  -> total number of labeled points, spread as evenly as possible across
                the classes, with at least 1 seed per class (solvability condition
                of the harmonic system for each class).
    sampling : {'points', 'groups'}
        'points' -> point-by-point draw (protocol of Phases 1-2 of the repository).
        'groups' -> draw of whole groups (trajectories) until the budget is reached,
                    a more realistic protocol when labeling is done per trajectory,
                    and a harder one because the seeds are correlated.
    """
    y = np.asarray(y)
    train_idx = np.asarray(train_idx)
    classes = np.unique(y)
    n_classes = len(classes)

    # Trivial case: the whole training fold is labeled.
    if budget is None:
        return np.sort(train_idx)

    budget = int(budget)
    if budget < n_classes:
        raise ValueError(f"budget={budget} must be >= number of classes ({n_classes}).")
    if budget > len(train_idx):
        raise ValueError(f"budget={budget} > size of the training fold ({len(train_idx)}).")

    rng = np.random.default_rng(seed)

    # Split of the budget across the classes: equal shares, the remainder going to
    # the first classes (identical to `sample_stratified_split` in src/datasets.py).
    base = budget // n_classes
    rem = budget % n_classes
    per_class = [base + (1 if c_i < rem else 0) for c_i in range(n_classes)]

    if sampling == "points":
        parts: list[np.ndarray] = []
        for c_i, c in enumerate(classes):
            pool = train_idx[y[train_idx] == c]
            if len(pool) < per_class[c_i]:
                raise ValueError(
                    f"Class {c}: {len(pool)} points available in the training "
                    f"fold, {per_class[c_i]} requested."
                )
            parts.append(rng.choice(pool, size=per_class[c_i], replace=False))
        return np.sort(np.concatenate(parts))

    if sampling == "groups":
        if groups is None:
            raise ValueError("sampling='groups' requires the `groups` argument.")
        groups = np.asarray(groups)
        parts = []
        for c_i, c in enumerate(classes):
            pool = train_idx[y[train_idx] == c]
            g_ids = np.unique(groups[pool])
            order = rng.permutation(len(g_ids))
            taken: list[np.ndarray] = []
            collected = 0
            for g_pos in order:
                g_idx = pool[groups[pool] == g_ids[int(g_pos)]]
                remaining = per_class[c_i] - collected
                if remaining <= 0:
                    break
                if len(g_idx) <= remaining:
                    taken.append(g_idx)
                    collected += len(g_idx)
                else:
                    # Regular-step subsampling to cover the whole trajectory.
                    sel = np.linspace(0, len(g_idx) - 1, remaining, dtype=int)
                    taken.append(g_idx[sel])
                    collected += remaining
                    break
            if collected == 0:
                raise ValueError(f"Class {c}: no labelable trajectory in this fold.")
            parts.append(np.concatenate(taken))
        return np.sort(np.concatenate(parts))

    raise ValueError(f"Unknown sampling='{sampling}'. Choose 'points' or 'groups'.")


# =============================================================================
# 4. METRICS
# =============================================================================
def fold_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: np.ndarray,
) -> dict[str, Any]:
    """
    Compute the metrics of a test fold.

    - `acc`      : overall accuracy (optimistic when the classes are imbalanced).
    - `bal_acc`  : mean of the per-class recalls; default selection criterion
                   because it is insensitive to imbalance (crucial for the Geolife
                   "natural imbalanced" scenario where 'car' weighs only ~11 %).
    - `macro_f1` : unweighted mean of the per-class F1 scores.
    - `recall_c` : recall of each class, to diagnose which class collapses
                   (typically the minority class with the 'thresh' rule).
    """
    labels = [int(c) for c in classes]
    out: dict[str, Any] = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
    }
    rec = recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    for c_i, c in enumerate(labels):
        out[f"recall_c{c}"] = float(rec[c_i])
    return out


# =============================================================================
# 5. EVALUATION OF A FOLD: ONE HARMONIC SOLVE, TWO DECISION RULES
# =============================================================================
def evaluate_harmonic_fold(
    W: np.ndarray,
    y: np.ndarray,
    L_idx: np.ndarray,
    score_idx: np.ndarray,
    classes: np.ndarray,
    solver: HarmonicSolver,
    compute_cond: bool = False,
    return_confusion: bool = False,
) -> dict[str, Any]:
    """
    Solve the harmonic system for a given labeled set L and evaluate on `score_idx`.

    Key points of the transductive protocol:
    - The unlabeled set U is the complement of L over the WHOLE dataset: it contains
      the test points (labels hidden) but also the training points not kept by the
      budget. This is intended: these points bring geometric information without
      bringing a label.
    - The weight matrix W is passed as an argument and not rebuilt here, because it
      depends only on (X, sigma, k): it is computed once per configuration and reused
      on every fold, which divides the total cost by the number of folds.
    - The CMN normalization estimates the priors on y[L] and the class masses over the
      whole of U; no test label is involved. The scoring itself is restricted to
      `score_idx`.
    """
    y = np.asarray(y)
    n = len(y)
    n_classes = len(classes)

    # U = complement of L (sorted indices, required by the searchsorted below).
    is_labeled = np.zeros(n, dtype=bool)
    is_labeled[L_idx] = True
    U_idx = np.flatnonzero(~is_labeled)

    # Safeguard: the scored points must be unlabeled (otherwise the model would be
    # evaluated on its own seeds, which is a direct leak).
    if np.any(is_labeled[score_idx]):
        raise RuntimeError("score_idx contains labeled points: label leakage.")

    # Boundary conditions: F_L = one-hot encoding of the known labels.
    y_L = y[L_idx]
    F_L = np.zeros((len(L_idx), n_classes), dtype=np.float64)
    for c_i, c in enumerate(classes):
        F_L[y_L == c, c_i] = 1.0

    t0 = time.perf_counter()
    F_U = solver.solve_harmonic(W, L_idx, U_idx, F_L, compute_cond=compute_cond)
    solve_time = time.perf_counter() - t0

    # Both decision rules are derived from the SAME F_U: the second one is free.
    pred_U = {
        "thresh": solver.predict_thresh(F_U, classes=classes),
        "cmn": solver.predict_cmn(F_U, y_L, classes=classes),
    }

    # Position of the scored points inside U (U_idx is sorted, so searchsorted
    # directly gives the mapping row of F_U <-> global index).
    pos = np.searchsorted(U_idx, score_idx)
    if not np.array_equal(U_idx[pos], score_idx):
        raise RuntimeError("score_idx is not a subset of U_idx.")

    y_score = y[score_idx]
    result: dict[str, Any] = {
        "n_labeled": int(len(L_idx)),
        "n_unlabeled_in_graph": int(len(U_idx)),
        "n_scored": int(len(score_idx)),
        "solve_time_s": float(solve_time),
        # Topology diagnostics filled in by `solve_harmonic` (useful for very sparse
        # k-NN graphs, where some components can end up without a seed).
        "n_components": int(solver.n_components_ or 0),
        "n_seedless_components": int(solver.n_seedless_components_ or 0),
        "n_isolated_unlabeled": int(solver.n_isolated_unlabeled_ or 0),
        "cond_number": float(solver.cond_number_) if solver.cond_number_ is not None else np.nan,
        # Check of Proposition 2 of the paper: the rows of F_U sum to 1.
        "mass_row_sum_err": float(
            np.max(np.abs(F_U.sum(axis=1) - 1.0)) if len(F_U) else 0.0
        ),
    }
    for rule in DECISION_RULES:
        m = fold_metrics(y_score, pred_U[rule][pos], classes)
        for key, val in m.items():
            result[f"{rule}_{key}"] = val
        if return_confusion:
            result[f"{rule}_confusion"] = confusion_matrix(
                y_score, pred_U[rule][pos], labels=[int(c) for c in classes]
            ).tolist()
    return result


def one_nn_fold(
    X: np.ndarray,
    y: np.ndarray,
    L_idx: np.ndarray,
    score_idx: np.ndarray,
    classes: np.ndarray,
) -> dict[str, Any]:
    """
    Supervised 1-NN reference trained only on L and evaluated on `score_idx`.

    This is the baseline used in the paper and in Phase 2 of the repository: it only
    sees the l labeled points and completely ignores the unlabeled points. The gap
    between the harmonic model and this baseline measures the real benefit of
    semi-supervision for the same labeling budget.
    """
    clf = KNeighborsClassifier(n_neighbors=1)
    clf.fit(X[L_idx], y[L_idx])
    y_pred = clf.predict(X[score_idx])
    return fold_metrics(y[score_idx], y_pred, classes)


# =============================================================================
# 6. NESTED CROSS-VALIDATION (core of the module)
# =============================================================================
def nested_cross_validate(
    X: np.ndarray,
    y: np.ndarray,
    graph_grid: Sequence[GraphConfig],
    groups: np.ndarray | None = None,
    budgets: Sequence[int | None] = (10, 50, None),
    n_label_draws: int = 2,
    n_outer: int = 5,
    n_inner: int = 3,
    criterion: str = "bal_acc",
    label_sampling: Literal["points", "groups"] = "points",
    solver_type: Literal["cholesky", "lu", "solve"] = "cholesky",
    d_med: float | None = None,
    seed: int = 42,
    dataset_name: str = "dataset",
    group_name: str = "trajectory",
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Complete nested cross-validation of the harmonic model.

    Nesting scheme
    --------------
        Outer loop k = 1..n_outer   (folds with disjoint groups)
            |- outer test fold      -> NEVER used to choose anything
            |- training fold        -> re-split into n_inner inner folds
                 |- for each configuration (sigma, k, rule): mean inner score
                 |- the winning configuration is frozen
            |- single evaluation of the winning configuration on the outer fold

    The returned estimate (mean of the outer scores) is unbiased with respect to the
    hyperparameter selection, unlike a plain grid sweep evaluated on the test set.

    Important design points
    -----------------------
    1. LOOP ORDER. The loop over configurations is the OUTERMOST one in the
       implementation (not in the logic): the matrix W depends only on (X, sigma, k),
       so it is built once per configuration and reused across all folds, budgets and
       draws. Total cost: |grid| graph constructions instead of |grid| x n_folds.
    2. PAIRED COMPARISON. The labeled sets L are drawn ONCE BEFORE the loop over the
       configurations and stored. All configurations are therefore compared on exactly
       the same labeled sets: the variance of the labeling draw does not pollute the
       comparison between hyperparameters.
    3. BUDGETS. `budgets` lists the sizes l of the labeled set. `None` means "the whole
       training fold is labeled". Finite budgets are repeated `n_label_draws` times
       (different draws); `None` is evaluated only once since there is no draw
       randomness.
    4. DECISION RULE. 'thresh' and 'cmn' are treated as one more hyperparameter,
       selected by the inner loop just like sigma and k.

    Returns
    -------
    dict with the keys:
        'inner_records'     : list of dicts, one per (config, outer fold, budget, draw, inner fold).
        'outer_records'     : list of dicts, one per (config, outer fold, budget, draw).
        'selection_records' : one dict per (outer fold, budget, draw): selected config,
                              inner score, outer score, oracle, 1-NN baseline.
        'summary_records'   : aggregation per budget (mean +/- std over folds and draws).
        'fold_audit'        : composition of the outer and inner folds.
        'meta'              : parameters, d_med, computation time, number of solves.
        'outer_folds'       : test indices of each outer fold.
        'outer_labeled_sets': {(fold, budget, draw): L}, the exact outer labeled sets, to
                              replay another selection rule on the same draws (budget
                              None is kept as is).
    """
    t_start = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    n = len(y)
    classes = np.unique(y)
    graph_grid = list(graph_grid)

    if criterion not in METRIC_KEYS:
        raise ValueError(f"Unknown criterion='{criterion}'. Choose among {METRIC_KEYS}.")

    # d_med depends only on X: no label information enters sigma.
    if d_med is None:
        from src.datasets import compute_median_distance

        d_med = compute_median_distance(X, max_samples=n, seed=seed)
    d_med = float(d_med)

    # -------------------------------------------------------------------------
    # (a) Outer folds, then inner folds inside each training fold
    # -------------------------------------------------------------------------
    outer_folds = make_cv_folds(y, groups=groups, n_splits=n_outer, seed=seed)
    all_idx = np.arange(n)
    outer_train: list[np.ndarray] = [np.setdiff1d(all_idx, te) for te in outer_folds]

    inner_folds: list[list[np.ndarray]] = []  # inner_folds[k][j] = GLOBAL indices of the inner test fold
    for k in range(n_outer):
        tr = outer_train[k]
        g_loc = None if groups is None else np.asarray(groups)[tr]
        # The inner folds are computed in the local index space of the training fold,
        # then mapped back to global indices.
        loc_folds = make_cv_folds(y[tr], groups=g_loc, n_splits=n_inner, seed=seed + 1000 + k)
        inner_folds.append([np.sort(tr[lf]) for lf in loc_folds])

    # -------------------------------------------------------------------------
    # (b) Draw and store ALL the labeled sets beforehand
    #     (paired comparison between configurations, see point 2 above)
    # -------------------------------------------------------------------------
    budget_draws: list[tuple[int | None, int]] = []
    for b in budgets:
        n_draws = 1 if b is None else max(1, int(n_label_draws))
        for d in range(n_draws):
            budget_draws.append((b, d))

    outer_L: dict[tuple[int, int | None, int], np.ndarray] = {}
    inner_L: dict[tuple[int, int, int | None, int], np.ndarray] = {}
    for k in range(n_outer):
        for (b, d) in budget_draws:
            # Seed derived deterministically from (seed, k, budget, draw).
            s_out = seed + 7_000_000 + 1013 * k + 97 * (0 if b is None else int(b)) + d
            outer_L[(k, b, d)] = select_labeled_indices(
                y, outer_train[k], budget=b, groups=groups, sampling=label_sampling, seed=s_out
            )
            for j in range(n_inner):
                inner_tr = np.setdiff1d(outer_train[k], inner_folds[k][j])
                s_in = s_out + 31 * (j + 1)
                inner_L[(k, j, b, d)] = select_labeled_indices(
                    y, inner_tr, budget=b, groups=groups, sampling=label_sampling, seed=s_in
                )

    # -------------------------------------------------------------------------
    # (c) Supervised 1-NN baseline on exactly the same (fold, budget, draw)
    # -------------------------------------------------------------------------
    baseline_records: list[dict[str, Any]] = []
    for k in range(n_outer):
        for (b, d) in budget_draws:
            L = outer_L[(k, b, d)]
            m = one_nn_fold(X, y, L, outer_folds[k], classes)
            baseline_records.append(
                {
                    "dataset": dataset_name,
                    "protocol": group_name,
                    "model": "1nn",
                    "outer_fold": k,
                    "budget": -1 if b is None else int(b),
                    "draw": d,
                    "n_labeled": int(len(L)),
                    **m,
                }
            )

    # -------------------------------------------------------------------------
    # (d) Main loop: one graph construction per configuration,
    #     then all the solves (inner + outer) that reuse it
    # -------------------------------------------------------------------------
    inner_records: list[dict[str, Any]] = []
    outer_records: list[dict[str, Any]] = []
    n_solves = 0

    for cfg_i, cfg in enumerate(graph_grid):
        sigma = cfg.sigma_factor * d_med
        solver = HarmonicSolver(
            sigma=sigma,
            k_neighbors=cfg.k_neighbors,
            knn_symmetrization=cfg.knn_symmetrization,
            solver_type=solver_type,
        )
        t_build = time.perf_counter()
        W = solver.build_weight_matrix(X)
        build_time = time.perf_counter() - t_build

        # Fold-independent graph diagnostic: a zero minimum degree means an isolated
        # point, hence a singular Laplacian on the corresponding component.
        degrees = W.sum(axis=1)
        deg_min, deg_med = float(degrees.min()), float(np.median(degrees))

        if verbose:
            print(
                f"  [{cfg_i + 1:2d}/{len(graph_grid)}] {cfg.label:<18s} "
                f"sigma={sigma:7.4f}  build={build_time:5.2f}s  "
                f"deg_min={deg_min:.2e} deg_med={deg_med:8.2f}",
                flush=True,
            )

        common = {
            "dataset": dataset_name,
            "protocol": group_name,
            "config": cfg.label,
            "sigma_factor": cfg.sigma_factor,
            "sigma": float(sigma),
            "graph": cfg.graph_label,
            "k_neighbors": -1 if cfg.k_neighbors is None else int(cfg.k_neighbors),
            "deg_min": deg_min,
            "deg_median": deg_med,
        }

        for k in range(n_outer):
            for (b, d) in budget_draws:
                # --- inner loop: used ONLY to select the configuration
                for j in range(n_inner):
                    res = evaluate_harmonic_fold(
                        W, y, inner_L[(k, j, b, d)], inner_folds[k][j], classes, solver
                    )
                    n_solves += 1
                    inner_records.append(
                        {
                            **common,
                            "outer_fold": k,
                            "inner_fold": j,
                            "budget": -1 if b is None else int(b),
                            "draw": d,
                            **res,
                        }
                    )
                # --- outer evaluation: kept for ALL configurations so that the
                #     oracle bound can be computed too, but only one of them will be
                #     retained by the inner selection.
                res_out = evaluate_harmonic_fold(
                    W, y, outer_L[(k, b, d)], outer_folds[k], classes, solver
                )
                n_solves += 1
                outer_records.append(
                    {
                        **common,
                        "outer_fold": k,
                        "budget": -1 if b is None else int(b),
                        "draw": d,
                        **res_out,
                    }
                )

    # -------------------------------------------------------------------------
    # (e) Selection and aggregation (pure bookkeeping, no heavy numerical work)
    # -------------------------------------------------------------------------
    selection_records = _select_and_pair(
        inner_records, outer_records, baseline_records, graph_grid,
        n_outer=n_outer, budget_draws=budget_draws, criterion=criterion,
        dataset_name=dataset_name, group_name=group_name,
    )
    summary_records = _summarize_selection(
        selection_records, criterion=criterion, dataset_name=dataset_name, group_name=group_name
    )

    fold_audit = {
        "outer": describe_folds(y, outer_folds, groups),
        "inner": {
            str(k): describe_folds(y, inner_folds[k], groups) for k in range(n_outer)
        },
    }

    meta = {
        "dataset": dataset_name,
        "protocol": group_name,
        "n_samples": int(n),
        "n_features": int(X.shape[1]),
        "classes": [int(c) for c in classes],
        "class_counts": {int(c): int(np.sum(y == c)) for c in classes},
        "n_groups": None if groups is None else int(len(np.unique(groups))),
        "d_med": d_med,
        "n_outer": n_outer,
        "n_inner": n_inner,
        "budgets": ["all" if b is None else int(b) for b in budgets],
        "n_label_draws": int(n_label_draws),
        "label_sampling": label_sampling,
        "criterion": criterion,
        "seed": int(seed),
        "grid_size": len(graph_grid),
        "grid": [cfg.label for cfg in graph_grid],
        "n_harmonic_solves": int(n_solves),
        "elapsed_sec": float(time.perf_counter() - t_start),
    }

    return {
        "inner_records": inner_records,
        "outer_records": outer_records,
        "selection_records": selection_records,
        "summary_records": summary_records,
        "baseline_records": baseline_records,
        "fold_audit": fold_audit,
        "meta": meta,
        "outer_folds": outer_folds,
        "outer_labeled_sets": outer_L,
    }


def _select_and_pair(
    inner_records: list[dict[str, Any]],
    outer_records: list[dict[str, Any]],
    baseline_records: list[dict[str, Any]],
    graph_grid: Sequence[GraphConfig],
    n_outer: int,
    budget_draws: list[tuple[int | None, int]],
    criterion: str,
    dataset_name: str,
    group_name: str,
) -> list[dict[str, Any]]:
    """
    For each (outer fold, budget, draw), choose the configuration that maximizes the
    mean inner score, then read the corresponding outer score.

    Also produces two control quantities that are essential for interpretation:
    - `oracle_*`  : best outer score reachable on this fold, over all configurations.
                    The oracle - selected gap measures the optimism one would have had
                    by choosing the hyperparameters on the test set.
    - `*_best_cmn` / `*_best_thresh` : selection restricted to a single decision rule,
                    to compare 'thresh' and 'cmn' on an equal footing.
    """
    # Index: (cfg, k, budget, draw) -> inner mean per rule
    inner_sum: dict[tuple[str, int, int, int, str], list[float]] = {}
    for r in inner_records:
        for rule in DECISION_RULES:
            key = (r["config"], r["outer_fold"], r["budget"], r["draw"], rule)
            inner_sum.setdefault(key, []).append(float(r[f"{rule}_{criterion}"]))

    outer_idx: dict[tuple[str, int, int, int], dict[str, Any]] = {
        (r["config"], r["outer_fold"], r["budget"], r["draw"]): r for r in outer_records
    }
    base_idx: dict[tuple[int, int, int], dict[str, Any]] = {
        (r["outer_fold"], r["budget"], r["draw"]): r for r in baseline_records
    }

    rows: list[dict[str, Any]] = []
    for k in range(n_outer):
        for (b, d) in budget_draws:
            b_key = -1 if b is None else int(b)

            # Mean inner score of each candidate (config x rule).
            cands: list[tuple[float, str, str]] = []
            for cfg in graph_grid:
                for rule in DECISION_RULES:
                    vals = inner_sum.get((cfg.label, k, b_key, d, rule))
                    if vals:
                        cands.append((float(np.mean(vals)), cfg.label, rule))
            if not cands:
                continue

            # Deterministic sort: decreasing score, then increasing labels to break
            # ties reproducibly.
            cands.sort(key=lambda t: (-t[0], t[1], t[2]))
            best_inner, best_cfg, best_rule = cands[0]

            out_r = outer_idx[(best_cfg, k, b_key, d)]
            row: dict[str, Any] = {
                "dataset": dataset_name,
                "protocol": group_name,
                "outer_fold": k,
                "budget": b_key,
                "draw": d,
                "n_labeled": out_r["n_labeled"],
                "n_scored": out_r["n_scored"],
                "selected_config": best_cfg,
                "selected_sigma_factor": out_r["sigma_factor"],
                "selected_sigma": out_r["sigma"],
                "selected_graph": out_r["graph"],
                "selected_k": out_r["k_neighbors"],
                "selected_rule": best_rule,
                f"inner_{criterion}": best_inner,
            }
            for mk in METRIC_KEYS:
                row[f"outer_{mk}"] = float(out_r[f"{best_rule}_{mk}"])

            # Selection restricted to each decision rule.
            for rule in DECISION_RULES:
                sub = [c for c in cands if c[2] == rule]
                if sub:
                    bi, bc, _ = sub[0]
                    o = outer_idx[(bc, k, b_key, d)]
                    row[f"best_{rule}_config"] = bc
                    row[f"inner_{criterion}_{rule}"] = bi
                    for mk in METRIC_KEYS:
                        row[f"outer_{mk}_{rule}"] = float(o[f"{rule}_{mk}"])

            # Oracle bound: maximum of the OUTER score over the whole grid x rules.
            oracle_best = -np.inf
            oracle_cfg, oracle_rule = "", ""
            for cfg in graph_grid:
                o = outer_idx.get((cfg.label, k, b_key, d))
                if o is None:
                    continue
                for rule in DECISION_RULES:
                    v = float(o[f"{rule}_{criterion}"])
                    if v > oracle_best:
                        oracle_best, oracle_cfg, oracle_rule = v, cfg.label, rule
            row[f"oracle_{criterion}"] = oracle_best
            row["oracle_config"] = oracle_cfg
            row["oracle_rule"] = oracle_rule
            row[f"selection_gap_{criterion}"] = oracle_best - row[f"outer_{criterion}"]

            # 1-NN baseline on the same fold and the same labeled set.
            base = base_idx.get((k, b_key, d))
            if base is not None:
                for mk in METRIC_KEYS:
                    row[f"onenn_{mk}"] = float(base[mk])
                row[f"delta_vs_1nn_{criterion}"] = row[f"outer_{criterion}"] - float(base[criterion])

            rows.append(row)
    return rows


def _summarize_selection(
    selection_records: list[dict[str, Any]],
    criterion: str,
    dataset_name: str,
    group_name: str,
) -> list[dict[str, Any]]:
    """
    Aggregate the results per budget: mean and standard deviation over (outer folds x draws).

    The standard deviation reported here mixes two sources of variability (the outer
    fold and the draw of the labeled set): this is intended, since it is indeed the
    total variability one faces in practice when redeploying the method on a new split.
    """
    budgets = sorted({r["budget"] for r in selection_records})
    rows: list[dict[str, Any]] = []
    for b in budgets:
        sub = [r for r in selection_records if r["budget"] == b]
        if not sub:
            continue
        row: dict[str, Any] = {
            "dataset": dataset_name,
            "protocol": group_name,
            "budget": b,
            "n_estimates": len(sub),
            "n_labeled_mean": float(np.mean([r["n_labeled"] for r in sub])),
            "n_scored_mean": float(np.mean([r["n_scored"] for r in sub])),
        }

        def agg(key: str, name: str) -> None:
            vals = [float(r[key]) for r in sub if key in r and np.isfinite(float(r[key]))]
            if vals:
                row[f"{name}_mean"] = float(np.mean(vals))
                row[f"{name}_std"] = float(np.std(vals))

        for mk in METRIC_KEYS:
            agg(f"outer_{mk}", f"nested_{mk}")
        for rule in DECISION_RULES:
            agg(f"outer_{criterion}_{rule}", f"nested_{criterion}_{rule}")
        agg(f"oracle_{criterion}", f"oracle_{criterion}")
        agg(f"selection_gap_{criterion}", f"selection_gap_{criterion}")
        for mk in METRIC_KEYS:
            agg(f"onenn_{mk}", f"onenn_{mk}")

        # Most frequently selected configuration and rule (empirical mode).
        cfgs = [r["selected_config"] for r in sub]
        rules = [r["selected_rule"] for r in sub]
        row["modal_config"] = max(set(cfgs), key=cfgs.count)
        row["modal_config_freq"] = cfgs.count(row["modal_config"]) / len(cfgs)
        row["modal_rule"] = max(set(rules), key=rules.count)
        row["modal_rule_freq"] = rules.count(row["modal_rule"]) / len(rules)
        row["sigma_factor_median"] = float(np.median([r["selected_sigma_factor"] for r in sub]))
        rows.append(row)
    return rows


# =============================================================================
# 7. PLAIN CV WITH FIXED HYPERPARAMETERS (protocol comparison)
# =============================================================================
def cross_validate_fixed(
    X: np.ndarray,
    y: np.ndarray,
    config: GraphConfig,
    rule: str,
    groups: np.ndarray | None = None,
    budgets: Sequence[int | None] = (10, 50, None),
    n_label_draws: int = 2,
    n_splits: int = 5,
    label_sampling: Literal["points", "groups"] = "points",
    solver_type: Literal["cholesky", "lu", "solve"] = "cholesky",
    d_med: float | None = None,
    seed: int = 42,
    dataset_name: str = "dataset",
    group_name: str = "trajectory",
    with_1nn: bool = True,
) -> list[dict[str, Any]]:
    """
    Plain (non-nested) cross-validation with FIXED hyperparameters.

    Purpose: compare several *splitting protocols* (disjoint trajectories, disjoint
    users, point-wise split) all else being equal. By freezing the model and the
    labeling budget, the score gap between protocols isolates exactly the effect of
    the split, i.e. the size of the information leak introduced by a split that
    ignores the structure of the data.
    This function must NOT be used to choose hyperparameters (it has no inner loop):
    use `nested_cross_validate` for that.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    n = len(y)
    classes = np.unique(y)

    if d_med is None:
        from src.datasets import compute_median_distance

        d_med = compute_median_distance(X, max_samples=n, seed=seed)
    d_med = float(d_med)

    sigma = config.sigma_factor * d_med
    solver = HarmonicSolver(
        sigma=sigma,
        k_neighbors=config.k_neighbors,
        knn_symmetrization=config.knn_symmetrization,
        solver_type=solver_type,
    )
    W = solver.build_weight_matrix(X)

    folds = make_cv_folds(y, groups=groups, n_splits=n_splits, seed=seed)
    all_idx = np.arange(n)
    rows: list[dict[str, Any]] = []

    for k, test_idx in enumerate(folds):
        train_idx = np.setdiff1d(all_idx, test_idx)
        for b in budgets:
            n_draws = 1 if b is None else max(1, int(n_label_draws))
            for d in range(n_draws):
                s = seed + 7_000_000 + 1013 * k + 97 * (0 if b is None else int(b)) + d
                L = select_labeled_indices(
                    y, train_idx, budget=b, groups=groups, sampling=label_sampling, seed=s
                )
                res = evaluate_harmonic_fold(W, y, L, test_idx, classes, solver)
                row: dict[str, Any] = {
                    "dataset": dataset_name,
                    "protocol": group_name,
                    "config": config.label,
                    "rule": rule,
                    "sigma_factor": config.sigma_factor,
                    "sigma": float(sigma),
                    "graph": config.graph_label,
                    "fold": k,
                    "budget": -1 if b is None else int(b),
                    "draw": d,
                    "n_labeled": res["n_labeled"],
                    "n_scored": res["n_scored"],
                }
                for mk in METRIC_KEYS:
                    row[mk] = float(res[f"{rule}_{mk}"])
                for c in classes:
                    row[f"recall_c{int(c)}"] = float(res[f"{rule}_recall_c{int(c)}"])
                if with_1nn:
                    m1 = one_nn_fold(X, y, L, test_idx, classes)
                    for mk in METRIC_KEYS:
                        row[f"onenn_{mk}"] = float(m1[mk])
                rows.append(row)
    return rows
