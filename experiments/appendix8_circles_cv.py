"""
Appendix 8: nested cross-validation of the harmonic model on Concentric Circles.

WHAT THIS SCRIPT DOES
---------------------
Phases 1, 2 and 4 evaluate the harmonic model (Zhu, Ghahramani & Lafferty, ICML 2003) on
two concentric circles (n = 400, inner radius 0.45, Gaussian noise 0.06) with
hand-picked hyperparameters: sigma = 0.25 x d_med, dense graph (Phases 1-2) or k-NN with
k = 10 (Phase 4). This script runs the same nested cross-validation protocol as Geolife in
Appendix 6 (`src/cross_validation.py`): 5 outer folds estimate performance, and 3 inner
folds inside each training fold choose (sigma, graph, decision rule) over a grid of
48 configurations x 2 rules, for several labeling budgets l and 5 draws of the labeled set
per budget. Folds are drawn point-wise (`StratifiedKFold`): points are generated
independently (angles on a regular grid, independent Gaussian noise per point), there is
no group comparable to GPS trajectories, so a point-wise split does not leak. The
reference dataset of the phases (noise 0.06) is too easy: every reasonable configuration
reaches 100 %, and selection only breaks ties. Two more noise levels (0.10 and 0.14) make
the rings overlap so that the hyperparameter choice has a measurable effect.
Besides the nested estimate, the script computes, on exactly the same folds and labeled
sets: the oracle bound (choice made on the test fold); the score of the configurations
fixed by hand in Phases 1-2 and 4; the mean score of a random grid configuration; the
supervised 1-NN reference; the number of tied candidates at the top of the inner loop;
and a "budget-consistent" selection. The latter addresses a limitation of the standard
protocol: at budget l the inner loop actually reads the labels of the whole training fold
(to draw its seeds and to score its validation folds), i.e. about 320 labels while
claiming to have only 4. Budget-consistent selection only reads the l labels of L, via
"one seed per class held out at a time" cross-validation on L itself, which measures the
price of that realism.

OUTPUTS
-------
results/metrics/appendix8_circles_cv_selection.csv : one row per (dataset, outer fold, budget, draw).
results/metrics/appendix8_circles_cv_summary.csv   : aggregated per (dataset, budget) (main result).
results/metrics/appendix8_circles_cv_surface.csv   : mean inner, outer and LOO scores per configuration.
results/metrics/appendix8_circles_graph_cut.csv    : share of edge weight between rings, per configuration.
results/metrics/appendix8_circles_cv_report.json   : metadata, grid, Bayes ceiling, fold audit.
results/figures/appendix8_circles_cv_diagnostics.png/.pdf : data, score surface, curves vs budget.
results/figures/appendix8_circles_cv_problems.png/.pdf    : ties, selected configurations, cost of realism.

Usage
-----
    python3 experiments/appendix8_circles_cv.py            # default grid (~15 min)
    python3 experiments/appendix8_circles_cv.py --quick    # quick pipeline check (~10 s)
    python3 experiments/appendix8_circles_cv.py --replot   # redraw the figures from the CSVs
    python3 main.py --phase cvcircles
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cross_validation import (
    DECISION_RULES,
    GraphConfig,
    build_graph_grid,
    nested_cross_validate,
)
from src.datasets import compute_median_distance, make_concentric_circles
from src.harmonic_solver import HarmonicSolver

# =============================================================================
# PARAMETERS
# =============================================================================
N_SAMPLES = 400
RING_FACTOR = 0.45
# 0.06 is the dataset of Phases 1-4; 0.10 and 0.14 make the rings overlap.
NOISE_LEVELS = [0.06, 0.10, 0.14]

# The grid goes much lower than Geolife's (0.20): on the circles the median distance
# (~0.95) is large compared to the gap between rings (0.55), and a useful sigma must stay
# below that gap. 0.25 and k = 10 are the hand-picked settings of Phases 1-4 and must be
# in the grid to be compared on equal footing.
SIGMA_FACTORS_DEFAULT = [0.03, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.70]
K_VALUES_DEFAULT: list[int | None] = [None, 3, 5, 10, 15, 25]
SIGMA_FACTORS_QUICK = [0.05, 0.25]
K_VALUES_QUICK: list[int | None] = [None, 10]

# l = 2: a single seed per class, the extreme regime of the paper.
BUDGETS_DEFAULT: list[int | None] = [2, 4, 8, 16, None]
BUDGETS_QUICK: list[int | None] = [2, 4, None]

CRITERION = "bal_acc"

# Settings fixed by hand in the previous phases, evaluated on the same folds.
REFERENCE_CONFIGS: dict[str, tuple[str, str]] = {
    "phase1_dense": ("c=0.25|dense", "cmn"),
    "phase4_knn10": ("c=0.25|knn10", "cmn"),
}

TIE_TOL = 1e-12


def dataset_name(noise: float) -> str:
    """Dataset name in the CSVs: the noise level is enough to identify it."""
    return f"Circles_{noise:.2f}"


def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dicts as CSV, using the ordered union of keys as header."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def _read_csv(path: Path) -> list[dict[str, Any]]:
    """Read a CSV written by `_save_csv`: empty cells are dropped, numbers are parsed."""
    rows: list[dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row: dict[str, Any] = {}
            for k, v in raw.items():
                if v == "":
                    continue
                try:
                    row[k] = int(v)
                except ValueError:
                    try:
                        row[k] = float(v)
                    except ValueError:
                        row[k] = v
            rows.append(row)
    return rows


def _json_default(o: Any) -> Any:
    """Make numpy types found in the metadata JSON-serializable."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# =============================================================================
# THEORETICAL CEILING
# =============================================================================
def bayes_balanced_accuracy(noise: float, factor: float = RING_FACTOR,
                            n_mc: int = 400_000, seed: int = 0) -> float:
    """
    Balanced accuracy of the Bayes classifier for the `make_circles` generator.

    The angle being uniform, the density of a ring of radius r only depends on rho = |x|:
    p(x | r) = exp(-(rho^2 + r^2) / 2s^2) * I0(rho r / s^2) / (2 pi s^2). With equal priors
    the Bayes rule compares these two densities; its recalls are estimated by Monte Carlo.
    No method can beat this ceiling in expectation: it is the reference for reading the
    "all points labeled" row of the results.
    """
    from scipy.special import i0e

    def log_density(rho: np.ndarray, r: float) -> np.ndarray:
        z = rho * r / noise**2
        return -(rho**2 + r**2) / (2 * noise**2) + np.log(i0e(z)) + z

    rng = np.random.default_rng(seed)
    recalls = []
    for c, r in ((0, 1.0), (1, factor)):
        theta = rng.uniform(0, 2 * np.pi, n_mc)
        pts = r * np.c_[np.cos(theta), np.sin(theta)] + rng.normal(scale=noise, size=(n_mc, 2))
        rho = np.linalg.norm(pts, axis=1)
        pred_outer = log_density(rho, 1.0) >= log_density(rho, factor)
        recalls.append(float(np.mean(pred_outer if c == 0 else ~pred_outer)))
    return float(np.mean(recalls))


# =============================================================================
# GRAPH DIAGNOSTIC (a posteriori, never used for selection)
# =============================================================================
def graph_cut_diagnostics(
    X: np.ndarray,
    y: np.ndarray,
    grid: list[GraphConfig],
    d_med: float,
    dataset: str,
) -> list[dict[str, Any]]:
    """
    Share of edge weight connecting the two rings, for each configuration.

    `cross_weight_frac` = mean over points of sum_{j : y_j != y_i} w_ij / sum_j w_ij.
    This is the mass the random walk sends to the other class at each step: when it is not
    negligible, seed information crosses the gap between rings and propagation mixes the
    classes. This diagnostic reads the labels of all points; it only explains scores and
    never chooses a configuration.
    """
    from scipy.sparse.csgraph import connected_components

    rows: list[dict[str, Any]] = []
    other = y[:, None] != y[None, :]
    for cfg in grid:
        solver = HarmonicSolver(sigma=cfg.sigma_factor * d_med, k_neighbors=cfg.k_neighbors,
                                knn_symmetrization=cfg.knn_symmetrization)
        W = solver.build_weight_matrix(X)
        deg = W.sum(axis=1)
        safe = np.where(deg > 0, deg, 1.0)
        n_comp, _ = connected_components(W > 0, directed=False)
        rows.append({
            "dataset": dataset,
            "config": cfg.label,
            "sigma_factor": cfg.sigma_factor,
            "graph": cfg.graph_label,
            "cross_weight_frac": float(np.mean((W * other).sum(axis=1) / safe)),
            "deg_min": float(deg.min()),
            "n_components": int(n_comp),
        })
    return rows


# =============================================================================
# BUDGET-CONSISTENT SELECTION: cross-validation on L only
# =============================================================================
def leave_one_per_class_out(
    W: np.ndarray,
    y: np.ndarray,
    L: np.ndarray,
    classes: np.ndarray,
    solver: HarmonicSolver,
) -> dict[str, float] | None:
    """
    Validate a configuration using ONLY the labels of L.

    Each round removes one seed of every class from L, solves with the remaining seeds and
    predicts the removed ones; L is covered in min_c |L_c| rounds. Removing one seed per
    class, rather than a single seed (plain leave-one-out), keeps the class proportions of
    L intact: with plain leave-one-out, removing a seed of class c lowers the CMN prior q_c
    and systematically penalizes the right answer, all the more as l is small. Returns
    None when a class has fewer than 2 seeds (no seed of that class would be left).

    `true_mass` (mean harmonic value of the true class on the held-out points) breaks
    ties: with 4 to 16 held-out points the balanced accuracy only takes a handful of
    values and ties are the rule.
    """
    n = len(y)
    pools = [np.sort(L[y[L] == c]) for c in classes]
    n_rounds = min(len(p) for p in pools)
    if n_rounds < 2:
        return None

    y_true: list[int] = []
    preds: dict[str, list[int]] = {rule: [] for rule in DECISION_RULES}
    true_mass: list[float] = []
    for j in range(n_rounds):
        held = np.sort(np.array([p[j] for p in pools]))
        L_tr = np.setdiff1d(L, held)
        is_lab = np.zeros(n, dtype=bool)
        is_lab[L_tr] = True
        U = np.flatnonzero(~is_lab)
        y_tr = y[L_tr]
        F_L = (y_tr[:, None] == classes[None, :]).astype(np.float64)
        F_U = solver.solve_harmonic(W, L_tr, U, F_L)
        rows = np.searchsorted(U, held)
        preds["thresh"].extend(solver.predict_thresh(F_U, classes=classes)[rows].tolist())
        preds["cmn"].extend(solver.predict_cmn(F_U, y_tr, classes=classes)[rows].tolist())
        y_true.extend(y[held].tolist())
        true_mass.extend(F_U[rows, np.searchsorted(classes, y[held])].tolist())

    yt = np.asarray(y_true)
    out: dict[str, float] = {"n_heldout": float(len(yt)), "true_mass": float(np.mean(true_mass))}
    for rule in DECISION_RULES:
        p = np.asarray(preds[rule])
        out[f"{rule}_bal_acc"] = float(np.mean([np.mean(p[yt == c] == c) for c in classes]))
    return out


def budget_consistent_selection(
    X: np.ndarray,
    y: np.ndarray,
    grid: list[GraphConfig],
    d_med: float,
    labeled_sets: dict[tuple[int, int | None, int], np.ndarray],
) -> tuple[dict[tuple[int, int, int], list[tuple[float, float, str, str]]],
           dict[tuple[int, int, int], tuple[float, float, str, str]],
           int]:
    """
    Replay hyperparameter selection on the SAME outer labeled sets as the nested CV, while
    reading only their l labels.

    Returns the scores of every candidate (config x rule) per (fold, budget, draw), the
    selected candidate (highest balanced accuracy, then highest `true_mass`, then
    lexicographic order so that the result is deterministic) and the number of solves.
    The "whole fold" budget is skipped: there the standard inner loop already reads only
    available labels, so it is already consistent with the budget.
    """
    classes = np.unique(y)
    scores: dict[tuple[int, int, int], list[tuple[float, float, str, str]]] = {}
    n_solves = 0
    for cfg in grid:
        solver = HarmonicSolver(
            sigma=cfg.sigma_factor * d_med,
            k_neighbors=cfg.k_neighbors,
            knn_symmetrization=cfg.knn_symmetrization,
        )
        W = solver.build_weight_matrix(X)
        for (k, b, d), L in labeled_sets.items():
            if b is None:
                continue
            res = leave_one_per_class_out(W, y, L, classes, solver)
            if res is None:
                continue
            n_solves += int(res["n_heldout"]) // len(classes)
            for rule in DECISION_RULES:
                scores.setdefault((k, int(b), d), []).append(
                    (res[f"{rule}_bal_acc"], res["true_mass"], cfg.label, rule)
                )
    picks = {
        key: sorted(cands, key=lambda t: (-t[0], -t[1], t[2], t[3]))[0]
        for key, cands in scores.items()
    }
    return scores, picks, n_solves


# =============================================================================
# ADDITIONAL ANALYSES (pure bookkeeping on the CV outputs)
# =============================================================================
def _inner_candidates(
    inner_records: list[dict[str, Any]],
) -> dict[tuple[int, int, int], list[tuple[float, str, str]]]:
    """Mean inner score of each (config, rule), computed exactly as in `_select_and_pair`."""
    acc: dict[tuple[int, int, int, str, str], list[float]] = {}
    for r in inner_records:
        for rule in DECISION_RULES:
            key = (r["outer_fold"], r["budget"], r["draw"], r["config"], rule)
            acc.setdefault(key, []).append(float(r[f"{rule}_{CRITERION}"]))
    out: dict[tuple[int, int, int], list[tuple[float, str, str]]] = {}
    for (k, b, d, cfg, rule), vals in acc.items():
        out.setdefault((k, b, d), []).append((float(np.mean(vals)), cfg, rule))
    return out


def augment_selection(
    selection: list[dict[str, Any]],
    inner_records: list[dict[str, Any]],
    outer_records: list[dict[str, Any]],
    grid: list[GraphConfig],
    loo_picks: dict[tuple[int, int, int], tuple[float, float, str, str]],
    n_train: dict[int, int],
) -> list[dict[str, Any]]:
    """
    Add the control quantities to each selection row (fold, budget, draw): ties at the
    top, score of a random configuration, hand-picked configurations, budget-consistent
    selection and number of labels read by each selection procedure.
    """
    cands_by_key = _inner_candidates(inner_records)
    outer_idx = {(r["config"], r["outer_fold"], r["budget"], r["draw"]): r for r in outer_records}
    sigma_edges = (min(c.sigma_factor for c in grid), max(c.sigma_factor for c in grid))

    rows: list[dict[str, Any]] = []
    for sel in selection:
        row = dict(sel)
        k, b, d = sel["outer_fold"], sel["budget"], sel["draw"]

        cands = cands_by_key[(k, b, d)]
        top = max(c[0] for c in cands)
        tied = [c for c in cands if top - c[0] < TIE_TOL]
        tied_outer = [float(outer_idx[(cfg, k, b, d)][f"{rule}_{CRITERION}"]) for _, cfg, rule in tied]
        row["n_candidates"] = len(cands)
        row["n_tied_top"] = len(tied)
        row["tied_outer_min"] = min(tied_outer)
        row["tied_outer_max"] = max(tied_outer)

        all_outer = [
            float(outer_idx[(cfg.label, k, b, d)][f"{rule}_{CRITERION}"])
            for cfg in grid
            for rule in DECISION_RULES
        ]
        row["grid_mean_outer"] = float(np.mean(all_outer))
        row["grid_min_outer"] = float(np.min(all_outer))

        for name, (cfg_lab, rule) in REFERENCE_CONFIGS.items():
            o = outer_idx.get((cfg_lab, k, b, d))
            row[f"fixed_{name}_outer"] = float(o[f"{rule}_{CRITERION}"]) if o else np.nan

        row["selected_at_sigma_edge"] = bool(float(sel["selected_sigma_factor"]) in sigma_edges)

        # Labels read: the standard inner loop scores its 3 validation folds, whose union
        # is the whole outer training fold.
        row["labels_consulted_standard"] = int(n_train[k])
        pick = loo_picks.get((k, b, d))
        if pick is not None:
            score, mass, cfg_lab, rule = pick
            row["loo_config"] = cfg_lab
            row["loo_rule"] = rule
            row["loo_score"] = score
            row["loo_true_mass"] = mass
            row["loo_outer"] = float(outer_idx[(cfg_lab, k, b, d)][f"{rule}_{CRITERION}"])
            row["labels_consulted_loo"] = int(sel["n_labeled"])
        rows.append(row)
    return rows


def summarize(
    selection_aug: list[dict[str, Any]],
    module_summary: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Add the means of the control quantities to the module's per-budget summary."""
    out: list[dict[str, Any]] = []
    for base in module_summary:
        row = dict(base)
        sub = [r for r in selection_aug if r["budget"] == base["budget"]]

        def agg(key: str, name: str | None = None) -> None:
            vals = [float(r[key]) for r in sub if key in r and np.isfinite(float(r[key]))]
            if vals:
                row[f"{name or key}_mean"] = float(np.mean(vals))
                row[f"{name or key}_std"] = float(np.std(vals))

        for key in ("grid_mean_outer", "grid_min_outer", "tied_outer_min", "tied_outer_max",
                    "n_tied_top", "loo_outer"):
            agg(key)
        for name in REFERENCE_CONFIGS:
            agg(f"fixed_{name}_outer")

        row["frac_selections_tied"] = float(np.mean([r["n_tied_top"] > 1 for r in sub]))
        row["tied_outer_spread_mean"] = float(
            np.mean([r["tied_outer_max"] - r["tied_outer_min"] for r in sub])
        )
        row["n_candidates"] = int(sub[0]["n_candidates"])
        row["frac_selected_at_sigma_edge"] = float(np.mean([r["selected_at_sigma_edge"] for r in sub]))
        row["labels_consulted_standard"] = float(np.mean([r["labels_consulted_standard"] for r in sub]))

        loo = [r for r in sub if "loo_outer" in r]
        if loo:
            diffs = [float(r["loo_outer"]) - float(r[f"outer_{CRITERION}"]) for r in loo]
            row["loo_minus_nested_mean"] = float(np.mean(diffs))
            row["loo_minus_nested_std"] = float(np.std(diffs))
            row["labels_consulted_loo"] = float(np.mean([r["labels_consulted_loo"] for r in loo]))
            row["loo_rule_cmn_frac"] = float(np.mean([r["loo_rule"] == "cmn" for r in loo]))
            row["loo_modal_config"] = max({r["loo_config"] for r in loo},
                                          key=lambda c: sum(r["loo_config"] == c for r in loo))
        out.append(row)
    return out


def build_surface(
    inner_records: list[dict[str, Any]],
    outer_records: list[dict[str, Any]],
    loo_scores: dict[tuple[int, int, int], list[tuple[float, float, str, str]]],
    dataset: str,
) -> list[dict[str, Any]]:
    """Mean inner, outer and LOO scores of each configuration, per budget."""
    rows: list[dict[str, Any]] = []
    budgets = sorted({r["budget"] for r in outer_records}, key=lambda b: b if b > 0 else 10**9)
    configs = list(dict.fromkeys(r["config"] for r in outer_records))
    for b in budgets:
        for cfg in configs:
            inn = [r for r in inner_records if r["budget"] == b and r["config"] == cfg]
            out = [r for r in outer_records if r["budget"] == b and r["config"] == cfg]
            if not out:
                continue
            row: dict[str, Any] = {
                "dataset": dataset,
                "budget": b,
                "config": cfg,
                "sigma_factor": out[0]["sigma_factor"],
                "graph": out[0]["graph"],
                "deg_min": out[0]["deg_min"],
                "n_seedless_components_outer_mean": float(np.mean([r["n_seedless_components"] for r in out])),
            }
            for rule in DECISION_RULES:
                row[f"inner_{rule}_mean"] = float(np.mean([r[f"{rule}_{CRITERION}"] for r in inn]))
                row[f"outer_{rule}_mean"] = float(np.mean([r[f"{rule}_{CRITERION}"] for r in out]))
                row[f"outer_{rule}_std"] = float(np.std([r[f"{rule}_{CRITERION}"] for r in out]))
                loo = [s for key, cands in loo_scores.items() if key[1] == b
                       for s in cands if s[2] == cfg and s[3] == rule]
                if loo:
                    row[f"loo_{rule}_mean"] = float(np.mean([s[0] for s in loo]))
            rows.append(row)
    return rows


# =============================================================================
# ORCHESTRATION
# =============================================================================
def run_appendix8_circles_cv(
    quick: bool = False,
    seed: int = 42,
    noise_levels: tuple[float, ...] = tuple(NOISE_LEVELS),
) -> dict[str, Any]:
    """
    Run the nested cross-validation on the concentric circles and write all artifacts.

    Parameters
    ----------
    quick : bool
        Reduced grid, budgets and folds: checks the pipeline (~10 s), not a result.
    seed : int
        Single seed from which data, folds and labeled sets are derived.
    noise_levels : tuple[float, ...]
        Standard deviations of the Gaussian noise added to the rings.
    """
    t_start = time.perf_counter()
    print("=" * 92)
    print("APPENDIX 8: Nested cross-validation (concentric circles, harmonic model)")
    print("=" * 92)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if quick:
        sigma_factors, k_values, budgets = SIGMA_FACTORS_QUICK, K_VALUES_QUICK, BUDGETS_QUICK
        n_outer, n_inner, n_draws = 3, 2, 1
    else:
        sigma_factors, k_values, budgets = SIGMA_FACTORS_DEFAULT, K_VALUES_DEFAULT, BUDGETS_DEFAULT
        n_outer, n_inner, n_draws = 5, 3, 5

    grid = build_graph_grid(sigma_factors, k_values, knn_symmetrization="average")
    print(f"[Config] grid = {len(grid)} configurations x {len(DECISION_RULES)} rules, "
          f"folds {n_outer} x {n_inner}, {n_draws} draws, budgets = "
          f"{['all' if b is None else b for b in budgets]}")

    all_selection: list[dict[str, Any]] = []
    all_summary: list[dict[str, Any]] = []
    all_surface: list[dict[str, Any]] = []
    all_graph: list[dict[str, Any]] = []
    datasets_payload: dict[str, Any] = {}
    report: dict[str, Any] = {
        "criterion": CRITERION,
        "seed": seed,
        "mode": "quick" if quick else "default",
        "n_samples": N_SAMPLES,
        "ring_factor": RING_FACTOR,
        "noise_levels": list(noise_levels),
        "grid": {"sigma_factors": sigma_factors, "k_values": ["dense" if k is None else k for k in k_values]},
        "budgets": ["all" if b is None else b for b in budgets],
        "n_outer": n_outer,
        "n_inner": n_inner,
        "n_label_draws": n_draws,
        "reference_configs": {k: list(v) for k, v in REFERENCE_CONFIGS.items()},
        "datasets": {},
    }

    for noise in noise_levels:
        name = dataset_name(noise)
        X, y = make_concentric_circles(n_samples=N_SAMPLES, factor=RING_FACTOR, noise=noise, seed=seed)
        d_med = compute_median_distance(X, max_samples=len(y), seed=seed)
        print("\n" + "-" * 92)
        print(f"[{name}] n={len(y)}, classes={np.unique(y).tolist()}, d_med={d_med:.4f}")

        t0 = time.perf_counter()
        out = nested_cross_validate(
            X=X, y=y, graph_grid=grid, groups=None, budgets=budgets,
            n_label_draws=n_draws, n_outer=n_outer, n_inner=n_inner,
            criterion=CRITERION, label_sampling="points", d_med=d_med, seed=seed,
            dataset_name=name, group_name="pointwise", verbose=False,
        )
        t_nested = time.perf_counter() - t0
        print(f"[{name}] nested CV: {out['meta']['n_harmonic_solves']} solves in {t_nested:.1f}s")

        t0 = time.perf_counter()
        loo_scores, loo_picks, n_loo_solves = budget_consistent_selection(
            X, y, grid, d_med, out["outer_labeled_sets"]
        )
        t_loo = time.perf_counter() - t0
        print(f"[{name}] budget-consistent selection: {n_loo_solves} solves in {t_loo:.1f}s")

        n_train = {k: len(y) - len(te) for k, te in enumerate(out["outer_folds"])}
        sel_aug = augment_selection(out["selection_records"], out["inner_records"], out["outer_records"],
                                    grid, loo_picks, n_train)
        summ = summarize(sel_aug, out["summary_records"])
        surf = build_surface(out["inner_records"], out["outer_records"], loo_scores, name)
        all_selection.extend(sel_aug)
        all_summary.extend(summ)
        all_surface.extend(surf)
        all_graph.extend(graph_cut_diagnostics(X, y, grid, d_med, name))
        datasets_payload[name] = {"X": X, "y": y, "noise": noise}

        for r in summ:
            b_lab = "all" if r["budget"] == -1 else str(r["budget"])
            loo_txt = f" | LOO-L {r['loo_outer_mean']:.3f}" if "loo_outer_mean" in r else ""
            print(
                f"    l={b_lab:>4s} | nested {r[f'nested_{CRITERION}_mean']:.3f} "
                f"+/- {r[f'nested_{CRITERION}_std']:.3f} | oracle {r[f'oracle_{CRITERION}_mean']:.3f} | "
                f"c=0.25 dense {r['fixed_phase1_dense_outer_mean']:.3f} | "
                f"random {r['grid_mean_outer_mean']:.3f} | 1-NN {r[f'onenn_{CRITERION}_mean']:.3f}"
                f"{loo_txt} | tied {r['n_tied_top_mean']:.1f}/{r['n_candidates']}"
            )

        meta = dict(out["meta"])
        meta["elapsed_nested_sec"] = t_nested
        meta["elapsed_loo_sec"] = t_loo
        meta["n_loo_solves"] = n_loo_solves
        report["datasets"][name] = {
            "noise": noise,
            "bayes_bal_acc": bayes_balanced_accuracy(noise),
            "meta": meta,
            "fold_audit": out["fold_audit"],
            "summary": summ,
        }

    print("\n" + "-" * 92)
    _save_csv(metrics_dir / "appendix8_circles_cv_selection.csv", all_selection)
    _save_csv(metrics_dir / "appendix8_circles_cv_summary.csv", all_summary)
    _save_csv(metrics_dir / "appendix8_circles_cv_surface.csv", all_surface)
    _save_csv(metrics_dir / "appendix8_circles_graph_cut.csv", all_graph)
    report["elapsed_sec"] = float(time.perf_counter() - t_start)
    with open(metrics_dir / "appendix8_circles_cv_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=_json_default)
    for fname in ("appendix8_circles_cv_selection.csv", "appendix8_circles_cv_summary.csv",
                  "appendix8_circles_cv_surface.csv", "appendix8_circles_graph_cut.csv",
                  "appendix8_circles_cv_report.json"):
        print(f"  [OK] {metrics_dir / fname}")

    _plot_diagnostics(datasets_payload, all_summary, all_surface, sigma_factors, k_values, figures_dir)
    _plot_problems(all_selection, all_summary, sigma_factors, figures_dir)

    print(f"\n[OK] Appendix 8 finished in {time.perf_counter() - t_start:.1f}s.")
    return {"selection": all_selection, "summary": all_summary, "surface": all_surface, "report": report}


def replot_from_csv() -> None:
    """
    Redraw both figures from the CSVs and the JSON of the last run, without any solve.

    The datasets are regenerated from the seed and noise levels stored in the JSON: the
    generator is deterministic, so the points are exactly those of the run.
    """
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    report = json.loads((metrics_dir / "appendix8_circles_cv_report.json").read_text(encoding="utf-8"))
    summary = _read_csv(metrics_dir / "appendix8_circles_cv_summary.csv")
    surface = _read_csv(metrics_dir / "appendix8_circles_cv_surface.csv")
    selection = _read_csv(metrics_dir / "appendix8_circles_cv_selection.csv")

    payload: dict[str, Any] = {}
    for name, d in report["datasets"].items():
        X, y = make_concentric_circles(n_samples=report["n_samples"], factor=report["ring_factor"],
                                       noise=d["noise"], seed=report["seed"])
        payload[name] = {"X": X, "y": y, "noise": d["noise"]}
    sigma_factors = [float(c) for c in report["grid"]["sigma_factors"]]
    k_values = [None if k == "dense" else int(k) for k in report["grid"]["k_values"]]

    _plot_diagnostics(payload, summary, surface, sigma_factors, k_values, figures_dir)
    _plot_problems(selection, summary, sigma_factors, figures_dir)


# =============================================================================
# FIGURES
# =============================================================================
def _b_lab(b: Any) -> str:
    """Budget label: integer, or "all" for the code -1."""
    bi = int(float(b))
    return "all" if bi < 0 else str(bi)


def _budget_order(b: Any) -> float:
    """Increasing budget order, "all" last."""
    bi = float(b)
    return 1e9 if bi < 0 else bi


def _plot_diagnostics(
    payload: dict[str, Any],
    summary: list[dict[str, Any]],
    surface: list[dict[str, Any]],
    sigma_factors: list[float],
    k_values: list[int | None],
    figures_dir: Path,
) -> None:
    """
    One row per noise level, three columns:
    (1) the data, to show how much the rings overlap;
    (2) the mean inner score (CMN) over the (sigma, graph) grid at budget l = 4, the one of
        Phases 1-2; red boxes mark the optimum, the dashed white box the hand-picked setting;
    (3) the estimators as a function of the budget, on the same folds and labeled sets.
    """
    names = list(payload.keys())
    graph_labels = ["dense" if k is None else f"knn{k}" for k in k_values]
    fig, axes = plt.subplots(len(names), 3, figsize=(17.5, 5.0 * len(names)), squeeze=False)

    for i, ds in enumerate(names):
        X, y = payload[ds]["X"], payload[ds]["y"]
        ax = axes[i][0]
        for c, col, lab in ((0, "#1f77b4", "outer ring (0)"), (1, "#ff7f0e", "inner ring (1)")):
            ax.scatter(X[y == c, 0], X[y == c, 1], s=9, c=col, alpha=0.75, label=lab)
        ax.set_aspect("equal")
        ax.set_title(f"{ds}: noise $s = {payload[ds]['noise']:.2f}$", fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.25)

        ax = axes[i][1]
        budgets_ds = sorted({r["budget"] for r in surface if r["dataset"] == ds}, key=_budget_order)
        b_focus = 4 if 4 in budgets_ds else next(b for b in budgets_ds if b > 0)
        M = np.full((len(sigma_factors), len(graph_labels)), np.nan)
        for r in surface:
            if r["dataset"] != ds or r["budget"] != b_focus:
                continue
            ii = int(np.argmin([abs(float(r["sigma_factor"]) - c) for c in sigma_factors]))
            jj = graph_labels.index(r["graph"])
            M[ii, jj] = float(r["inner_cmn_mean"])
        im = ax.imshow(M, cmap="viridis", aspect="auto", origin="lower", vmin=np.nanmin(M), vmax=1.0)
        ax.set_xticks(range(len(graph_labels)))
        ax.set_xticklabels(graph_labels, fontsize=9)
        ax.set_yticks(range(len(sigma_factors)))
        ax.set_yticklabels([f"{c:.2f}" for c in sigma_factors], fontsize=9)
        ax.set_xlabel("Graph type", fontsize=10)
        ax.set_ylabel(r"Factor $c$ ($\sigma = c \cdot d_{med}$)", fontsize=10)
        ax.set_title(f"{ds}\nMean inner score (CMN, $l = {b_focus}$)", fontsize=10.5, fontweight="bold")
        if np.any(np.isfinite(M)):
            vmax = np.nanmax(M)
            for a in range(M.shape[0]):
                for b in range(M.shape[1]):
                    if np.isfinite(M[a, b]):
                        ax.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=7,
                                color="white" if M[a, b] < np.nanmean(M) else "black")
                        if vmax - M[a, b] < 1e-9:
                            ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False,
                                                       edgecolor="red", lw=1.6))
            if 0.25 in sigma_factors and "dense" in graph_labels:
                ax.add_patch(plt.Rectangle((graph_labels.index("dense") - 0.5,
                                            sigma_factors.index(0.25) - 0.5), 1, 1,
                                           fill=False, edgecolor="white", lw=2.2, ls="--"))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

        ax = axes[i][2]
        sub = sorted([r for r in summary if r["dataset"] == ds], key=lambda r: _budget_order(r["budget"]))
        xs = np.arange(len(sub))

        def col(key: str) -> list[float]:
            return [float(r.get(key, np.nan)) for r in sub]

        ax.errorbar(xs, col(f"nested_{CRITERION}_mean"), yerr=col(f"nested_{CRITERION}_std"),
                    marker="o", lw=2.2, capsize=4, color="#1f77b4", label="Nested CV (standard)")
        ax.plot(xs, col(f"oracle_{CRITERION}_mean"), marker="^", ls="--", lw=1.5, color="#d62728",
                label="Oracle (chosen on the test fold)")
        ax.plot(xs, col("loo_outer_mean"), marker="D", lw=1.8, color="#9467bd",
                label="Budget-consistent selection ($L$ only)")
        ax.plot(xs, col("fixed_phase1_dense_outer_mean"), marker="v", ls="-.", lw=1.5, color="#8c564b",
                label=r"Fixed: $c=0.25$, dense (Phases 1-2)")
        ax.plot(xs, col("grid_mean_outer_mean"), marker="x", ls=":", lw=1.4, color="gray",
                label="Random configuration")
        ax.plot(xs, col(f"onenn_{CRITERION}_mean"), marker="s", ls=":", lw=1.6, color="#2ca02c",
                label="Supervised 1-NN (same $L$)")
        ax.axhline(0.5, color="black", lw=0.8, ls="--", alpha=0.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([_b_lab(r["budget"]) for r in sub])
        ax.set_xlabel("Labeling budget $l$", fontsize=10)
        ax.set_ylabel("Balanced accuracy (outer fold)", fontsize=10)
        ax.set_ylim(0.4, 1.03)
        ax.set_title(f"{ds}\nEstimators compared (same folds, same $L$)", fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.6, loc="lower right")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        p = figures_dir / f"appendix8_circles_cv_diagnostics.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None, bbox_inches="tight")
        print(f"  [OK] {p}")
    plt.close(fig)


def _plot_problems(
    selection: list[dict[str, Any]],
    summary: list[dict[str, Any]],
    sigma_factors: list[float],
    figures_dir: Path,
) -> None:
    """
    Three diagnostics of the protocol's limitations:
    (1) number of tied candidates at the top of the inner loop, per budget;
    (2) selection frequency of each factor c (all finite budgets pooled);
    (3) outer-score difference between budget-consistent selection and standard CV.
    """
    names = list(dict.fromkeys(r["dataset"] for r in summary))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8))

    ax = axes[0]
    for i, ds in enumerate(names):
        sub = sorted([r for r in summary if r["dataset"] == ds], key=lambda r: _budget_order(r["budget"]))
        xs = np.arange(len(sub))
        ax.plot(xs, [r["n_tied_top_mean"] for r in sub], marker="o", color=colors[i % 4], label=ds)
        ax.set_xticks(xs)
        ax.set_xticklabels([_b_lab(r["budget"]) for r in sub])
    n_cand = int(summary[0]["n_candidates"]) if summary else 0
    ax.set_yscale("log")
    ax.axhline(1, color="black", lw=0.8, ls="--")
    ax.set_xlabel("Labeling budget $l$")
    ax.set_ylabel(f"Tied candidates at the top (out of {n_cand})")
    ax.set_title("Saturation: selection only breaks ties", fontweight="bold", fontsize=10.5)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=8.5)

    ax = axes[1]
    width = 0.8 / max(1, len(names))
    xs = np.arange(len(sigma_factors))
    for i, ds in enumerate(names):
        sel = [r for r in selection if r["dataset"] == ds and r["budget"] > 0]
        freq = [np.mean([abs(float(r["selected_sigma_factor"]) - c) < 1e-12 for r in sel]) if sel else 0.0
                for c in sigma_factors]
        ax.bar(xs + (i - (len(names) - 1) / 2) * width, freq, width=width, color=colors[i % 4],
               label=ds, edgecolor="black", lw=0.4)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{c:.2f}" for c in sigma_factors])
    ax.set_xlabel(r"Factor $c$ selected by the inner loop")
    ax.set_ylabel("Selection frequency (finite budgets)")
    ax.set_title("Selected configurations", fontweight="bold", fontsize=10.5)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[2]
    loo_budgets = sorted({r["budget"] for r in summary if "loo_minus_nested_mean" in r}, key=_budget_order)
    for i, ds in enumerate(names):
        sub = sorted([r for r in summary if r["dataset"] == ds and "loo_minus_nested_mean" in r],
                     key=lambda r: _budget_order(r["budget"]))
        if not sub:
            continue
        xs = np.array([loo_budgets.index(r["budget"]) for r in sub]) + (i - (len(names) - 1) / 2) * 0.12
        ax.errorbar(xs, [r["loo_minus_nested_mean"] for r in sub], yerr=[r["loo_minus_nested_std"] for r in sub],
                    marker="D", capsize=3, color=colors[i % 4], label=ds, lw=1.6)
    ax.set_xticks(np.arange(len(loo_budgets)))
    ax.set_xticklabels([_b_lab(b) for b in loo_budgets])
    ax.set_xlim(-0.5, len(loo_budgets) - 0.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Labeling budget $l$")
    ax.set_ylabel("Budget-consistent $-$ standard CV (bal_acc)")
    ax.set_title("Cost of realism: validating with the $l$ labels only", fontweight="bold", fontsize=10.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        p = figures_dir / f"appendix8_circles_cv_problems.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None, bbox_inches="tight")
        print(f"  [OK] {p}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Appendix 8: nested cross-validation on Concentric Circles."
    )
    parser.add_argument("--quick", action="store_true",
                        help="Reduced grid, budgets and folds (quick pipeline check).")
    parser.add_argument("--replot", action="store_true",
                        help="Redraw the figures from the CSVs of the last run, without any solve.")
    parser.add_argument("--seed", type=int, default=42, help="Global seed.")
    parser.add_argument("--noise", type=str, default=",".join(str(v) for v in NOISE_LEVELS),
                        help="Comma-separated noise levels (default: 0.06,0.10,0.14).")
    args = parser.parse_args()
    if args.replot:
        replot_from_csv()
    else:
        run_appendix8_circles_cv(
            quick=args.quick,
            seed=args.seed,
            noise_levels=tuple(float(s) for s in args.noise.split(",") if s.strip()),
        )
