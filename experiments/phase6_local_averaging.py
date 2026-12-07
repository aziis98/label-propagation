"""
Phase 6: Harmonic Label Propagation vs Classical Local Averaging Methods.

Compares ZGL (2003) Harmonic Energy Minimization (Thresh & CMN) against classical
supervised local averaging baselines using the exact same splits and RBF bandwidth:
  - Nadaraya-Watson (Thresh) — same Eq. 1 RBF kernel (1-step local average from L)
  - Nadaraya-Watson (CMN)    — isolates graph diffusion from class-mass calibration
  - 1-NN                     — Voronoi local average
  - k-NN (k=5, uniform)      — uniform local average over 5 nearest labeled points
  - k-NN (k=5, distance)     — inverse-distance weighted 5-NN

Datasets (all non-GeoLife benchmarks):
  - Toy 2D: Two Spirals, Two Moons, Concentric Circles
  - MNIST:  MNIST_bin (1 vs 2), MNIST_10 (Balanced), MNIST_10 (Imbalanced)
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import Voronoi, voronoi_plot_2d
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import (
    compute_median_distance,
    load_dataset,
    load_mnist_multiclass,
    sample_multiclass_split,
    sample_stratified_split,
)
from src.experiment_utils import cached_step, write_csv
from src.harmonic_solver import HarmonicSolver
from src.local_averaging import KNNLocalAverageClassifier, NadarayaWatsonClassifier

ZGL_IMBALANCED_COUNTS = [455, 213, 129, 100, 754, 970, 275, 585, 166, 353]

DATASET_SPECS: list[dict[str, Any]] = [
    {
        "name": "Two Spirals",
        "kind": "binary",
        "key": "spirals",
        "n": 400,
        "factor": 0.15,
        "l_grid": [2, 4, 8, 16, 32, 64],
        "low_l": 6,
    },
    {
        "name": "Two Moons",
        "kind": "binary",
        "key": "moons",
        "n": 400,
        "factor": 0.25,
        "l_grid": [2, 4, 8, 16, 32, 64],
        "low_l": 4,
    },
    {
        "name": "Concentric Circles",
        "kind": "binary",
        "key": "circles",
        "n": 400,
        "factor": 0.25,
        "l_grid": [2, 4, 8, 16, 32, 64],
        "low_l": 4,
    },
    {
        "name": "MNIST_bin (1 vs 2)",
        "kind": "binary",
        "key": "mnist",
        "n": 2000,
        "factor": 0.50,
        "l_grid": [2, 6, 10, 20, 40, 80],
        "low_l": 10,
    },
    {
        "name": "MNIST_10 (Balanced)",
        "kind": "multiclass",
        "class_counts": [400] * 10,
        "split_mode": "balanced",
        "n": 4000,
        "factor": 0.20,
        "l_grid": [10, 20, 40, 80, 120, 200],
        "low_l": 20,
    },
    {
        "name": "MNIST_10 (Imbalanced)",
        "kind": "multiclass",
        "class_counts": ZGL_IMBALANCED_COUNTS,
        "split_mode": "proportional",
        "n": 4000,
        "factor": 0.20,
        "l_grid": [10, 20, 40, 80, 120, 200],
        "low_l": 40,
    },
]

METHOD_SPECS: list[tuple[str, str, str, str]] = [
    ("Harmonic (CMN)", "o-", "darkblue", "2.2"),
    ("Harmonic (Thresh)", "o--", "cornflowerblue", "1.6"),
    ("NW (CMN)", "s-", "darkorange", "2.0"),
    ("NW (Thresh)", "s--", "goldenrod", "1.6"),
    ("1-NN", "^:", "crimson", "1.7"),
    ("k-NN (k=5, unif)", "D:", "seagreen", "1.6"),
    ("k-NN (k=5, dist)", "v-.", "purple", "1.7"),
]


def _load_spec(spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    if spec["kind"] == "binary":
        X, y, d_med = load_dataset(spec["key"], n_samples=spec["n"], seed=42)
        classes = np.array([0, 1], dtype=int)
    else:
        X, y = load_mnist_multiclass(
            n_samples=spec["n"], class_counts=spec["class_counts"], seed=42
        )
        d_med = compute_median_distance(X, max_samples=2000, seed=42)
        classes = np.arange(10, dtype=int)
    return X, y, float(d_med), classes


def _sample_split(
    spec: dict[str, Any], y: np.ndarray, l_val: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    if spec["kind"] == "binary":
        return sample_stratified_split(y, l=l_val, u=None, seed=seed)
    return sample_multiclass_split(y, l=l_val, mode=spec["split_mode"], seed=seed)


@cached_step("Phase 6a (Compute Local Averaging Benchmark)")
def _compute_phase6_curves(metrics_dir: Path, n_trials: int = 10) -> list[dict[str, Any]]:
    print("=" * 90)
    print("PHASE 6: Harmonic Label Propagation vs Local Averaging (NW & k-NN)")
    print("=" * 90)

    curve_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for spec in DATASET_SPECS:
        name = spec["name"]
        X, y, d_med, classes = _load_spec(spec)
        sigma = spec["factor"] * d_med
        n_classes = len(classes)

        print(f"\n--- {name} (n={len(y)}, C={n_classes}, d_med={d_med:.4f}, sigma={sigma:.4f}) ---")
        solver = HarmonicSolver(sigma=sigma, epsilon_reg=1e-10)
        W = solver.build_weight_matrix(X)

        nw = NadarayaWatsonClassifier(sigma=sigma)
        knn1 = KNNLocalAverageClassifier(k=1, weights="uniform")
        knn5_u = KNNLocalAverageClassifier(k=5, weights="uniform")
        knn5_d = KNNLocalAverageClassifier(k=5, weights="distance")

        l_values = sorted(set([*spec["l_grid"], spec["low_l"]]))
        for l_val in tqdm(l_values, desc=f"Phase 6 | {name}", leave=False):
            u_val = len(y) - l_val
            scores: dict[str, dict[str, list[float]]] = {
                m: {"acc": [], "bal_acc": [], "time_ms": []} for m, *_ in METHOD_SPECS
            }

            for trial in range(n_trials):
                seed = 42 + trial * 1000 + l_val
                L_idx, U_idx = _sample_split(spec, y, l_val, seed=seed)
                X_L, y_L = X[L_idx], y[L_idx]
                X_U, y_U = X[U_idx], y[U_idx]

                F_L = np.zeros((l_val, n_classes), dtype=np.float64)
                for c_idx, c_val in enumerate(classes):
                    F_L[y_L == c_val, c_idx] = 1.0

                # 1. Harmonic (Thresh & CMN)
                t0 = time.perf_counter()
                F_U = solver.solve_harmonic(W, L_idx, U_idx, F_L)
                t_harm = (time.perf_counter() - t0) * 1e3
                pred_h_t = solver.predict_thresh(F_U, classes=classes)
                pred_h_c = solver.predict_cmn(F_U, y_L, classes=classes)

                # 2. Nadaraya-Watson (Thresh & CMN)
                t0 = time.perf_counter()
                F_U_nw = nw.predict_proba_from_split(X_L, y_L, X_U, classes=classes)
                t_nw = (time.perf_counter() - t0) * 1e3
                pred_nw_t = classes[np.argmax(F_U_nw, axis=1)]
                priors = HarmonicSolver.estimate_priors(y_L, n_classes, classes=classes)
                masses = np.maximum(np.sum(F_U_nw, axis=0), 1e-12)
                pred_nw_c = classes[np.argmax(F_U_nw * (priors / masses), axis=1)]

                # 3. k-NN local averages
                t0 = time.perf_counter()
                pred_1nn = knn1.predict_from_split(X_L, y_L, X_U)
                t_1nn = (time.perf_counter() - t0) * 1e3

                t0 = time.perf_counter()
                pred_5u = knn5_u.predict_from_split(X_L, y_L, X_U)
                t_5u = (time.perf_counter() - t0) * 1e3

                t0 = time.perf_counter()
                pred_5d = knn5_d.predict_from_split(X_L, y_L, X_U)
                t_5d = (time.perf_counter() - t0) * 1e3

                preds_map = [
                    ("Harmonic (CMN)", pred_h_c, t_harm),
                    ("Harmonic (Thresh)", pred_h_t, t_harm),
                    ("NW (CMN)", pred_nw_c, t_nw),
                    ("NW (Thresh)", pred_nw_t, t_nw),
                    ("1-NN", pred_1nn, t_1nn),
                    ("k-NN (k=5, unif)", pred_5u, t_5u),
                    ("k-NN (k=5, dist)", pred_5d, t_5d),
                ]
                for m_name, y_pred, dt_ms in preds_map:
                    scores[m_name]["acc"].append(float(accuracy_score(y_U, y_pred)))
                    scores[m_name]["bal_acc"].append(float(balanced_accuracy_score(y_U, y_pred)))
                    scores[m_name]["time_ms"].append(float(dt_ms))

            for m_name, *_ in METHOD_SPECS:
                row = {
                    "dataset": name,
                    "n": len(y),
                    "l": l_val,
                    "u": u_val,
                    "sigma": round(sigma, 4),
                    "method": m_name,
                    "acc_mean": float(np.mean(scores[m_name]["acc"])),
                    "acc_std": float(np.std(scores[m_name]["acc"])),
                    "bal_acc_mean": float(np.mean(scores[m_name]["bal_acc"])),
                    "bal_acc_std": float(np.std(scores[m_name]["bal_acc"])),
                    "time_ms_mean": float(np.mean(scores[m_name]["time_ms"])),
                }
                if l_val in spec["l_grid"]:
                    curve_rows.append(row)
                if l_val == spec["low_l"]:
                    summary_rows.append(row)

        low_l = spec["low_l"]
        low_map = {r["method"]: r["acc_mean"] * 100.0 for r in summary_rows if r["dataset"] == name}
        print(
            f"  l={low_l:2d} | Harm-CMN: {low_map['Harmonic (CMN)']:5.2f}% "
            f"| NW-CMN: {low_map['NW (CMN)']:5.2f}% | NW-Thr: {low_map['NW (Thresh)']:5.2f}% "
            f"| 1-NN: {low_map['1-NN']:5.2f}% | 5-NN(d): {low_map['k-NN (k=5, dist)']:5.2f}%"
        )

    curves_csv = metrics_dir / "phase6_local_averaging_curves.csv"
    summary_csv = metrics_dir / "phase6_summary_low_l.csv"
    write_csv(curves_csv, list(curve_rows[0].keys()), curve_rows)
    write_csv(summary_csv, list(summary_rows[0].keys()), summary_rows)
    print(f"\n[OK] Saved {curves_csv}")
    print(f"[OK] Saved {summary_csv}")
    return curve_rows


@cached_step("Phase 6b (Plot Learning Curves)")
def _plot_phase6_curves(metrics_dir: Path, figures_dir: Path) -> None:
    print("\n[Figure 1/2] Generating phase6_local_averaging_curves.{png,pdf}...")
    rows: list[dict[str, Any]] = []
    with open(metrics_dir / "phase6_local_averaging_curves.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.8))
    axes_flat = axes.flatten()

    for idx, spec in enumerate(DATASET_SPECS):
        ax = axes_flat[idx]
        name = spec["name"]
        use_bal = "Imbalanced" in name
        m_key = "bal_acc_mean" if use_bal else "acc_mean"
        s_key = "bal_acc_std" if use_bal else "acc_std"

        for m_name, fmt, color, lw_str in METHOD_SPECS:
            sub = [r for r in rows if r["dataset"] == name and r["method"] == m_name]
            sub.sort(key=lambda r: int(r["l"]))
            ls = np.array([int(r["l"]) for r in sub], dtype=float)
            means = np.array([float(r[m_key]) * 100.0 for r in sub])
            stds = np.array([float(r[s_key]) * 100.0 for r in sub])

            ax.plot(ls, means, fmt, color=color, linewidth=float(lw_str), markersize=4.5, label=m_name)
            if m_name in ("Harmonic (CMN)", "NW (CMN)", "1-NN"):
                ax.fill_between(ls, means - stds, means + stds, color=color, alpha=0.10)

        ax.set_xscale("log", base=2)
        ax.set_xticks(spec["l_grid"])
        ax.set_xticklabels([str(v) for v in spec["l_grid"]])
        ax.set_xlabel("Labeled Points $l$ (log scale)", fontsize=10)
        ax.set_ylabel("Balanced Acc (%)" if use_bal else "Accuracy on $U$ (%)", fontsize=10)
        ax.set_title(name, fontsize=11.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(loc="lower right", fontsize=8.0, framealpha=0.9)

    fig.suptitle(
        "Harmonic Label Propagation vs Classical Local Averaging (Nadaraya-Watson & k-NN)",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    fig.savefig(figures_dir / "phase6_local_averaging_curves.png", dpi=300, bbox_inches="tight")
    fig.savefig(figures_dir / "phase6_local_averaging_curves.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {figures_dir / 'phase6_local_averaging_curves.png'} and .pdf")


@cached_step("Phase 6c (Plot 2D Decision Boundaries)")
def _plot_phase6_boundaries(figures_dir: Path) -> None:
    print("[Figure 2/2] Generating phase6_toy2d_boundaries.{png,pdf}...")
    toy_specs = [s for s in DATASET_SPECS if s.get("key") in ("spirals", "moons", "circles")]
    fig, axes = plt.subplots(3, 4, figsize=(18, 12.5))

    for row_idx, spec in enumerate(toy_specs):
        name = spec["name"]
        X, y, d_med, classes = _load_spec(spec)
        sigma = spec["factor"] * d_med
        l_val = spec["low_l"]
        L_idx, U_idx = sample_stratified_split(y, l=l_val, u=None, seed=42)
        y_labeled = np.full(len(y), -1, dtype=int)
        y_labeled[L_idx] = y[L_idx]
        y_U = y[U_idx]

        panels = [
            ("Harmonic (CMN)", HarmonicSolver(sigma=sigma).fit_predict(X, y_labeled, decision_rule="cmn")[U_idx]),
            ("NW (Thresh)", NadarayaWatsonClassifier(sigma=sigma).fit_predict(X, y_labeled, decision_rule="thresh")[U_idx]),
            ("NW (CMN)", NadarayaWatsonClassifier(sigma=sigma).fit_predict(X, y_labeled, decision_rule="cmn")[U_idx]),
            ("k-NN (k=5, dist)", KNNLocalAverageClassifier(k=5, weights="distance").fit_predict(X, y_labeled)[U_idx]),
        ]

        for col_idx, (title, y_pred_U) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            acc = accuracy_score(y_U, y_pred_U) * 100.0
            ax.scatter(
                X[U_idx, 0], X[U_idx, 1], c=y_pred_U, cmap="coolwarm",
                s=18, alpha=0.75, edgecolors="k", linewidths=0.2,
            )
            ax.scatter(
                X[L_idx, 0], X[L_idx, 1], c=y[L_idx], cmap="coolwarm",
                s=135, marker="*", edgecolors="black", linewidths=1.4,
            )
            ax.set_title(f"{name} — {title}\nAcc(U) = {acc:.1f}% ($l={l_val}$)", fontsize=10.5, fontweight="bold")
            ax.set_aspect("equal")

    plt.tight_layout()
    fig.savefig(figures_dir / "phase6_toy2d_boundaries.png", dpi=300, bbox_inches="tight")
    fig.savefig(figures_dir / "phase6_toy2d_boundaries.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {figures_dir / 'phase6_toy2d_boundaries.png'} and .pdf")


@cached_step("Phase 6d (Plot Per-Method 1x3 Comparison Fields)")
def _plot_phase6_knn_distance_fields(figures_dir: Path, l_seeds: int = 12) -> None:
    print("[Figure 3/3] Generating 5 per-method 1x3 figures phase6_field_*.{png,pdf}...")
    from scipy.spatial.distance import cdist
    from sklearn.neighbors import KNeighborsClassifier

    toy_specs = [s for s in DATASET_SPECS if s.get("key") in ("spirals", "moons", "circles")]
    method_specs = [
        ("harmonic", "Harmonic — " r"$\Delta_{UU} F_U = W_{UL} F_L$ (CMN)", "harmonic", None, "cmn"),
        ("1nn", "1-NN — " r"$w_i = \mathbf{1}(i = \arg\min_j d(x,x_j))$", "knn", 1, "uniform"),
        ("5nn_uniform", "5-NN (uniform) — " r"$w_i = \mathbf{1}(i \in \mathcal{N}_5(x))$", "knn", 5, "uniform"),
        ("5nn_distance", "5-NN (distance) — " r"$w_i = \mathbf{1}(i \in \mathcal{N}_5(x)) / d(x,x_i)$", "knn", 5, "distance"),
        ("nw_rbf", "Nadaraya-Watson (RBF) — " r"$w_i = \exp(-d(x,x_i)^2 / \sigma^2)$", "nw", 1, "rbf"),
    ]
    cmap = plt.get_cmap("coolwarm")

    # Precompute datasets, splits, and grids once across all 5 figures
    precomp: list[dict[str, Any]] = []
    for spec in toy_specs:
        X, y, d_med, classes = _load_spec(spec)
        sigma = spec["factor"] * d_med
        L_idx, U_idx = sample_stratified_split(y, l=l_seeds, u=None, seed=42)
        X_L, y_L = X[L_idx], y[L_idx]
        X_U, y_U = X[U_idx], y[U_idx]

        pad_x = 0.12 * (X[:, 0].max() - X[:, 0].min())
        pad_y = 0.12 * (X[:, 1].max() - X[:, 1].min())
        x_min, x_max = X[:, 0].min() - pad_x, X[:, 0].max() + pad_x
        y_min, y_max = X[:, 1].min() - pad_y, X[:, 1].max() + pad_y
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 280), np.linspace(y_min, y_max, 280))
        grid_pts = np.column_stack([xx.ravel(), yy.ravel()])

        all_dists = cdist(grid_pts, X_L, metric="euclidean")
        sorted_dists = np.sort(all_dists, axis=1)
        d0_min = np.min(all_dists[:, y_L == 0], axis=1).reshape(xx.shape)
        d1_min = np.min(all_dists[:, y_L == 1], axis=1).reshape(xx.shape)
        nn1_field = d0_min / (d0_min + d1_min + 1e-12)

        precomp.append({
            "name": spec["name"], "X": X, "y": y, "sigma": sigma, "classes": classes,
            "L_idx": L_idx, "U_idx": U_idx, "X_L": X_L, "y_L": y_L, "X_U": X_U, "y_U": y_U,
            "x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max,
            "xx": xx, "yy": yy, "grid_pts": grid_pts,
            "sorted_dists": sorted_dists, "nn1_field": nn1_field,
        })

    for slug, suptitle, m_kind, k_val, weights in method_specs:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
        fig.subplots_adjust(left=0.055, right=0.99, bottom=0.12, top=0.81, wspace=0.16)

        for col_idx, d in enumerate(precomp):
            ax = axes[col_idx]
            X, y, sigma, classes = d["X"], d["y"], d["sigma"], d["classes"]
            L_idx, U_idx = d["L_idx"], d["U_idx"]
            X_L, y_L, X_U, y_U = d["X_L"], d["y_L"], d["X_U"], d["y_U"]
            x_min, x_max, y_min, y_max = d["x_min"], d["x_max"], d["y_min"], d["y_max"]
            xx, yy, grid_pts = d["xx"], d["yy"], d["grid_pts"]

            if m_kind == "harmonic":
                y_labeled = np.full(len(y), -1, dtype=int)
                y_labeled[L_idx] = y_L
                solver = HarmonicSolver(sigma=sigma, k_neighbors=None)
                y_pred_full = solver.fit_predict(X, y_labeled, decision_rule="cmn")
                acc = accuracy_score(y_U, y_pred_full[U_idx]) * 100.0

                q1 = float(HarmonicSolver.estimate_priors(y_L, 2, classes=classes)[1])
                f_u_cmn = HarmonicSolver.cmn_probabilities_binary(solver.F_U_[:, 1], q1)

                ax.set_facecolor("#fafafa")
                ax.scatter(
                    X_U[:, 0], X_U[:, 1], c=f_u_cmn, cmap="coolwarm", vmin=0.0, vmax=1.0,
                    s=20, alpha=0.9, edgecolors="#333333", linewidths=0.2, zorder=3,
                )
                ax.scatter(
                    X_L[:, 0], X_L[:, 1], c=y_L, cmap="coolwarm", vmin=0.0, vmax=1.0,
                    s=115, marker="*", edgecolors="#111111", linewidths=0.9, zorder=5,
                )
                ax.set_aspect("equal")
            else:
                if m_kind == "knn":
                    k_eff = min(k_val, len(X_L))
                    clf = KNeighborsClassifier(n_neighbors=k_eff, weights=weights, metric="euclidean")
                    clf.fit(X_L, y_L)
                    probs = d["nn1_field"] if k_val == 1 else clf.predict_proba(grid_pts)[:, 1].reshape(xx.shape)
                    acc = accuracy_score(y_U, clf.predict(X_U)) * 100.0
                    dist_k = np.mean(d["sorted_dists"][:, :k_eff], axis=1).reshape(xx.shape)
                else:
                    nw = NadarayaWatsonClassifier(sigma=sigma)
                    probs = nw.predict_proba_from_split(X_L, y_L, grid_pts, classes=classes)[:, 1].reshape(xx.shape)
                    acc = accuracy_score(y_U, nw.predict_from_split(X_L, y_L, X_U, decision_rule="thresh", classes=classes)) * 100.0
                    dist_k = d["sorted_dists"][:, 0].reshape(xx.shape)

                if m_kind == "knn" and k_val == 1:
                    probs_vis = 0.08 + 0.84 * probs
                    base_rgb = cmap(probs_vis)[..., :3]
                    # Flat Voronoi colors (no distance-field fade, no black dividing contour)
                    rgb = 0.42 * base_rgb + 0.58 * 0.99
                elif m_kind == "knn" and k_val == 5:
                    probs_vis = 0.04 + 0.92 * probs
                    base_rgb = cmap(probs_vis)[..., :3]
                    d_lo = float(np.min(dist_k))
                    d_hi = float(np.percentile(dist_k, 92))
                    dist_norm = np.clip((dist_k - d_lo) / (d_hi - d_lo + 1e-12), 0.0, 1.0)
                    fade = (0.34 + 0.52 * np.exp(-1.2 * dist_norm))[..., None]
                    rgb = fade * base_rgb + (1.0 - fade) * 0.99
                else:
                    probs_vis = 0.08 + 0.84 * probs
                    base_rgb = cmap(probs_vis)[..., :3]
                    d_lo = float(np.min(dist_k))
                    d_hi = float(np.percentile(dist_k, 92))
                    dist_norm = np.clip((dist_k - d_lo) / (d_hi - d_lo + 1e-12), 0.0, 1.0)
                    fade = (0.18 + 0.50 * np.exp(-1.5 * dist_norm))[..., None]
                    rgb = fade * base_rgb + (1.0 - fade) * 0.99

                ax.imshow(
                    rgb,
                    origin="lower",
                    extent=[x_min, x_max, y_min, y_max],
                    aspect="equal",
                    interpolation="bilinear",
                )
                if m_kind == "knn" and k_val == 1:
                    voronoi_plot_2d(
                        Voronoi(X_L), ax=ax, show_vertices=False, show_points=False,
                        line_colors="#64748b", line_width=0.75, line_alpha=0.28,
                    )

                ax.scatter(
                    X_U[:, 0], X_U[:, 1], c=y_U, cmap="coolwarm",
                    s=11, alpha=0.75, edgecolors="none", zorder=3,
                )
                ax.scatter(
                    X_L[:, 0], X_L[:, 1], c=y_L, cmap="coolwarm",
                    s=65, marker="o", edgecolors="white", linewidths=1.3, zorder=4,
                )
                ax.scatter(
                    X_L[:, 0], X_L[:, 1], facecolors="none",
                    s=72, marker="o", edgecolors="#222222", linewidths=0.7, zorder=5,
                )

            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.tick_params(labelsize=8.5, colors="#444444")
            for spine in ax.spines.values():
                spine.set_edgecolor("#444444")
                spine.set_linewidth(0.9)

            ax.set_title(d["name"], fontsize=11.0, fontweight="bold", pad=6)
            ax.set_xlabel("$x_1$", fontsize=9.5)
            if col_idx == 0:
                ax.set_ylabel("$x_2$", fontsize=9.5)

            ax.text(
                0.96, 0.04, f"Acc = {acc:.1f}%",
                transform=ax.transAxes,
                ha="right", va="bottom",
                fontsize=9.0, color="#222222",
                bbox={"facecolor": "white", "edgecolor": "#cccccc", "linewidth": 0.6, "alpha": 0.85, "pad": 2.4},
            )

        fig.suptitle(suptitle, fontsize=12.0, fontweight="bold", y=0.955)
        out_stem = figures_dir / f"phase6_field_{slug}"
        fig.savefig(f"{out_stem}.png", dpi=300)
        fig.savefig(f"{out_stem}.pdf")
        plt.close(fig)
        print(f"  Saved {out_stem}.png and .pdf")


def run_phase6_local_averaging() -> None:
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    _compute_phase6_curves(metrics_dir)
    _plot_phase6_curves(metrics_dir, figures_dir)
    _plot_phase6_boundaries(figures_dir)
    _plot_phase6_knn_distance_fields(figures_dir)


if __name__ == "__main__":
    run_phase6_local_averaging()
