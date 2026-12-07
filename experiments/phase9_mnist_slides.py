"""
Phase 9: Clean Slide-Ready MNIST Balanced Comparison (Binary & 10-Class, n=2048).

Compares 5 methods on balanced MNIST (n=2048) across exact powers-of-2 labeled budgets:
  - Harmonic CMN (sigma-opt, 1D Isotropic Adjoint)
  - Harmonic CMN (fixed sigma)
  - Nadaraya-Watson (RBF, LOOCV-tuned sigma)
  - 1-NN
  - 5-NN (uniform)

Outputs two slide-sized figures:
  - results/figures/phase9_mnist_binary_vs_l.{png,pdf}     (l in [2..1024])
  - results/figures/phase9_mnist_multiclass_vs_l.{png,pdf} (l in [16..1024])
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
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

SPECS: list[dict[str, Any]] = [
    {
        "key": "binary",
        "title": 'MNIST Binary ("1" vs "2", Balanced, $n=2048$)',
        "n": 2048,
        "factor": 0.50,
        "cv_c_grid": [0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 1.00],
        "l_grid": [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024],
        "lr_scale": 1.0,
        "max_iter": 15,
    },
    {
        "key": "multiclass",
        "title": "MNIST 10-Class (Balanced, $n=2048$)",
        "n": 2048,
        "factor": 0.20,
        "cv_c_grid": [0.15, 0.20, 0.25, 0.30, 0.40, 0.50],
        "l_grid": [16, 32, 64, 128, 256, 512, 1024],
        "lr_scale": 0.35,
        "max_iter": 15,
    },
]

METHODS: list[tuple[str, str, str, float]] = [
    ("Harmonic CMN (784D σ-opt)", "D-", "#1e3a8a", 2.2),
    ("Harmonic CMN (1D CV σ)", "o--", "#3b82f6", 1.9),
    ("Nadaraya-Watson (LOOCV σ)", "s-.", "#d97706", 1.7),
    ("1-NN", "^:", "#c0392b", 1.8),
    ("5-NN", "v:", "#2a9d8f", 1.6),
]

NW_C_GRID = np.geomspace(0.02, 2.0, 41)


@cached_step("Phase 9a (Compute Slide-Ready MNIST Balanced Curves)")
def _compute_phase9(metrics_dir: Path, n_trials: int = 3, seed: int = 42) -> list[dict[str, Any]]:
    print("=" * 90)
    print("PHASE 9: Balanced MNIST (n=2048) — Harmonic (σ-opt & fixed) vs NW (LOOCV σ), 1-NN, 5-NN")
    print("=" * 90)

    rows: list[dict[str, Any]] = []
    for spec in SPECS:
        key = spec["key"]
        n = spec["n"]
        if key == "binary":
            X, y, d_med = load_dataset("mnist", n_samples=n, seed=seed)
            classes = np.array([0, 1], dtype=int)
        else:
            base, rem = divmod(n, 10)
            counts = [base + (1 if i < rem else 0) for i in range(10)]
            X, y = load_mnist_multiclass(n_samples=n, class_counts=counts, seed=seed)
            d_med = compute_median_distance(X, max_samples=2000, seed=seed)
            classes = np.arange(10, dtype=int)

        sigma_fix = spec["factor"] * d_med
        sigma_bounds = (0.05 * d_med, 50.0 * d_med)
        n_classes = len(classes)

        print(f"\n--- {spec['title']} | d_med={d_med:.4f}, sigma_fix={sigma_fix:.4f} ---")
        solver = HarmonicSolver(sigma=sigma_fix, epsilon_reg=1e-10)
        cv_solvers: dict[float, tuple[HarmonicSolver, np.ndarray]] = {}
        for c_val in spec["cv_c_grid"]:
            s_cv = HarmonicSolver(sigma=c_val * d_med, epsilon_reg=1e-10)
            cv_solvers[c_val] = (s_cv, s_cv.build_weight_matrix(X))
        nw_sigma_grid = NW_C_GRID * d_med
        knn1 = KNNLocalAverageClassifier(k=1, weights="uniform")
        knn5 = KNNLocalAverageClassifier(k=5, weights="uniform")

        for l_val in tqdm(spec["l_grid"], desc=f"Phase 9 | {key}"):
            accs: dict[str, list[float]] = {m: [] for m, *_ in METHODS}
            for t in range(n_trials):
                s = seed + t * 1000 + l_val
                if key == "binary":
                    L_idx, U_idx = sample_stratified_split(y, l=l_val, u=None, seed=s)
                else:
                    L_idx, U_idx = sample_multiclass_split(y, l=l_val, mode="balanced", seed=s)

                X_L, y_L = X[L_idx], y[L_idx]
                X_U, y_U = X[U_idx], y[U_idx]
                y_labeled = np.full(n, -1, dtype=int)
                y_labeled[L_idx] = y_L

                # 1) Harmonic CMN (per-l k-fold CV sigma on L, fallback to sigma_fix if min class count < 2)
                F_L = np.zeros((l_val, n_classes), dtype=np.float64)
                for c_i, c_v in enumerate(classes):
                    F_L[y_L == c_v, c_i] = 1.0
                min_cls_cnt = int(np.min([np.sum(y_L == c_v) for c_v in classes]))
                if min_cls_cnt >= 2:
                    n_folds = min(5, min_cls_cnt)
                    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=s)
                    best_c, best_cv = spec["factor"], -1.0
                    for c_val, (s_cv, W_cv) in cv_solvers.items():
                        try:
                            fold_accs = []
                            for tr, va in skf.split(L_idx, y_L):
                                L_tr, L_va = L_idx[tr], L_idx[va]
                                U_cv = np.concatenate([U_idx, L_va])
                                F_Ltr = np.zeros((len(L_tr), n_classes), dtype=np.float64)
                                for c_i, c_v in enumerate(classes):
                                    F_Ltr[y[L_tr] == c_v, c_i] = 1.0
                                F_Ucv = s_cv.solve_harmonic(W_cv, L_tr, U_cv, F_Ltr)
                                pred_va = s_cv.predict_cmn(F_Ucv, y[L_tr], classes=classes)[-len(L_va):]
                                fold_accs.append(float(accuracy_score(y[L_va], pred_va)))
                            mean_cv = float(np.mean(fold_accs))
                            if mean_cv > best_cv:
                                best_cv = mean_cv
                                best_c = c_val
                        except np.linalg.LinAlgError:
                            continue
                else:
                    best_c = spec["factor"]
                s_best, W_best = cv_solvers[best_c]
                F_U_cv = s_best.solve_harmonic(W_best, L_idx, U_idx, F_L)
                pred_cv = s_best.predict_cmn(F_U_cv, y_L, classes=classes)
                accs["Harmonic CMN (1D CV σ)"].append(float(accuracy_score(y_U, pred_cv)))

                # 2) Harmonic CMN (784D anisotropic sigma-opt)
                opt = solver.optimize_sigma_entropy(
                    X,
                    y_labeled,
                    sigma_init=sigma_fix,
                    eps=0.01,
                    method="adjoint",
                    anisotropic=True,
                    max_iter=spec["max_iter"],
                    lr=sigma_fix * spec["lr_scale"],
                    ftol=1e-7,
                    gtol=1e-6,
                    sigma_bounds=sigma_bounds,
                )
                f_tilde = opt["f_tilde"]
                if n_classes == 2:
                    pred_opt = classes[(f_tilde >= 0.5).astype(int)]
                else:
                    pred_opt = classes[np.argmax(f_tilde, axis=1)]
                accs["Harmonic CMN (784D σ-opt)"].append(float(accuracy_score(y_U, pred_opt)))

                # 3) NW (LOOCV-tuned sigma), 1-NN, 5-NN
                loocv = NadarayaWatsonClassifier.select_sigma_loocv(
                    X_L, y_L, nw_sigma_grid, criterion="log_loss", classes=classes
                )
                nw = NadarayaWatsonClassifier(sigma=float(loocv["sigma_best"]))
                accs["Nadaraya-Watson (LOOCV σ)"].append(
                    float(accuracy_score(y_U, nw.predict_from_split(X_L, y_L, X_U, decision_rule="thresh", classes=classes)))
                )
                accs["1-NN"].append(float(accuracy_score(y_U, knn1.predict_from_split(X_L, y_L, X_U))))
                accs["5-NN"].append(float(accuracy_score(y_U, knn5.predict_from_split(X_L, y_L, X_U))))

            for m_name, *_ in METHODS:
                rows.append({
                    "task": key,
                    "n": n,
                    "l": l_val,
                    "u": n - l_val,
                    "method": m_name,
                    "acc_mean": float(np.mean(accs[m_name])),
                    "acc_std": float(np.std(accs[m_name])),
                })

            print(
                f"  l={l_val:3d} | 784D-Opt: {np.mean(accs['Harmonic CMN (784D σ-opt)'])*100:5.1f}% "
                f"| 1D-CV: {np.mean(accs['Harmonic CMN (1D CV σ)'])*100:5.1f}% "
                f"| NW(LOO): {np.mean(accs['Nadaraya-Watson (LOOCV σ)'])*100:5.1f}% "
                f"| 1-NN: {np.mean(accs['1-NN'])*100:5.1f}% "
                f"| 5-NN: {np.mean(accs['5-NN'])*100:5.1f}%"
            )

    csv_path = metrics_dir / "phase9_mnist_slides.csv"
    write_csv(csv_path, list(rows[0].keys()), rows)
    print(f"\n[OK] Saved {csv_path}")
    return rows


@cached_step("Phase 9b (Plot Slide-Ready MNIST Balanced Figures)")
def _plot_phase9(metrics_dir: Path, figures_dir: Path) -> None:
    with open(metrics_dir / "phase9_mnist_slides.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for spec in SPECS:
        key = spec["key"]
        fig, ax = plt.subplots(figsize=(5.6, 4.1), constrained_layout=True)
        for m_name, fmt, col, lw in METHODS:
            sub = sorted(
                [r for r in rows if r["task"] == key and r["method"] == m_name],
                key=lambda r: int(r["l"]),
            )
            ls = np.array([int(r["l"]) for r in sub], dtype=float)
            m = np.array([float(r["acc_mean"]) * 100.0 for r in sub])
            s = np.array([float(r["acc_std"]) * 100.0 for r in sub])
            ax.plot(ls, m, fmt, color=col, lw=lw, ms=5.0, label=m_name)
            if m_name in ("Harmonic CMN (784D σ-opt)", "1-NN"):
                ax.fill_between(ls, m - s, m + s, color=col, alpha=0.11)

        ax.set_xscale("log", base=2)
        ax.set_xticks(spec["l_grid"])
        ax.set_xticklabels([str(v) for v in spec["l_grid"]])
        ax.set_ylim(65 if key == "binary" else 30, 100 if key == "binary" else 95)
        ax.set_xlabel(r"Labeled points $l$ ($\log_2$ scale, $n=2048$)", fontsize=10.5)
        ax.set_ylabel(r"Accuracy on $U$ (%)", fontsize=10.5)
        ax.set_title(spec["title"], fontsize=11.0, fontweight="bold")
        ax.grid(True, alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", fontsize=8.3, frameon=True, framealpha=0.92)

        out_stem = figures_dir / f"phase9_mnist_{key}_vs_l"
        fig.savefig(f"{out_stem}.png", dpi=300)
        fig.savefig(f"{out_stem}.pdf")
        plt.close(fig)
        print(f"  Saved {out_stem}.png and .pdf")


def run_phase9_mnist_slides() -> None:
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    _compute_phase9(metrics_dir)
    _plot_phase9(metrics_dir, figures_dir)


if __name__ == "__main__":
    run_phase9_mnist_slides()
