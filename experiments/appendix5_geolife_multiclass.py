"""
Appendix 5: Multiclass 4-Mode Harmonic Learning on Geolife_4 (Replica of Phase 5).

Evaluates Harmonic Energy Minimization (single Cholesky factorization across C=4 classes)
comparing Standard Thresholding ('thresh'), Class Mass Normalization ('CMN'), and 1-NN
across two scenarios on Geolife_4 (n=4000, m=6, X_std, classes={walk, bike, bus, car}):
  - Scenario A: Geolife_4_Natural_Imbalanced (mode='proportional')
  - Scenario B: Geolife_4_Balanced (mode='balanced')

Includes:
- Anti-leakage pre-sweep check of sigma / d_med in {0.15, 0.20, 0.25, 0.35, 0.50}
- Proposition 2 verification (max row sum error < 1e-9)
- Point-wise l_grid = [8, 16, 32, 64, 120, 200] (10 trials each)
- Additional trajectory-wise evaluation (3 traj/class, 10 trials)
- Class mass diagnostics & 4x4 confusion matrices aggregated over 10 trials at l=32
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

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
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import (
    compute_median_distance,
    load_geolife,
    sample_multiclass_split,
    sample_trajectory_split,
)
from src.experiment_utils import cached_step
from src.harmonic_solver import HarmonicSolver


CLASS_NAMES = ["walk", "bike", "bus", "car"]
CLASS_LABELS_PRETTY = ["Walk", "Bike", "Bus", "Car/Taxi"]


def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _select_operational_sigma_no_leakage(X: np.ndarray, d_med: float) -> tuple[float, float, list[dict[str, Any]]]:
    """
    Pre-sweep sigma / d_med in {0.15, 0.20, 0.25, 0.35, 0.50} using ONLY unlabeled
    graph degree & Laplacian conditioning diagnostics (zero test label leakage).
    Prefers 0.25 * d_med (or 0.35 / 0.20) if deg_min > 0 and deg_median is healthy.
    """
    factors = [0.15, 0.20, 0.25, 0.35, 0.50]
    sweep_info: list[dict[str, Any]] = []
    solver_tmp = HarmonicSolver(sigma=1.0, k_neighbors=None, solver_type="cholesky")
    for fac in factors:
        sig = float(fac * d_med)
        W = solver_tmp.build_weight_matrix(X, sigma=sig)
        degs = np.sum(W, axis=1)
        deg_min = float(np.min(degs))
        deg_med = float(np.median(degs))
        deg_max = float(np.max(degs))
        sweep_info.append({
            "factor": fac,
            "sigma": sig,
            "deg_min": deg_min,
            "deg_median": deg_med,
            "deg_max": deg_max,
        })
        print(f"    Pre-sweep factor={fac:.2f} (sigma={sig:.4f}): deg_min={deg_min:.3e}, deg_med={deg_med:.2f}, deg_max={deg_max:.2f}")

    # Pick smallest factor >= 0.25 with deg_min > 1e-12 and deg_med >= 15 (sharp local graph without underflow)
    chosen = None
    for row in sweep_info:
        if row["factor"] >= 0.25 and row["deg_min"] > 1e-12 and row["deg_median"] >= 15.0:
            chosen = row
            break
    if chosen is None:
        chosen = max(sweep_info, key=lambda r: (r["deg_min"] > 0.0, r["factor"]))
    return float(chosen["factor"]), float(chosen["sigma"]), sweep_info


@cached_step(
    outputs=[
        "results/metrics/appendix5_geolife_class_mass_diagnostics.csv",
        "results/metrics/appendix5_geolife_confusion_matrices.json",
        "results/metrics/appendix5_geolife_multiclass_curves.csv",
        "results/figures/appendix5_geolife_mass_and_confusion.png",
        "results/figures/appendix5_geolife_mass_and_confusion.pdf",
        "results/figures/appendix5_geolife_multiclass_curves.png",
        "results/figures/appendix5_geolife_multiclass_curves.pdf",
        "results/figures/appendix5_geolife_multiclass_map.png",
        "results/figures/appendix5_geolife_multiclass_map.pdf",
    ],
    name="Appendix 5 (Geolife Multiclass)",
)
def run_appendix5_geolife_multiclass() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    t_start = time.perf_counter()
    print("=" * 92)
    print("APPENDIX 5: Multiclass 4-Mode Harmonic Learning on Geolife_4 (Natural vs Balanced)")
    print("=" * 92)

    scenarios = [
        {
            "key": "Geolife_4_Natural_Imbalanced",
            "title": "Natural Imbalanced",
            "loader_scen": "natural_imbalanced",
            "split_mode": "proportional",
        },
        {
            "key": "Geolife_4_Balanced",
            "title": "Balanced (1000/class)",
            "loader_scen": "balanced",
            "split_mode": "balanced",
        },
    ]

    n_samples = 4000
    n_classes = 4
    l_grid = [8, 16, 32, 64, 120, 200]
    n_trials = 10
    diag_l = 32

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    curve_rows: list[dict[str, Any]] = []
    mass_rows: list[dict[str, Any]] = []
    confusion_payload: dict[str, Any] = {}
    plot_curves: dict[str, dict[str, Any]] = {}
    plot_cms: dict[str, dict[str, Any]] = {}
    map_trial0_nat: dict[str, Any] = {}

    for sc in scenarios:
        sc_key = sc["key"]
        print(f"\n--- Scenario: {sc_key} ---")
        ds = load_geolife(task="multiclass", scenario=sc["loader_scen"], n_samples=n_samples, standardize=True, seed=42)
        X = ds["X_std"]
        X_raw = ds["X_raw"]
        y = ds["y"]
        traj_id = ds["traj_id"]
        counts_sc = [int(np.sum(y == c)) for c in range(n_classes)]
        print(f"  Counts: {dict(zip(CLASS_NAMES, counts_sc))}")

        d_med = compute_median_distance(X, max_samples=2000, seed=42)
        print(f"  d_med = {d_med:.4f} | Running anti-leakage sigma pre-sweep...")
        op_factor, op_sigma, sweep_info = _select_operational_sigma_no_leakage(X, d_med)
        print(f"  Selected operational scale: factor={op_factor:.2f} -> sigma={op_sigma:.4f}")

        solver = HarmonicSolver(sigma=op_sigma, k_neighbors=None, solver_type="cholesky")
        print(f"  Precomputing dense W ({n_samples} x {n_samples})...")
        W = solver.build_weight_matrix(X)

        sc_plot: dict[str, list[float]] = {
            "l_grid": l_grid,
            "acc_th_m": [], "acc_th_s": [],
            "acc_cmn_m": [], "acc_cmn_s": [],
            "acc_1nn_m": [], "acc_1nn_s": [],
            "bal_th_m": [], "bal_th_s": [],
            "bal_cmn_m": [], "bal_cmn_s": [],
            "bal_1nn_m": [], "bal_1nn_s": [],
        }

        for l_val in l_grid:
            u_val = n_samples - l_val
            acc_th_l, bal_th_l, f1_th_l = [], [], []
            acc_cm_l, bal_cm_l, f1_cm_l = [], [], []
            acc_nn_l, bal_nn_l, f1_nn_l = [], [], []
            row_sum_errs, solve_times = [], []

            # Aggregators at l=32
            cm_th_sum = np.zeros((n_classes, n_classes), dtype=np.int64)
            cm_cm_sum = np.zeros((n_classes, n_classes), dtype=np.int64)
            pi_u_list, q_l_list, m_u_list, p_th_list, p_cm_list = [], [], [], [], []

            for t in range(n_trials):
                t_seed = 42 + t * 1000
                L_idx, U_idx = sample_multiclass_split(y, l=l_val, mode=sc["split_mode"], seed=t_seed)
                y_L = y[L_idx]
                y_U = y[U_idx]

                F_L = np.zeros((l_val, n_classes), dtype=np.float64)
                for c in range(n_classes):
                    F_L[y_L == c, c] = 1.0

                ts0 = time.perf_counter()
                F_U = solver.solve_harmonic(W, L_idx, U_idx, F_L, compute_cond=False)
                solve_times.append(time.perf_counter() - ts0)

                verif = solver.verify_harmonic_probabilities(F_U)
                assert verif["max_row_sum_error"] < 1e-9, f"Prop 2 violated: {verif}"
                row_sum_errs.append(verif["max_row_sum_error"])

                pred_th = solver.predict_thresh(F_U)
                pred_cm = solver.predict_cmn(F_U, y_L)

                knn = KNeighborsClassifier(n_neighbors=1, metric="euclidean")
                knn.fit(X[L_idx], y_L)
                pred_nn = knn.predict(X[U_idx])

                acc_th_l.append(float(accuracy_score(y_U, pred_th)))
                bal_th_l.append(float(balanced_accuracy_score(y_U, pred_th)))
                f1_th_l.append(float(f1_score(y_U, pred_th, average="macro", zero_division=0)))

                acc_cm_l.append(float(accuracy_score(y_U, pred_cm)))
                bal_cm_l.append(float(balanced_accuracy_score(y_U, pred_cm)))
                f1_cm_l.append(float(f1_score(y_U, pred_cm, average="macro", zero_division=0)))

                acc_nn_l.append(float(accuracy_score(y_U, pred_nn)))
                bal_nn_l.append(float(balanced_accuracy_score(y_U, pred_nn)))
                f1_nn_l.append(float(f1_score(y_U, pred_nn, average="macro", zero_division=0)))

                if l_val == diag_l:
                    cm_th_sum += confusion_matrix(y_U, pred_th, labels=list(range(n_classes)))
                    cm_cm_sum += confusion_matrix(y_U, pred_cm, labels=list(range(n_classes)))
                    u_f = float(len(U_idx))
                    l_f = float(len(L_idx))
                    pi_u_list.append([float(np.sum(y_U == c)) / u_f for c in range(n_classes)])
                    q_l_list.append([(float(np.sum(y_L == c)) + 1.0) / (l_f + n_classes) for c in range(n_classes)])
                    m_u_list.append((np.sum(F_U, axis=0) / u_f).tolist())
                    p_th_list.append([float(np.sum(pred_th == c)) / u_f for c in range(n_classes)])
                    p_cm_list.append([float(np.sum(pred_cm == c)) / u_f for c in range(n_classes)])

                    if t == 0 and sc_key == "Geolife_4_Natural_Imbalanced":
                        map_trial0_nat = {
                            "X_raw": X_raw,
                            "y": y,
                            "L_idx": L_idx,
                            "U_idx": U_idx,
                            "pred_th": pred_th.copy(),
                            "pred_cm": pred_cm.copy(),
                            "acc_th": acc_th_l[-1],
                            "acc_cm": acc_cm_l[-1],
                            "bal_th": bal_th_l[-1],
                            "bal_cm": bal_cm_l[-1],
                        }

            row = {
                "scenario": sc_key,
                "split_mode": "point-wise",
                "l": l_val,
                "u": u_val,
                "sigma_factor": op_factor,
                "sigma": round(op_sigma, 4),
                "acc_thresh_mean": float(np.mean(acc_th_l)),
                "acc_thresh_std": float(np.std(acc_th_l)),
                "bal_acc_thresh_mean": float(np.mean(bal_th_l)),
                "bal_acc_thresh_std": float(np.std(bal_th_l)),
                "macro_f1_thresh_mean": float(np.mean(f1_th_l)),
                "acc_cmn_mean": float(np.mean(acc_cm_l)),
                "acc_cmn_std": float(np.std(acc_cm_l)),
                "bal_acc_cmn_mean": float(np.mean(bal_cm_l)),
                "bal_acc_cmn_std": float(np.std(bal_cm_l)),
                "macro_f1_cmn_mean": float(np.mean(f1_cm_l)),
                "acc_1nn_mean": float(np.mean(acc_nn_l)),
                "acc_1nn_std": float(np.std(acc_nn_l)),
                "bal_acc_1nn_mean": float(np.mean(bal_nn_l)),
                "bal_acc_1nn_std": float(np.std(bal_nn_l)),
                "macro_f1_1nn_mean": float(np.mean(f1_nn_l)),
                "delta_acc_cmn": float(np.mean(acc_cm_l) - np.mean(acc_th_l)),
                "delta_bal_acc_cmn": float(np.mean(bal_cm_l) - np.mean(bal_th_l)),
                "max_row_sum_err": float(np.max(row_sum_errs)),
                "mean_solve_time_sec": float(np.mean(solve_times)),
            }
            curve_rows.append(row)
            sc_plot["acc_th_m"].append(row["acc_thresh_mean"] * 100.0)
            sc_plot["acc_th_s"].append(row["acc_thresh_std"] * 100.0)
            sc_plot["acc_cmn_m"].append(row["acc_cmn_mean"] * 100.0)
            sc_plot["acc_cmn_s"].append(row["acc_cmn_std"] * 100.0)
            sc_plot["acc_1nn_m"].append(row["acc_1nn_mean"] * 100.0)
            sc_plot["acc_1nn_s"].append(row["acc_1nn_std"] * 100.0)
            sc_plot["bal_th_m"].append(row["bal_acc_thresh_mean"] * 100.0)
            sc_plot["bal_th_s"].append(row["bal_acc_thresh_std"] * 100.0)
            sc_plot["bal_cmn_m"].append(row["bal_acc_cmn_mean"] * 100.0)
            sc_plot["bal_cmn_s"].append(row["bal_acc_cmn_std"] * 100.0)
            sc_plot["bal_1nn_m"].append(row["bal_acc_1nn_mean"] * 100.0)
            sc_plot["bal_1nn_s"].append(row["bal_acc_1nn_std"] * 100.0)

            print(
                f"  l={l_val:3d} | Thresh={row['acc_thresh_mean']*100:5.2f}% (Bal={row['bal_acc_thresh_mean']*100:5.2f}%) | "
                f"CMN={row['acc_cmn_mean']*100:5.2f}% (Bal={row['bal_acc_cmn_mean']*100:5.2f}%, F1={row['macro_f1_cmn_mean']*100:5.2f}%) | "
                f"1-NN={row['acc_1nn_mean']*100:5.2f}% | RowErr={row['max_row_sum_err']:.2e}"
            )

            if l_val == diag_l:
                cm_th_norm = cm_th_sum / np.maximum(cm_th_sum.sum(axis=1, keepdims=True), 1)
                cm_cm_norm = cm_cm_sum / np.maximum(cm_cm_sum.sum(axis=1, keepdims=True), 1)
                plot_cms[sc_key] = {
                    "title": sc["title"],
                    "cm_thresh": cm_th_norm,
                    "cm_cmn": cm_cm_norm,
                }
                confusion_payload[sc_key] = {
                    "l": diag_l,
                    "sigma_factor": op_factor,
                    "sigma": op_sigma,
                    "pre_sweep": sweep_info,
                    "cm_thresh_counts": cm_th_sum.tolist(),
                    "cm_cmn_counts": cm_cm_sum.tolist(),
                    "cm_thresh_row_norm": cm_th_norm.tolist(),
                    "cm_cmn_row_norm": cm_cm_norm.tolist(),
                }
                pi_m = np.mean(pi_u_list, axis=0)
                q_m = np.mean(q_l_list, axis=0)
                mu_m = np.mean(m_u_list, axis=0)
                pth_m = np.mean(p_th_list, axis=0)
                pcm_m = np.mean(p_cm_list, axis=0)
                for c in range(n_classes):
                    mass_rows.append({
                        "scenario": sc_key,
                        "l": diag_l,
                        "class_id": c,
                        "class_name": CLASS_NAMES[c],
                        "true_prop_u": float(pi_m[c]),
                        "laplace_prior_q": float(q_m[c]),
                        "harmonic_mass_frac": float(mu_m[c]),
                        "pred_frac_thresh": float(pth_m[c]),
                        "pred_frac_cmn": float(pcm_m[c]),
                        "recall_thresh": float(cm_th_norm[c, c]),
                        "recall_cmn": float(cm_cm_norm[c, c]),
                    })

        # Additional trajectory-wise evaluation (3 traj/class, 10 trials)
        tr_acc_th, tr_bal_th, tr_f1_th = [], [], []
        tr_acc_cm, tr_bal_cm, tr_f1_cm = [], [], []
        tr_acc_nn, tr_bal_nn, tr_f1_nn = [], [], []
        tr_l_list, tr_u_list, tr_errs = [], [], []
        for t in range(n_trials):
            t_seed = 42 + t * 1000
            L_idx, U_idx = sample_trajectory_split(y, traj_id, n_trajs_per_class=3, seed=t_seed)
            y_L = y[L_idx]
            y_U = y[U_idx]
            F_L = np.zeros((len(L_idx), n_classes), dtype=np.float64)
            for c in range(n_classes):
                F_L[y_L == c, c] = 1.0
            F_U = solver.solve_harmonic(W, L_idx, U_idx, F_L, compute_cond=False)
            verif = solver.verify_harmonic_probabilities(F_U)
            assert verif["max_row_sum_error"] < 1e-9
            tr_errs.append(verif["max_row_sum_error"])
            pred_th = solver.predict_thresh(F_U)
            pred_cm = solver.predict_cmn(F_U, y_L)
            knn = KNeighborsClassifier(n_neighbors=1, metric="euclidean").fit(X[L_idx], y_L)
            pred_nn = knn.predict(X[U_idx])

            tr_acc_th.append(float(accuracy_score(y_U, pred_th)))
            tr_bal_th.append(float(balanced_accuracy_score(y_U, pred_th)))
            tr_f1_th.append(float(f1_score(y_U, pred_th, average="macro", zero_division=0)))
            tr_acc_cm.append(float(accuracy_score(y_U, pred_cm)))
            tr_bal_cm.append(float(balanced_accuracy_score(y_U, pred_cm)))
            tr_f1_cm.append(float(f1_score(y_U, pred_cm, average="macro", zero_division=0)))
            tr_acc_nn.append(float(accuracy_score(y_U, pred_nn)))
            tr_bal_nn.append(float(balanced_accuracy_score(y_U, pred_nn)))
            tr_f1_nn.append(float(f1_score(y_U, pred_nn, average="macro", zero_division=0)))
            tr_l_list.append(len(L_idx))
            tr_u_list.append(len(U_idx))

        tr_row = {
            "scenario": sc_key,
            "split_mode": "trajectory-wise (3 traj/class)",
            "l": round(float(np.mean(tr_l_list)), 1),
            "u": round(float(np.mean(tr_u_list)), 1),
            "sigma_factor": op_factor,
            "sigma": round(op_sigma, 4),
            "acc_thresh_mean": float(np.mean(tr_acc_th)),
            "acc_thresh_std": float(np.std(tr_acc_th)),
            "bal_acc_thresh_mean": float(np.mean(tr_bal_th)),
            "bal_acc_thresh_std": float(np.std(tr_bal_th)),
            "macro_f1_thresh_mean": float(np.mean(tr_f1_th)),
            "acc_cmn_mean": float(np.mean(tr_acc_cm)),
            "acc_cmn_std": float(np.std(tr_acc_cm)),
            "bal_acc_cmn_mean": float(np.mean(tr_bal_cm)),
            "bal_acc_cmn_std": float(np.std(tr_bal_cm)),
            "macro_f1_cmn_mean": float(np.mean(tr_f1_cm)),
            "acc_1nn_mean": float(np.mean(tr_acc_nn)),
            "acc_1nn_std": float(np.std(tr_acc_nn)),
            "bal_acc_1nn_mean": float(np.mean(tr_bal_nn)),
            "bal_acc_1nn_std": float(np.std(tr_bal_nn)),
            "macro_f1_1nn_mean": float(np.mean(tr_f1_nn)),
            "delta_acc_cmn": float(np.mean(tr_acc_cm) - np.mean(tr_acc_th)),
            "delta_bal_acc_cmn": float(np.mean(tr_bal_cm) - np.mean(tr_bal_th)),
            "max_row_sum_err": float(np.max(tr_errs)),
            "mean_solve_time_sec": 0.0,
        }
        curve_rows.append(tr_row)
        print(
            f"  [Traj-wise 3/cls, l_avg={tr_row['l']:.1f}] Thresh={tr_row['acc_thresh_mean']*100:5.2f}% | "
            f"CMN={tr_row['acc_cmn_mean']*100:5.2f}% (Bal={tr_row['bal_acc_cmn_mean']*100:5.2f}%) | "
            f"1-NN={tr_row['acc_1nn_mean']*100:5.2f}%"
        )

        plot_curves[sc_key] = sc_plot

    _save_csv(metrics_dir / "appendix5_geolife_multiclass_curves.csv", curve_rows)
    _save_csv(metrics_dir / "appendix5_geolife_class_mass_diagnostics.csv", mass_rows)
    with open(metrics_dir / "appendix5_geolife_confusion_matrices.json", "w", encoding="utf-8") as f:
        json.dump(confusion_payload, f, indent=2)

    # -------------------------------------------------------------------------
    # FIGURES
    # -------------------------------------------------------------------------
    print("\nGenerating Appendix 5 figures...")

    # Fig 1: appendix5_geolife_multiclass_curves.{png,pdf} (2x2)
    fig1, axes1 = plt.subplots(2, 2, figsize=(14.5, 10.2), sharex=True)
    for col_idx, sc in enumerate(scenarios):
        sp = plot_curves[sc["key"]]
        lg = sp["l_grid"]
        for row_idx, (metric_prefix, ylabel) in enumerate([
            ("acc", "Global Accuracy on $U$ (%)"),
            ("bal", "Balanced Accuracy on $U$ (%)"),
        ]):
            ax = axes1[row_idx, col_idx]
            for key_m, lbl, col, fmt in [
                (f"{metric_prefix}_cmn", "Harmonic CMN", "#1f77b4", "o-"),
                (f"{metric_prefix}_th", "Standard Thresh", "#d62728", "s--"),
                (f"{metric_prefix}_1nn", "1-NN Baseline", "#2ca02c", "^:"),
            ]:
                m = np.array(sp[f"{key_m}_m"])
                s = np.array(sp[f"{key_m}_s"])
                ax.plot(lg, m, fmt, color=col, linewidth=2.1, label=lbl)
                ax.fill_between(lg, m - s, m + s, color=col, alpha=0.14)
            ax.set_xscale("log", base=2)
            ax.set_xticks(lg)
            ax.set_xticklabels([str(lv) for lv in lg])
            if row_idx == 1:
                ax.set_xlabel("Number of Labeled Points $l$ (log scale)", fontsize=10.5)
            if col_idx == 0:
                ax.set_ylabel(ylabel, fontsize=10.5)
            ax.set_title(f"{sc['title']} — {'Global' if row_idx == 0 else 'Balanced'} Accuracy", fontsize=11, fontweight="bold")
            ax.legend(loc="lower right", fontsize=9)
            ax.grid(True, alpha=0.28)

    plt.tight_layout()
    fig1.savefig(figures_dir / "appendix5_geolife_multiclass_curves.png", dpi=300, bbox_inches="tight")
    fig1.savefig(figures_dir / "appendix5_geolife_multiclass_curves.pdf", bbox_inches="tight")
    plt.close(fig1)

    # Fig 2: appendix5_geolife_mass_and_confusion.{png,pdf} (2x3 at l=32)
    fig2, axes2 = plt.subplots(2, 3, figsize=(18.5, 10.5))
    x_c = np.arange(n_classes)
    for row_idx, sc in enumerate(scenarios):
        sc_key = sc["key"]
        m_sub = [r for r in mass_rows if r["scenario"] == sc_key]
        ax_mass = axes2[row_idx, 0]
        w_b = 0.24
        ax_mass.bar(x_c - w_b, [r["true_prop_u"] * 100.0 for r in m_sub], width=w_b, color="#7f7f7f", label=r"True $\pi_c$")
        ax_mass.bar(x_c, [r["pred_frac_thresh"] * 100.0 for r in m_sub], width=w_b, color="#d62728", label="Pred Thresh")
        ax_mass.bar(x_c + w_b, [r["pred_frac_cmn"] * 100.0 for r in m_sub], width=w_b, color="#1f77b4", label="Pred CMN")
        ax_mass.set_xticks(x_c)
        ax_mass.set_xticklabels(CLASS_LABELS_PRETTY, fontsize=9.5)
        ax_mass.set_ylabel("Class Proportion (%)", fontsize=10)
        ax_mass.set_title(f"{sc['title']} ($l={diag_l}$)\nPredicted Mass vs True Priors", fontsize=10.5, fontweight="bold")
        ax_mass.legend(loc="upper right", fontsize=8)
        ax_mass.grid(True, axis="y", alpha=0.28)

        for col_idx, (cm_key, r_lbl) in enumerate([("cm_thresh", "Standard Thresh"), ("cm_cmn", "CMN")], start=1):
            ax_cm = axes2[row_idx, col_idx]
            cm_pct = plot_cms[sc_key][cm_key] * 100.0
            im = ax_cm.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=100.0)
            for i in range(n_classes):
                for j in range(n_classes):
                    v = cm_pct[i, j]
                    txt_c = "white" if v > 55.0 else "black"
                    ax_cm.text(j, i, f"{v:.1f}%", ha="center", va="center", color=txt_c,
                               fontsize=9.0, fontweight="bold" if i == j else "normal")
            ax_cm.set_xticks(x_c)
            ax_cm.set_yticks(x_c)
            ax_cm.set_xticklabels(CLASS_LABELS_PRETTY, fontsize=9.0)
            ax_cm.set_yticklabels(CLASS_LABELS_PRETTY, fontsize=9.0)
            ax_cm.set_xlabel("Predicted Mode", fontsize=9.5)
            if col_idx == 1:
                ax_cm.set_ylabel("True Mode", fontsize=9.5)
            ax_cm.set_title(f"{sc['title']} ($l={diag_l}$)\n{r_lbl} Confusion (%)", fontsize=10.5, fontweight="bold")
            fig2.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig2.savefig(figures_dir / "appendix5_geolife_mass_and_confusion.png", dpi=300, bbox_inches="tight")
    fig2.savefig(figures_dir / "appendix5_geolife_mass_and_confusion.pdf", bbox_inches="tight")
    plt.close(fig2)

    # Fig 3: appendix5_geolife_multiclass_map.{png,pdf} (1x3 on real 2D map, Natural Imbalanced l=32 Trial 0)
    fig3, axes3 = plt.subplots(1, 3, figsize=(17.5, 5.5), sharex=True, sharey=True)
    x_km = map_trial0_nat["X_raw"][:, 0] / 1000.0
    y_km = map_trial0_nat["X_raw"][:, 1] / 1000.0
    y_nat = map_trial0_nat["y"]
    L0 = map_trial0_nat["L_idx"]
    U0 = map_trial0_nat["U_idx"]
    palette4 = {0: "#1f77b4", 1: "#2ca02c", 2: "#ff7f0e", 3: "#d62728"}

    panels_m = [
        (y_nat, np.arange(len(y_nat)), "Ground Truth + $L$ Seeds ($l=32$)"),
        (map_trial0_nat["pred_th"], U0, f"Standard Thresh\nAcc={map_trial0_nat['acc_th']*100:.1f}% (Bal={map_trial0_nat['bal_th']*100:.1f}%)"),
        (map_trial0_nat["pred_cm"], U0, f"CMN\nAcc={map_trial0_nat['acc_cm']*100:.1f}% (Bal={map_trial0_nat['bal_cm']*100:.1f}%)"),
    ]
    for idx_p, (vals, idxs, ttl) in enumerate(panels_m):
        ax = axes3[idx_p]
        for c in range(n_classes):
            sub = idxs[vals == c] if idx_p > 0 else np.flatnonzero(y_nat == c)
            ax.scatter(x_km[sub], y_km[sub], c=palette4[c], s=7, alpha=0.55, label=CLASS_LABELS_PRETTY[c], edgecolors="none")
        for c in range(n_classes):
            lc = L0[y_nat[L0] == c]
            ax.scatter(x_km[lc], y_km[lc], c=palette4[c], marker="*", s=140, edgecolors="black", linewidths=0.7, zorder=5)
        ax.set_title(ttl, fontsize=11, fontweight="bold")
        ax.set_xlabel("$x_m$ [km]", fontsize=10)
        if idx_p == 0:
            ax.set_ylabel("$y_m$ [km]", fontsize=10)
        ax.legend(loc="upper right", fontsize=8.5, markerscale=1.8)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)

    fig3.suptitle(
        r"$\mathrm{Geolife\_4\_Natural\_Imbalanced}$ ($n=4000$, $l=32$, Trial 0): Spatial Mode Classification Map",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig3.savefig(figures_dir / "appendix5_geolife_multiclass_map.png", dpi=300, bbox_inches="tight")
    fig3.savefig(figures_dir / "appendix5_geolife_multiclass_map.pdf", bbox_inches="tight")
    plt.close(fig3)

    print(f"\n[OK] Appendix 5 completed in {time.perf_counter() - t_start:.2f}s.")
    return curve_rows, mass_rows


if __name__ == "__main__":
    run_appendix5_geolife_multiclass()
