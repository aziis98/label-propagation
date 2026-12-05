"""
Phase 5: Multiclass Harmonic Energy Minimization on General 10-Class MNIST (0-9).

Verifies the matrix multiclass harmonic architecture:
    Delta_UU F_U = W_UL F_L  (single Cholesky factorization across all C=10 classes)
    Proposition 2: row-wise probability conservation sum_c F_U(i, c) = 1
and systematically compares Standard Thresholding ("fifty-fifty" / thresh) vs
Class Mass Normalization (CMN) and 1-NN supervised baseline across two scenarios:
- Scenario A: MNIST_10_Balanced   ([400] * 10, n=4000)
- Scenario B: MNIST_10_Imbalanced ([455, 213, 129, 100, 754, 970, 275, 585, 166, 353], n=4000)
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.neighbors import KNeighborsClassifier
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import (
    compute_median_distance,
    load_mnist_multiclass,
    sample_multiclass_split,
)
from src.experiment_utils import cached_step, write_csv
from src.harmonic_solver import HarmonicSolver


# For 10-class MNIST (28x28, d_med ~ 10.2), sigma = 0.20 * d_med (~ 2.04) resolves
# intra-digit neighborhoods without cross-digit blurring or degree underflow (deg_min ~ 1e-8).
SIGMA_FACTOR_MNIST = 0.20
CLASSES_10 = np.arange(10, dtype=int)

SCENARIOS = [
    {
        "name": "MNIST_10_Balanced",
        "title": "MNIST 10-Class Balanced",
        "class_counts": [400] * 10,
        "split_mode": "balanced",
    },
    {
        "name": "MNIST_10_Imbalanced",
        "title": "MNIST 10-Class Imbalanced (Exp 2b)",
        "class_counts": [455, 213, 129, 100, 754, 970, 275, 585, 166, 353],
        "split_mode": "proportional",
    },
]


def _save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    write_csv(path, list(rows[0].keys()), rows)


@cached_step("Phase 5a (Compute Multiclass MNIST)")
def _compute_phase5_multiclass(metrics_dir: Path) -> None:
    print("=" * 90)
    print("PHASE 5: Multiclass Harmonic Energy Minimization on 10-Class MNIST (Thresh vs CMN)")
    print("Zhu, Ghahramani, Lafferty (ICML 2003)")
    print("=" * 90)

    l_grid = [10, 20, 40, 80, 120, 200]
    n_trials = 10
    diag_l = 40

    curves_rows: list[dict] = []
    mass_diag_rows: list[dict] = []
    cm_export: dict[str, dict] = {"l": diag_l, "digits": CLASSES_10.tolist(), "scenarios": {}}

    plot_curves: dict[str, dict] = {}
    plot_diag: dict[str, dict] = {}
    plot_cms: dict[str, dict] = {}

    for sc in SCENARIOS:
        sc_name = sc["name"]
        sc_title = sc["title"]
        class_counts = sc["class_counts"]
        split_mode = sc["split_mode"]
        n_total = sum(class_counts)

        print(f"\n--- Scenario: {sc_name} (n={n_total}, split_mode='{split_mode}') ---")
        X, y = load_mnist_multiclass(n_samples=n_total, class_counts=class_counts, seed=42)
        d_med = compute_median_distance(X, max_samples=2000, seed=42)
        sigma = SIGMA_FACTOR_MNIST * d_med

        solver = HarmonicSolver(sigma=sigma, k_neighbors=None, solver_type="cholesky", epsilon_reg=1e-10)

        t_w0 = time.perf_counter()
        W = solver.build_weight_matrix(X)
        t_w1 = time.perf_counter()

        degrees = np.sum(W, axis=1)
        deg_min = float(np.min(degrees))
        deg_mean = float(np.mean(degrees))
        deg_max = float(np.max(degrees))
        print(
            f"  d_med = {d_med:.4f} | sigma = {sigma:.4f} ({SIGMA_FACTOR_MNIST:.2f} * d_med) "
            f"| W built in {t_w1 - t_w0:.2f}s"
        )
        print(
            f"  Graph degrees: min={deg_min:.2e}, mean={deg_mean:.3f}, max={deg_max:.3f}"
        )
        assert deg_min > 1e-10, f"Pathological underflow detected in W (min degree={deg_min})"

        sc_curve_store: dict[str, list[float]] = {
            "l": [],
            "acc_t_m": [], "acc_t_s": [],
            "bal_t_m": [], "bal_t_s": [],
            "acc_c_m": [], "acc_c_s": [],
            "bal_c_m": [], "bal_c_s": [],
            "acc_1_m": [], "acc_1_s": [],
            "bal_1_m": [], "bal_1_s": [],
        }

        for l_val in tqdm(l_grid, desc=f"Phase 5 | {sc_name}", leave=False):
            u_val = n_total - l_val

            acc_t_list, bal_t_list, f1_t_list = [], [], []
            acc_c_list, bal_c_list, f1_c_list = [], [], []
            acc_1_list, bal_1_list, f1_1_list = [], [], []
            row_err_list, solve_time_list = [], []

            if l_val == diag_l:
                true_props = np.zeros((n_trials, 10), dtype=np.float64)
                laplace_priors = np.zeros((n_trials, 10), dtype=np.float64)
                harm_mass_props = np.zeros((n_trials, 10), dtype=np.float64)
                pred_props_t = np.zeros((n_trials, 10), dtype=np.float64)
                pred_props_c = np.zeros((n_trials, 10), dtype=np.float64)
                cm_sum_thresh = np.zeros((10, 10), dtype=np.int64)
                cm_sum_cmn = np.zeros((10, 10), dtype=np.int64)

            for trial in range(n_trials):
                seed = 42 + trial * 1000 + l_val
                L_idx, U_idx = sample_multiclass_split(y, l=l_val, mode=split_mode, seed=seed)
                y_L = y[L_idx]
                y_U = y[U_idx]

                F_L = np.zeros((l_val, 10), dtype=np.float64)
                F_L[np.arange(l_val), y_L] = 1.0

                t_s0 = time.perf_counter()
                F_U = solver.solve_harmonic(W, L_idx, U_idx, F_L)
                t_s1 = time.perf_counter()
                solve_time_list.append(t_s1 - t_s0)

                # Verify Proposition 2: row-wise probability conservation
                prob_check = HarmonicSolver.verify_harmonic_probabilities(F_U)
                assert prob_check["is_valid"], f"Proposition 2 check failed: {prob_check}"
                row_err_list.append(prob_check["max_row_sum_error"])

                # Rule 1: Threshold ("fifty-fifty" / argmax)
                pred_t = solver.predict_thresh(F_U, classes=CLASSES_10)
                acc_t_list.append(float(accuracy_score(y_U, pred_t)))
                bal_t_list.append(float(balanced_accuracy_score(y_U, pred_t)))
                f1_t_list.append(float(f1_score(y_U, pred_t, average="macro", zero_division=0)))

                # Rule 2: Class Mass Normalization (CMN)
                pred_c = solver.predict_cmn(F_U, y_L, classes=CLASSES_10)
                acc_c_list.append(float(accuracy_score(y_U, pred_c)))
                bal_c_list.append(float(balanced_accuracy_score(y_U, pred_c)))
                f1_c_list.append(float(f1_score(y_U, pred_c, average="macro", zero_division=0)))

                # Baseline: 1-NN supervised
                knn = KNeighborsClassifier(n_neighbors=1, metric="euclidean")
                knn.fit(X[L_idx], y_L)
                pred_1 = knn.predict(X[U_idx])
                acc_1_list.append(float(accuracy_score(y_U, pred_1)))
                bal_1_list.append(float(balanced_accuracy_score(y_U, pred_1)))
                f1_1_list.append(float(f1_score(y_U, pred_1, average="macro", zero_division=0)))

                if l_val == diag_l:
                    q_vec = HarmonicSolver.estimate_priors(y_L, 10, classes=CLASSES_10)
                    laplace_priors[trial] = q_vec
                    harm_mass_props[trial] = np.sum(F_U, axis=0) / float(u_val)
                    for c_digit in range(10):
                        true_props[trial, c_digit] = float(np.mean(y_U == c_digit))
                        pred_props_t[trial, c_digit] = float(np.mean(pred_t == c_digit))
                        pred_props_c[trial, c_digit] = float(np.mean(pred_c == c_digit))

                    cm_sum_thresh += confusion_matrix(y_U, pred_t, labels=CLASSES_10)
                    cm_sum_cmn += confusion_matrix(y_U, pred_c, labels=CLASSES_10)

            row = {
                "scenario": sc_name,
                "l": l_val,
                "u": u_val,
                "acc_thresh_mean": float(np.mean(acc_t_list)),
                "acc_thresh_std": float(np.std(acc_t_list)),
                "bal_acc_thresh_mean": float(np.mean(bal_t_list)),
                "bal_acc_thresh_std": float(np.std(bal_t_list)),
                "macro_f1_thresh_mean": float(np.mean(f1_t_list)),
                "acc_cmn_mean": float(np.mean(acc_c_list)),
                "acc_cmn_std": float(np.std(acc_c_list)),
                "bal_acc_cmn_mean": float(np.mean(bal_c_list)),
                "bal_acc_cmn_std": float(np.std(bal_c_list)),
                "macro_f1_cmn_mean": float(np.mean(f1_c_list)),
                "acc_1nn_mean": float(np.mean(acc_1_list)),
                "acc_1nn_std": float(np.std(acc_1_list)),
                "bal_acc_1nn_mean": float(np.mean(bal_1_list)),
                "bal_acc_1nn_std": float(np.std(bal_1_list)),
                "macro_f1_1nn_mean": float(np.mean(f1_1_list)),
                "delta_acc_cmn": float(np.mean(acc_c_list) - np.mean(acc_t_list)),
                "delta_bal_acc_cmn": float(np.mean(bal_c_list) - np.mean(bal_t_list)),
                "max_row_sum_err": float(np.max(row_err_list)),
                "mean_solve_time_sec": float(np.mean(solve_time_list)),
            }
            curves_rows.append(row)

            sc_curve_store["l"].append(l_val)
            sc_curve_store["acc_t_m"].append(row["acc_thresh_mean"] * 100.0)
            sc_curve_store["acc_t_s"].append(row["acc_thresh_std"] * 100.0)
            sc_curve_store["bal_t_m"].append(row["bal_acc_thresh_mean"] * 100.0)
            sc_curve_store["bal_t_s"].append(row["bal_acc_thresh_std"] * 100.0)
            sc_curve_store["acc_c_m"].append(row["acc_cmn_mean"] * 100.0)
            sc_curve_store["acc_c_s"].append(row["acc_cmn_std"] * 100.0)
            sc_curve_store["bal_c_m"].append(row["bal_acc_cmn_mean"] * 100.0)
            sc_curve_store["bal_c_s"].append(row["bal_acc_cmn_std"] * 100.0)
            sc_curve_store["acc_1_m"].append(row["acc_1nn_mean"] * 100.0)
            sc_curve_store["acc_1_s"].append(row["acc_1nn_std"] * 100.0)
            sc_curve_store["bal_1_m"].append(row["bal_acc_1nn_mean"] * 100.0)
            sc_curve_store["bal_1_s"].append(row["bal_acc_1nn_std"] * 100.0)

            print(
                f"  l={l_val:3d} | Thresh: Acc={row['acc_thresh_mean']*100:5.2f}%, Bal={row['bal_acc_thresh_mean']*100:5.2f}% "
                f"| CMN: Acc={row['acc_cmn_mean']*100:5.2f}%, Bal={row['bal_acc_cmn_mean']*100:5.2f}% "
                f"| 1-NN: Acc={row['acc_1nn_mean']*100:5.2f}% "
                f"| Prop2 err={row['max_row_sum_err']:.1e} | Solve={row['mean_solve_time_sec']*1e3:.1f}ms"
            )

            if l_val == diag_l:
                cm_norm_t = cm_sum_thresh / np.maximum(cm_sum_thresh.sum(axis=1, keepdims=True), 1)
                cm_norm_c = cm_sum_cmn / np.maximum(cm_sum_cmn.sum(axis=1, keepdims=True), 1)

                true_p_mean = np.mean(true_props, axis=0)
                q_mean = np.mean(laplace_priors, axis=0)
                mass_mean = np.mean(harm_mass_props, axis=0)
                pred_t_mean = np.mean(pred_props_t, axis=0)
                pred_c_mean = np.mean(pred_props_c, axis=0)
                recall_t = np.diag(cm_norm_t)
                recall_c = np.diag(cm_norm_c)

                for c_digit in range(10):
                    mass_diag_rows.append({
                        "scenario": sc_name,
                        "digit": c_digit,
                        "true_prop": float(true_p_mean[c_digit]),
                        "laplace_prior": float(q_mean[c_digit]),
                        "harmonic_mass_prop": float(mass_mean[c_digit]),
                        "pred_prop_thresh": float(pred_t_mean[c_digit]),
                        "pred_prop_cmn": float(pred_c_mean[c_digit]),
                        "recall_thresh": float(recall_t[c_digit]),
                        "recall_cmn": float(recall_c[c_digit]),
                    })

                plot_diag[sc_name] = {
                    "title": sc_title,
                    "true_prop": true_p_mean,
                    "laplace_prior": q_mean,
                    "harmonic_mass_prop": mass_mean,
                    "pred_prop_thresh": pred_t_mean,
                    "pred_prop_cmn": pred_c_mean,
                    "recall_thresh": recall_t,
                    "recall_cmn": recall_c,
                }
                plot_cms[sc_name] = {
                    "title": sc_title,
                    "cm_thresh": cm_norm_t,
                    "cm_cmn": cm_norm_c,
                }
                cm_export["scenarios"][sc_name] = {
                    "cm_thresh_normalized": cm_norm_t.tolist(),
                    "cm_cmn_normalized": cm_norm_c.tolist(),
                    "cm_thresh_counts": cm_sum_thresh.tolist(),
                    "cm_cmn_counts": cm_sum_cmn.tolist(),
                }

        plot_curves[sc_name] = {"title": sc_title, **sc_curve_store}

    curves_csv = metrics_dir / "phase5_multiclass_curves.csv"
    diag_csv = metrics_dir / "phase5_class_mass_diagnostics.csv"
    cm_json = metrics_dir / "phase5_confusion_matrices.json"
    _save_csv(curves_csv, curves_rows)
    _save_csv(diag_csv, mass_diag_rows)
    with open(cm_json, "w", encoding="utf-8") as f:
        json.dump(cm_export, f, indent=2)

    plot_cache = {
        "diag_l": diag_l,
        "plot_curves": plot_curves,
        "plot_diag": {
            k: {dk: (dv.tolist() if isinstance(dv, np.ndarray) else dv) for dk, dv in v.items()}
            for k, v in plot_diag.items()
        },
        "plot_cms": {
            k: {dk: (dv.tolist() if isinstance(dv, np.ndarray) else dv) for dk, dv in v.items()}
            for k, v in plot_cms.items()
        },
    }
    with open(metrics_dir / "phase5_plot_cache.json", "w", encoding="utf-8") as f:
        json.dump(plot_cache, f)

    print(f"\n[OK] Saved {curves_csv}")
    print(f"[OK] Saved {diag_csv}")
    print(f"[OK] Saved {cm_json}")


@cached_step("Phase 5b (Plot Figures)")
def _plot_phase5_figures(metrics_dir: Path, figures_dir: Path) -> None:
    with open(metrics_dir / "phase5_plot_cache.json", "r", encoding="utf-8") as f:
        cache = json.load(f)
    diag_l = cache["diag_l"]
    plot_curves = cache["plot_curves"]
    plot_diag = {
        k: {dk: (np.array(dv) if isinstance(dv, list) else dv) for dk, dv in v.items()}
        for k, v in cache["plot_diag"].items()
    }
    plot_cms = {
        k: {dk: (np.array(dv) if isinstance(dv, list) else dv) for dk, dv in v.items()}
        for k, v in cache["plot_cms"].items()
    }

    # =========================================================================
    # FIGURE 1: 2x2 Multiclass Learning Curves (Global & Balanced Accuracy)
    # =========================================================================
    print("\n[Figure 1/3] Generating phase5_multiclass_learning_curves.{png,pdf}...")
    fig1, axes1 = plt.subplots(2, 2, figsize=(15.0, 10.0))
    sc_order = [sc["name"] for sc in SCENARIOS]

    for col_idx, sc_name in enumerate(sc_order):
        pc = plot_curves[sc_name]
        ls = np.array(pc["l"])

        # Row 0: Global Accuracy
        ax_g = axes1[0, col_idx]
        for key_m, key_s, lbl, fmt, col in [
            ("acc_c_m", "acc_c_s", "Harmonic CMN", "o-", "darkblue"),
            ("acc_t_m", "acc_t_s", "Harmonic Thresh (Standard)", "s--", "crimson"),
            ("acc_1_m", "acc_1_s", "Supervised 1-NN", "^:", "darkgreen"),
        ]:
            m_arr = np.array(pc[key_m])
            s_arr = np.array(pc[key_s])
            ax_g.plot(ls, m_arr, fmt, color=col, linewidth=2.1, label=lbl)
            ax_g.fill_between(ls, m_arr - s_arr, m_arr + s_arr, color=col, alpha=0.14)

        ax_g.set_xscale("log", base=2)
        ax_g.set_xticks(ls)
        ax_g.set_xticklabels([str(x) for x in ls])
        ax_g.set_ylim(0.0, 100.0)
        ax_g.set_title(f"{pc['title']}\nGlobal Accuracy on $U$", fontsize=11.5, fontweight="bold")
        ax_g.set_xlabel("Number of Labeled Points $l$ (log scale)", fontsize=10)
        if col_idx == 0:
            ax_g.set_ylabel("Global Accuracy (%)", fontsize=10)
        ax_g.legend(loc="upper left", fontsize=8.8)
        ax_g.grid(True, alpha=0.3)

        # Row 1: Balanced Accuracy
        ax_b = axes1[1, col_idx]
        for key_m, key_s, lbl, fmt, col in [
            ("bal_c_m", "bal_c_s", "Harmonic CMN", "o-", "darkblue"),
            ("bal_t_m", "bal_t_s", "Harmonic Thresh (Standard)", "s--", "crimson"),
            ("bal_1_m", "bal_1_s", "Supervised 1-NN", "^:", "darkgreen"),
        ]:
            m_arr = np.array(pc[key_m])
            s_arr = np.array(pc[key_s])
            ax_b.plot(ls, m_arr, fmt, color=col, linewidth=2.1, label=lbl)
            ax_b.fill_between(ls, m_arr - s_arr, m_arr + s_arr, color=col, alpha=0.14)

        ax_b.set_xscale("log", base=2)
        ax_b.set_xticks(ls)
        ax_b.set_xticklabels([str(x) for x in ls])
        ax_b.set_ylim(0.0, 100.0)
        ax_b.set_title(f"{pc['title']}\nBalanced Accuracy (Macro-Recall) on $U$", fontsize=11.5, fontweight="bold")
        ax_b.set_xlabel("Number of Labeled Points $l$ (log scale)", fontsize=10)
        if col_idx == 0:
            ax_b.set_ylabel("Balanced Accuracy (%)", fontsize=10)
        ax_b.legend(loc="upper left", fontsize=8.8)
        ax_b.grid(True, alpha=0.3)

    plt.tight_layout()
    fig1.savefig(figures_dir / "phase5_multiclass_learning_curves.png", dpi=300, bbox_inches="tight")
    fig1.savefig(figures_dir / "phase5_multiclass_learning_curves.pdf", bbox_inches="tight")
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: 2x2 Class Mass Diagnostics & Per-Digit Recall at l = 40
    # =========================================================================
    print("[Figure 2/3] Generating phase5_class_mass_diagnostics.{png,pdf}...")
    fig2, axes2 = plt.subplots(2, 2, figsize=(16.0, 10.0))
    x_digits = np.arange(10)

    for col_idx, sc_name in enumerate(sc_order):
        pd = plot_diag[sc_name]

        # Row 0: Class proportions vs Harmonic Mass vs Predicted proportions
        ax_top = axes2[0, col_idx]
        w_bar = 0.20
        ax_top.bar(x_digits - 1.5 * w_bar, pd["true_prop"] * 100, width=w_bar, color="dimgray", label="True Prop. $\\pi_c$")
        ax_top.bar(x_digits - 0.5 * w_bar, pd["harmonic_mass_prop"] * 100, width=w_bar, color="goldenrod", label="Harmonic Mass $M_c / u$")
        ax_top.bar(x_digits + 0.5 * w_bar, pd["pred_prop_thresh"] * 100, width=w_bar, color="crimson", label="Predicted Thresh")
        ax_top.bar(x_digits + 1.5 * w_bar, pd["pred_prop_cmn"] * 100, width=w_bar, color="darkblue", label="Predicted CMN")

        ax_top.set_xticks(x_digits)
        ax_top.set_xticklabels([str(d) for d in x_digits])
        ax_top.set_xlabel("Digit Class $c$", fontsize=10)
        if col_idx == 0:
            ax_top.set_ylabel("Class Share in $U$ (%)", fontsize=10)
        ax_top.set_title(f"{pd['title']} ($l={diag_l}$)\nClass Mass vs Predicted Distribution", fontsize=11.2, fontweight="bold")
        ax_top.legend(loc="upper right", fontsize=8.2, ncol=2)
        ax_top.grid(True, axis="y", alpha=0.3)

        # Row 1: Per-digit Recall (Thresh vs CMN)
        ax_bot = axes2[1, col_idx]
        w_rec = 0.36
        ax_bot.bar(x_digits - 0.5 * w_rec, pd["recall_thresh"] * 100, width=w_rec, color="crimson", alpha=0.88, label="Recall Thresh")
        ax_bot.bar(x_digits + 0.5 * w_rec, pd["recall_cmn"] * 100, width=w_rec, color="darkblue", alpha=0.88, label="Recall CMN")

        ax_bot.set_xticks(x_digits)
        ax_bot.set_xticklabels([str(d) for d in x_digits])
        ax_bot.set_ylim(0.0, 108.0)
        ax_bot.set_xlabel("Digit Class $c$", fontsize=10)
        if col_idx == 0:
            ax_bot.set_ylabel("Per-Digit Recall (%)", fontsize=10)
        ax_bot.set_title(f"{pd['title']} ($l={diag_l}$)\nPer-Digit Recall: Thresh vs CMN", fontsize=11.2, fontweight="bold")
        ax_bot.legend(loc="lower right", fontsize=9.0)
        ax_bot.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    fig2.savefig(figures_dir / "phase5_class_mass_diagnostics.png", dpi=300, bbox_inches="tight")
    fig2.savefig(figures_dir / "phase5_class_mass_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig2)

    # =========================================================================
    # FIGURE 3: 2x2 Row-Normalized 10x10 Confusion Matrices at l = 40
    # =========================================================================
    print("[Figure 3/3] Generating phase5_confusion_matrices.{png,pdf}...")
    fig3, axes3 = plt.subplots(2, 2, figsize=(15.0, 13.0))

    for row_idx, sc_name in enumerate(sc_order):
        cm_dict = plot_cms[sc_name]
        for col_idx, (rule_key, rule_label) in enumerate([("cm_thresh", "Standard Thresh"), ("cm_cmn", "CMN")]):
            ax = axes3[row_idx, col_idx]
            cm_pct = cm_dict[rule_key] * 100.0
            im = ax.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=100.0)

            for i in range(10):
                for j in range(10):
                    val = cm_pct[i, j]
                    if val >= 0.5 or i == j:
                        txt_color = "white" if val > 55.0 else "black"
                        ax.text(
                            j, i, f"{val:.0f}",
                            ha="center", va="center",
                            color=txt_color, fontsize=7.5, fontweight="bold" if i == j else "normal",
                        )

            ax.set_xticks(x_digits)
            ax.set_yticks(x_digits)
            ax.set_xlabel("Predicted Digit", fontsize=10)
            if col_idx == 0:
                ax.set_ylabel("True Digit", fontsize=10)
            ax.set_title(
                f"{cm_dict['title']} ($l={diag_l}$)\n{rule_label} — Row-Normalized Confusion (%)",
                fontsize=11, fontweight="bold",
            )
            fig3.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig3.savefig(figures_dir / "phase5_confusion_matrices.png", dpi=300, bbox_inches="tight")
    fig3.savefig(figures_dir / "phase5_confusion_matrices.pdf", bbox_inches="tight")
    plt.close(fig3)

    print("\n" + "=" * 90)
    print("PHASE 5 COMPLETE.")
    print("=" * 90)


def run_phase5_multiclass_mnist() -> None:
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    _compute_phase5_multiclass(metrics_dir)
    _plot_phase5_figures(metrics_dir, figures_dir)


if __name__ == "__main__":
    run_phase5_multiclass_mnist()
