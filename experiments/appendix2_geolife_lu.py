"""
Appendix 2: Joint (l, u) Sensitivity Study on Geolife_bin (Replica of Phase 2).

Evaluates CMN Harmonic Function vs 1-NN supervised baseline across the 2D log-spaced
grid l_grid = [2, 6, 10, 20, 40, 80], u_grid = [100, 250, 500, 1000, 2000]
using 10 nested stratified trials (generate_nested_splits) on Geolife_bin (n=2200, m=6).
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
from sklearn.neighbors import KNeighborsClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import compute_median_distance, generate_nested_splits, load_geolife
from src.experiment_utils import cached_step
from src.harmonic_solver import HarmonicSolver


def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


@cached_step(
    outputs=[
        "results/metrics/appendix2_geolife_lu_grid.csv",
        "results/figures/appendix2_geolife_curves_lu.png",
        "results/figures/appendix2_geolife_curves_lu.pdf",
        "results/figures/appendix2_geolife_heatmaps_lu.png",
        "results/figures/appendix2_geolife_heatmaps_lu.pdf",
    ],
    name="Appendix 2 (Geolife (l, u) Sensitivity)",
)
def run_appendix2_geolife_lu() -> list[dict[str, Any]]:
    t_start = time.perf_counter()
    print("=" * 92)
    print("APPENDIX 2: Joint (l, u) Sensitivity Analysis on Geolife_bin (CMN vs 1-NN)")
    print("=" * 92)

    data = load_geolife(task="binary", n_samples=2200, standardize=True, seed=42)
    X_pool = data["X_std"]
    y_pool = data["y"]
    n_pool = len(y_pool)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    fixed_path = metrics_dir / "appendix_geolife_fixed_sigmas.json"
    if fixed_path.exists():
        with open(fixed_path, "r", encoding="utf-8") as f:
            fixed_info = json.load(f)["Geolife_bin"]
        d_med = float(fixed_info["d_med"])
        sigma = float(fixed_info["sigma"])
    else:
        d_med = compute_median_distance(X_pool, max_samples=2200, seed=42)
        sigma = 0.50 * d_med

    print(f"  Pool n={n_pool}, m={X_pool.shape[1]} | d_med={d_med:.4f}, sigma_fix={sigma:.4f}")

    l_grid = [2, 6, 10, 20, 40, 80]
    u_grid = [100, 250, 500, 1000, 2000]
    n_trials = 10

    solver_base = HarmonicSolver(sigma=sigma, k_neighbors=None, solver_type="cholesky")
    print("  Precomputing dense W_pool (2200 x 2200)...")
    W_pool = solver_base.build_weight_matrix(X_pool)

    trials_splits = generate_nested_splits(y_pool, l_grid, u_grid, n_trials=n_trials, seed=42)

    cmn_tensor = np.zeros((len(l_grid), len(u_grid), n_trials), dtype=np.float64)
    knn_tensor = np.zeros((len(l_grid), len(u_grid), n_trials), dtype=np.float64)
    rows: list[dict[str, Any]] = []

    for l_idx, l_val in enumerate(l_grid):
        for u_idx, u_val in enumerate(u_grid):
            for t in range(n_trials):
                L_sub, U_sub = trials_splits[t][(l_val, u_val)]
                sub_nodes = np.concatenate([L_sub, U_sub])
                local_L = np.arange(l_val)
                local_U = np.arange(l_val, l_val + u_val)

                y_L = y_pool[L_sub]
                y_U = y_pool[U_sub]

                W_sub = W_pool[np.ix_(sub_nodes, sub_nodes)]
                F_L = np.column_stack([(y_L == 0).astype(float), (y_L == 1).astype(float)])
                F_U = solver_base.solve_harmonic(W_sub, local_L, local_U, F_L, compute_cond=False)
                pred_cmn = solver_base.predict_cmn(F_U, y_L)
                cmn_tensor[l_idx, u_idx, t] = float(np.mean(pred_cmn == y_U))

                knn = KNeighborsClassifier(n_neighbors=1, metric="euclidean")
                knn.fit(X_pool[L_sub], y_L)
                pred_1nn = knn.predict(X_pool[U_sub])
                knn_tensor[l_idx, u_idx, t] = float(np.mean(pred_1nn == y_U))

            cmn_m = float(np.mean(cmn_tensor[l_idx, u_idx]))
            cmn_s = float(np.std(cmn_tensor[l_idx, u_idx]))
            knn_m = float(np.mean(knn_tensor[l_idx, u_idx]))
            knn_s = float(np.std(knn_tensor[l_idx, u_idx]))
            rows.append({
                "dataset": "Geolife_bin",
                "l": l_val,
                "u": u_val,
                "sigma": round(sigma, 4),
                "acc_cmn_mean": cmn_m,
                "acc_cmn_std": cmn_s,
                "acc_1nn_mean": knn_m,
                "acc_1nn_std": knn_s,
                "delta_cmn_vs_1nn": cmn_m - knn_m,
            })

    csv_path = metrics_dir / "appendix2_geolife_lu_grid.csv"
    _save_csv(csv_path, rows)
    print(f"  Saved {csv_path}")

    # -------------------------------------------------------------------------
    # Figure 1: appendix2_geolife_heatmaps_lu.{png,pdf} (1x2: CMN & Delta vs 1-NN)
    # -------------------------------------------------------------------------
    print("\nGenerating appendix2_geolife_heatmaps_lu.{png,pdf}...")
    cmn_mean_mat = np.mean(cmn_tensor, axis=2) * 100.0
    cmn_std_mat = np.std(cmn_tensor, axis=2) * 100.0
    delta_mean_mat = (np.mean(cmn_tensor - knn_tensor, axis=2)) * 100.0
    delta_std_mat = (np.std(cmn_tensor - knn_tensor, axis=2)) * 100.0

    fig1, (ax_h1, ax_h2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
    im1 = ax_h1.imshow(cmn_mean_mat, cmap="YlGnBu", aspect="auto", vmin=50.0, vmax=100.0)
    for i in range(len(l_grid)):
        for j in range(len(u_grid)):
            val, sd = cmn_mean_mat[i, j], cmn_std_mat[i, j]
            col_txt = "white" if val > 80.0 else "black"
            ax_h1.text(j, i, f"{val:.1f}%\n±{sd:.1f}", ha="center", va="center", color=col_txt, fontsize=8.5, fontweight="bold")
    ax_h1.set_xticks(range(len(u_grid)))
    ax_h1.set_xticklabels([str(u) for u in u_grid])
    ax_h1.set_yticks(range(len(l_grid)))
    ax_h1.set_yticklabels([str(l) for l in l_grid])
    ax_h1.set_xlabel("Unlabeled Size $u$", fontsize=10.5)
    ax_h1.set_ylabel("Labeled Size $l$", fontsize=10.5)
    ax_h1.set_title(r"$\mathrm{Geolife\_bin}$: Harmonic CMN Accuracy (%)", fontsize=11.5, fontweight="bold")
    fig1.colorbar(im1, ax=ax_h1, fraction=0.046, pad=0.04)

    vlim = max(5.0, float(np.max(np.abs(delta_mean_mat))))
    im2 = ax_h2.imshow(delta_mean_mat, cmap="RdBu", aspect="auto", vmin=-vlim, vmax=vlim)
    for i in range(len(l_grid)):
        for j in range(len(u_grid)):
            val, sd = delta_mean_mat[i, j], delta_std_mat[i, j]
            col_txt = "white" if abs(val) > 0.65 * vlim else "black"
            ax_h2.text(j, i, f"{val:+.1f}%\n±{sd:.1f}", ha="center", va="center", color=col_txt, fontsize=8.5, fontweight="bold")
    ax_h2.set_xticks(range(len(u_grid)))
    ax_h2.set_xticklabels([str(u) for u in u_grid])
    ax_h2.set_yticks(range(len(l_grid)))
    ax_h2.set_yticklabels([str(l) for l in l_grid])
    ax_h2.set_xlabel("Unlabeled Size $u$", fontsize=10.5)
    ax_h2.set_ylabel("Labeled Size $l$", fontsize=10.5)
    ax_h2.set_title(r"Gain $\Delta = \mathrm{CMN} - \mathrm{1\text{-}NN}$ (%)", fontsize=11.5, fontweight="bold")
    fig1.colorbar(im2, ax=ax_h2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig1.savefig(figures_dir / "appendix2_geolife_heatmaps_lu.png", dpi=300, bbox_inches="tight")
    fig1.savefig(figures_dir / "appendix2_geolife_heatmaps_lu.pdf", bbox_inches="tight")
    plt.close(fig1)

    # -------------------------------------------------------------------------
    # Figure 2: appendix2_geolife_curves_lu.{png,pdf} (1x2)
    # -------------------------------------------------------------------------
    print("Generating appendix2_geolife_curves_lu.{png,pdf}...")
    fig2, (ax_l, ax_u) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Acc(l) at u_max = 2000 for CMN vs 1-NN
    u_last = len(u_grid) - 1
    cmn_l_m = np.mean(cmn_tensor[:, u_last, :], axis=1) * 100.0
    cmn_l_s = np.std(cmn_tensor[:, u_last, :], axis=1) * 100.0
    knn_l_m = np.mean(knn_tensor[:, u_last, :], axis=1) * 100.0
    knn_l_s = np.std(knn_tensor[:, u_last, :], axis=1) * 100.0

    ax_l.plot(l_grid, cmn_l_m, "o-", color="#1f77b4", linewidth=2.2, label="Harmonic CMN")
    ax_l.fill_between(l_grid, cmn_l_m - cmn_l_s, cmn_l_m + cmn_l_s, color="#1f77b4", alpha=0.16)
    ax_l.plot(l_grid, knn_l_m, "s--", color="#d62728", linewidth=2.0, label="1-NN (Supervised)")
    ax_l.fill_between(l_grid, knn_l_m - knn_l_s, knn_l_m + knn_l_s, color="#d62728", alpha=0.14)
    ax_l.set_xscale("log", base=2)
    ax_l.set_xticks(l_grid)
    ax_l.set_xticklabels([str(lv) for lv in l_grid])
    ax_l.set_xlabel("Labeled Size $l$ (log scale)", fontsize=10.5)
    ax_l.set_ylabel("Accuracy on $U$ (%)", fontsize=10.5)
    ax_l.set_title(f"Learning Curves vs $l$ ($u={u_grid[u_last]}$)", fontsize=11.5, fontweight="bold")
    ax_l.legend(loc="lower right", fontsize=9.5)
    ax_l.grid(True, alpha=0.3)

    # Right: Acc_CMN(u) for l in {2, 6, 10} with 1-NN dashed references
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]
    for c_idx, l_target in enumerate([2, 6, 10]):
        lp = l_grid.index(l_target)
        cm = np.mean(cmn_tensor[lp, :, :], axis=1) * 100.0
        cs = np.std(cmn_tensor[lp, :, :], axis=1) * 100.0
        km_avg = float(np.mean(knn_tensor[lp, :, :])) * 100.0
        col = colors[c_idx]
        ax_u.plot(u_grid, cm, "o-", color=col, linewidth=2.0, label=f"CMN ($l={l_target}$)")
        ax_u.fill_between(u_grid, cm - cs, cm + cs, color=col, alpha=0.13)
        ax_u.axhline(km_avg, color=col, linestyle="--", alpha=0.75, label=f"1-NN ($l={l_target}$, avg={km_avg:.1f}%)")
    ax_u.set_xlabel("Unlabeled Pool Size $u$", fontsize=10.5)
    ax_u.set_ylabel("Accuracy on $U$ (%)", fontsize=10.5)
    ax_u.set_title("Sensitivity to Unlabeled Pool $u$", fontsize=11.5, fontweight="bold")
    ax_u.legend(loc="lower right", fontsize=8.5)
    ax_u.grid(True, alpha=0.3)

    plt.tight_layout()
    fig2.savefig(figures_dir / "appendix2_geolife_curves_lu.png", dpi=300, bbox_inches="tight")
    fig2.savefig(figures_dir / "appendix2_geolife_curves_lu.pdf", bbox_inches="tight")
    plt.close(fig2)

    print(f"\n[OK] Appendix 2 completed in {time.perf_counter() - t_start:.2f}s.")
    return rows


if __name__ == "__main__":
    run_appendix2_geolife_lu()
