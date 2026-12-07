"""
Phase 8: MNIST_bin (l, u) Sensitivity with Sigma Optimization (Isotropic & Anisotropic) vs 1-NN.

Compares three methods across labeled sizes l in [2, 6, 10, 20, 40, 80] and fixed
unlabeled pool sizes u in [100, 300, 1000] (5 nested stratified trials):
  1. Harmonic CMN + 1D Isotropic sigma optimization (PageRank-smoothed entropy, eps=0.01)
  2. Harmonic CMN + 784D Anisotropic sigma_d optimization (Adjoint GD, eps=0.01)
  3. Supervised 1-NN baseline (Euclidean L2)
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
from sklearn.neighbors import KNeighborsClassifier
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import generate_nested_splits, load_dataset
from src.experiment_utils import cached_step, write_csv
from src.harmonic_solver import HarmonicSolver

L_GRID = [2, 4, 8, 16, 32, 64]
U_GRID = [128, 256, 512, 1024, 2048]


@cached_step("Phase 8a (Compute MNIST_bin (l, u) Sigma-Opt Grid)")
def _compute_phase8_grid(metrics_dir: Path, n_trials: int = 3, seed: int = 42) -> list[dict[str, Any]]:
    print("=" * 90)
    print("PHASE 8: MNIST_bin (l, u) Grid — Isotropic vs Anisotropic Sigma-Opt vs 1-NN")
    print("=" * 90)

    n_pool = 2200
    X_pool, y_pool, d_med = load_dataset("mnist", n_samples=n_pool, seed=seed)
    sigma_init = 0.50 * d_med
    sigma_bounds = (0.05 * d_med, 50.0 * d_med)
    print(f"  Loaded MNIST_bin pool: n={n_pool}, d_med={d_med:.4f}, sigma_init={sigma_init:.4f}")

    trials_splits = generate_nested_splits(y_pool, L_GRID, U_GRID, n_trials=n_trials, seed=seed)
    solver = HarmonicSolver(sigma=sigma_init, epsilon_reg=1e-10)
    W_pool_fix = solver.build_weight_matrix(X_pool)
    rows: list[dict[str, Any]] = []

    total_cells = len(U_GRID) * len(L_GRID)
    with tqdm(total=total_cells, desc="Phase 8 | MNIST_bin (l, u)") as pbar:
        for u_val in U_GRID:
            for l_val in L_GRID:
                fix_accs, iso_accs, aniso_accs, knn_accs = [], [], [], []
                iso_sigs, aniso_med_sigs = [], []

                for t in range(n_trials):
                    L_sub, U_sub = trials_splits[t][(l_val, u_val)]
                    sub_nodes = np.concatenate([L_sub, U_sub])
                    X_sub = X_pool[sub_nodes]
                    y_sub = y_pool[sub_nodes]

                    y_labeled = np.full(l_val + u_val, -1, dtype=int)
                    y_labeled[:l_val] = y_sub[:l_val]
                    y_L = y_sub[:l_val]
                    y_U = y_sub[l_val:]

                    # 0) Fixed sigma (No opt)
                    F_L = np.zeros((l_val, 2), dtype=np.float64)
                    F_L[y_L == 0, 0] = 1.0
                    F_L[y_L == 1, 1] = 1.0
                    W_sub_fix = W_pool_fix[np.ix_(sub_nodes, sub_nodes)]
                    F_U_fix = solver.solve_harmonic(W_sub_fix, np.arange(l_val), np.arange(l_val, l_val + u_val), F_L)
                    pred_fix = solver.predict_cmn(F_U_fix, y_L, classes=np.array([0, 1]))
                    fix_accs.append(float(accuracy_score(y_U, pred_fix)))

                    # 1) 1D Isotropic sigma optimization
                    opt_iso = solver.optimize_sigma_entropy(
                        X_sub,
                        y_labeled,
                        sigma_init=sigma_init,
                        eps=0.01,
                        method="adjoint",
                        anisotropic=False,
                        max_iter=15,
                        ftol=1e-7,
                        gtol=1e-6,
                        sigma_bounds=sigma_bounds,
                    )
                    pred_iso = (opt_iso["f_tilde"] >= 0.5).astype(int)
                    iso_accs.append(float(accuracy_score(y_U, pred_iso)))
                    iso_sigs.append(float(opt_iso["sigma_opt"]))

                    # 2) 784D Anisotropic sigma_d optimization
                    opt_aniso = solver.optimize_sigma_entropy(
                        X_sub,
                        y_labeled,
                        sigma_init=np.full(X_sub.shape[1], sigma_init, dtype=np.float64),
                        eps=0.01,
                        method="adjoint",
                        anisotropic=True,
                        max_iter=15,
                        ftol=1e-7,
                        gtol=1e-6,
                        sigma_bounds=sigma_bounds,
                    )
                    pred_aniso = (opt_aniso["f_tilde"] >= 0.5).astype(int)
                    aniso_accs.append(float(accuracy_score(y_U, pred_aniso)))
                    aniso_med_sigs.append(float(np.median(opt_aniso["sigma_opt"])))

                    # 3) Supervised 1-NN baseline
                    knn = KNeighborsClassifier(n_neighbors=1, metric="euclidean")
                    knn.fit(X_pool[L_sub], y_pool[L_sub])
                    knn_accs.append(float(accuracy_score(y_U, knn.predict(X_pool[U_sub]))))

                rows.append({
                    "l": l_val,
                    "u": u_val,
                    "fix_acc_mean": float(np.mean(fix_accs)),
                    "fix_acc_std": float(np.std(fix_accs)),
                    "iso_acc_mean": float(np.mean(iso_accs)),
                    "iso_acc_std": float(np.std(iso_accs)),
                    "iso_sigma_mean": float(np.mean(iso_sigs)),
                    "aniso_acc_mean": float(np.mean(aniso_accs)),
                    "aniso_acc_std": float(np.std(aniso_accs)),
                    "aniso_sigma_med_mean": float(np.mean(aniso_med_sigs)),
                    "knn1_acc_mean": float(np.mean(knn_accs)),
                    "knn1_acc_std": float(np.std(knn_accs)),
                })
                pbar.update(1)

            sub_u = [r for r in rows if r["u"] == u_val]
            r_lo, r_hi = sub_u[0], sub_u[-1]
            print(
                f"  u={u_val:4d} | l={r_lo['l']:2d}: Iso {r_lo['iso_acc_mean']*100:5.1f}%, "
                f"Aniso {r_lo['aniso_acc_mean']*100:5.1f}%, 1-NN {r_lo['knn1_acc_mean']*100:5.1f}% "
                f"| l={r_hi['l']:2d}: Iso {r_hi['iso_acc_mean']*100:5.1f}%, "
                f"Aniso {r_hi['aniso_acc_mean']*100:5.1f}%, 1-NN {r_hi['knn1_acc_mean']*100:5.1f}%"
            )

    csv_path = metrics_dir / "phase8_mnist_lu_sigma_opt.csv"
    write_csv(csv_path, list(rows[0].keys()), rows)
    print(f"\n[OK] Saved {csv_path}")
    return rows


@cached_step("Phase 8b (Plot MNIST_bin (l, u) Sigma-Opt Curves)")
def _plot_phase8_curves(metrics_dir: Path, figures_dir: Path) -> None:
    print("\n[Figure] Generating phase8_mnist_lu_sigma_opt.{png,pdf}...")
    with open(metrics_dir / "phase8_mnist_lu_sigma_opt.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    panels = [
        ("Harmonic + 1D Isotropic $\\sigma$-opt", "iso_acc_mean", "iso_acc_std"),
        ("Harmonic + 784D Anisotropic $\\sigma_d$-opt", "aniso_acc_mean", "aniso_acc_std"),
        ("Supervised 1-NN Baseline", "knn1_acc_mean", "knn1_acc_std"),
    ]
    u_vals = sorted({int(r["u"]) for r in rows})
    shades = plt.get_cmap("Blues")(np.linspace(0.32, 0.95, len(u_vals)))
    markers = ["o", "s", "^", "v", "P", "D"]
    u_styles = [
        (u_v, f"{markers[i % len(markers)]}-", shades[i])
        for i, u_v in enumerate(u_vals)
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), sharey=True, constrained_layout=True)
    for idx, (title, m_key, s_key) in enumerate(panels):
        ax = axes[idx]
        for u_val, fmt, col in u_styles:
            sub = sorted([r for r in rows if int(r["u"]) == u_val], key=lambda r: int(r["l"]))
            ls = np.array([int(r["l"]) for r in sub], dtype=float)
            means = np.array([float(r[m_key]) * 100.0 for r in sub])
            stds = np.array([float(r[s_key]) * 100.0 for r in sub])
            ax.plot(ls, means, fmt, color=col, lw=2.0, ms=5.0, label=f"$u = {u_val}$")
            ax.fill_between(ls, means - stds, means + stds, color=col, alpha=0.11)

        ax.set_xscale("log", base=2)
        ax.set_xticks(L_GRID)
        ax.set_xticklabels([str(v) for v in L_GRID])
        ax.set_ylim(65, 101)
        ax.set_xlabel(r"Labeled points $l$ ($\log_2$ scale)", fontsize=10.5)
        if idx == 0:
            ax.set_ylabel(r"Accuracy on $U$ (%)", fontsize=10.5)
        ax.set_title(title, fontsize=11.0, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_edgecolor("#444444")
            ax.spines[sp].set_linewidth(0.9)
        ax.tick_params(colors="#444444")
        ax.legend(loc="lower right", fontsize=8.8, frameon=True, framealpha=0.92, edgecolor="#cccccc")

    fig.suptitle(
        'MNIST Binary ("1" vs "2"): Accuracy vs. Labeled Count $l$ per Unlabeled Size $u$',
        fontsize=12.5,
        fontweight="bold",
    )
    out_stem = figures_dir / "phase8_mnist_lu_sigma_opt"
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_stem}.png and .pdf")


@cached_step("Phase 8c (Plot Sigma-Opt vs No-Opt Comparison)")
def _plot_phase8_opt_vs_no_opt(metrics_dir: Path, figures_dir: Path) -> None:
    print("\n[Figure 2] Generating phase8_sigma_opt_vs_no_opt.{png,pdf}...")
    with open(metrics_dir / "phase8_mnist_lu_sigma_opt.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    u_max = max(int(r["u"]) for r in rows)
    sub_u = sorted([r for r in rows if int(r["u"]) == u_max], key=lambda r: int(r["l"]))
    ls = [int(r["l"]) for r in sub_u]

    fix_m = np.array([float(r["fix_acc_mean"]) * 100.0 for r in sub_u])
    fix_s = np.array([float(r["fix_acc_std"]) * 100.0 for r in sub_u])
    iso_m = np.array([float(r["iso_acc_mean"]) * 100.0 for r in sub_u])
    iso_s = np.array([float(r["iso_acc_std"]) * 100.0 for r in sub_u])
    aniso_m = np.array([float(r["aniso_acc_mean"]) * 100.0 for r in sub_u])
    aniso_s = np.array([float(r["aniso_acc_std"]) * 100.0 for r in sub_u])
    knn_m = np.array([float(r["knn1_acc_mean"]) * 100.0 for r in sub_u])
    knn_s = np.array([float(r["knn1_acc_std"]) * 100.0 for r in sub_u])

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)

    # Left: full l-curve at u_max
    series = [
        ("Fixed $\\sigma$ (No opt)", fix_m, fix_s, "o--", "#64748b"),
        ("1D Isotropic $\\sigma$-opt", iso_m, iso_s, "s-.", "#3b82f6"),
        ("784D Anisotropic $\\sigma_d$-opt", aniso_m, aniso_s, "D-", "#1e3a8a"),
        ("Supervised 1-NN", knn_m, knn_s, "^:", "#c0392b"),
    ]
    ls_arr = np.array(ls, dtype=float)
    for lbl, m, s, fmt, col in series:
        ax0.plot(ls_arr, m, fmt, color=col, lw=2.0, ms=5.0, label=lbl)
        ax0.fill_between(ls_arr, m - s, m + s, color=col, alpha=0.10)

    ax0.set_xscale("log", base=2)
    ax0.set_xticks(ls)
    ax0.set_xticklabels([str(v) for v in ls])
    ax0.set_ylim(68, 98)
    ax0.set_xlabel(r"Labeled points $l$ (log scale)", fontsize=10.5)
    ax0.set_ylabel(r"Accuracy on $U$ (%)", fontsize=10.5)
    ax0.set_title(f"Sigma-Opt vs. No-Opt at $u = {u_max}$", fontsize=11.0, fontweight="bold")
    ax0.grid(True, alpha=0.28)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.legend(loc="lower right", fontsize=8.8, frameon=True, framealpha=0.9)

    # Right: grouped bar chart at l = 16, 32, 64
    bar_ls = [16, 32, 64]
    bar_idxs = [ls.index(lv) for lv in bar_ls]
    x = np.arange(len(bar_ls))
    width = 0.20
    for j, (lbl, m, s, _, col) in enumerate(series):
        vals = m[bar_idxs]
        errs = s[bar_idxs]
        offset = (j - 1.5) * width
        bars = ax1.bar(x + offset, vals, width, yerr=errs, capsize=3, color=col, alpha=0.88, label=lbl)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"$l = {lv}$" for lv in bar_ls], fontsize=10)
    ax1.set_ylim(82, 97.5)
    ax1.set_ylabel(r"Accuracy on $U$ (%)", fontsize=10.5)
    ax1.set_title(f"Snapshot at Decent Labeled Counts ($u = {u_max}$)", fontsize=11.0, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.28)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True, framealpha=0.9)

    out_stem = figures_dir / "phase8_sigma_opt_vs_no_opt"
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_stem}.png and .pdf")


def run_phase8_mnist_lu_sigma_opt() -> None:
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    _compute_phase8_grid(metrics_dir)
    _plot_phase8_curves(metrics_dir, figures_dir)
    _plot_phase8_opt_vs_no_opt(metrics_dir, figures_dir)


if __name__ == "__main__":
    run_phase8_mnist_lu_sigma_opt()
