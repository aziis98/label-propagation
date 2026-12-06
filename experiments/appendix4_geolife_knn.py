"""
Appendix 4: Sparse Symmetrized k-NN Graph vs Dense RBF on Geolife_bin (Replica of Phase 4).

Dataset: Geolife_bin (n=2200, m=6, X_std), sigma_fix from App. 1, knn_symmetrization='union'.
- App. 4A: Scan k in [2, 3, 5, 8, 10, 15, 25, 50, 100] + dense at l=10 (10 paired trials).
- App. 4B: Learning curves over l in [2, 6, 10, 20, 40, 80] comparing k=10 (and best-k) vs Dense RBF.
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
from matplotlib.collections import LineCollection
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import scipy.linalg
from sklearn.metrics import accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import compute_median_distance, load_geolife, sample_stratified_split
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


def _nanmean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(finite)), float(np.std(finite))


def _graph_edge_stats(W: np.ndarray) -> tuple[float, float]:
    n = W.shape[0]
    A = (W > 0).astype(np.int64)
    np.fill_diagonal(A, 0)
    avg_deg = float(np.mean(np.sum(A, axis=1)))
    edge_density = float(np.sum(A) / (n * (n - 1)))
    return avg_deg, edge_density


@cached_step("Appendix 4 (Geolife Sparse k-NN)")
def run_appendix4_geolife_knn() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    t_start = time.perf_counter()
    print("=" * 92)
    print("APPENDIX 4: Sparse k-NN Graph vs Dense RBF on Geolife_bin (m=6)")
    print("=" * 92)

    data = load_geolife(task="binary", n_samples=2200, standardize=True, seed=42)
    X = data["X_std"]
    X_raw = data["X_raw"]
    y = data["y"]
    n = len(y)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    fixed_path = metrics_dir / "appendix_geolife_fixed_sigmas.json"
    if fixed_path.exists():
        with open(fixed_path, "r", encoding="utf-8") as f:
            fixed_info = json.load(f)["Geolife_bin"]
        sigma = float(fixed_info["sigma"])
        d_med = float(fixed_info["d_med"])
    else:
        d_med = compute_median_distance(X, max_samples=2200, seed=42)
        sigma = 0.50 * d_med
    print(f"  n={n}, m={X.shape[1]} | d_med={d_med:.4f}, sigma_fix={sigma:.4f}, knn_symmetrization='union'")

    # -------------------------------------------------------------------------
    # App. 4A: k scan at l=10 (10 paired trials)
    # -------------------------------------------------------------------------
    print("\n[App. 4A] Scanning k_neighbors vs Dense RBF at l=10 (10 trials)...")
    k_configs: list[int | None] = [2, 3, 5, 8, 10, 15, 25, 50, 100, None]
    n_trials = 10
    l_4a = 10
    trial_splits_4a = [sample_stratified_split(y, l=l_4a, u=None, seed=42 + t * 1000) for t in range(n_trials)]

    scan_rows: list[dict[str, Any]] = []
    map_panels: dict[str, dict[str, Any]] = {}

    for k_val in k_configs:
        k_label = "dense" if k_val is None else str(k_val)
        solver = HarmonicSolver(
            sigma=sigma,
            k_neighbors=k_val,
            knn_symmetrization="union",
            epsilon_reg=1e-10,
        )
        W = solver.build_weight_matrix(X)
        avg_deg, edge_dens = _graph_edge_stats(W)

        acc_t_list, acc_c_list = [], []
        n_comp_list, n_seedless_list, iso_pct_list = [], [], []

        for t_idx, (L_idx, U_idx) in enumerate(trial_splits_4a):
            y_L = y[L_idx]
            y_U = y[U_idx]
            conn = solver.analyze_connectivity(W, L_idx, U_idx)
            F_L = np.column_stack([(y_L == 0).astype(float), (y_L == 1).astype(float)])
            n_comp_list.append(conn["n_components"])
            n_seedless_list.append(conn["n_seedless_components"])
            iso_pct_list.append(100.0 * conn["n_isolated_unlabeled"] / max(len(U_idx), 1))

            try:
                F_U = solver.solve_harmonic(W, L_idx, U_idx, F_L, compute_cond=False)
                pred_t = solver.predict_thresh(F_U)
                pred_c = solver.predict_cmn(F_U, y_L)
                acc_t = float(accuracy_score(y_U, pred_t))
                acc_c = float(accuracy_score(y_U, pred_c))
                fu_panel: np.ndarray | None = F_U[:, 1].copy()
            except (scipy.linalg.LinAlgError, ValueError):
                acc_t = float("nan")
                acc_c = float("nan")
                fu_panel = None

            acc_t_list.append(acc_t)
            acc_c_list.append(acc_c)

            if t_idx == 0 and k_label in ("2", "10", "50", "dense"):
                map_panels[k_label] = {
                    "W": W if k_val is not None else None,
                    "L_idx": L_idx,
                    "U_idx": U_idx,
                    "f_u": fu_panel,
                    "acc_cmn": acc_c,
                    "n_comp": conn["n_components"],
                    "avg_deg": avg_deg,
                }

        acc_t_m, acc_t_s = _nanmean_std(acc_t_list)
        acc_c_m, acc_c_s = _nanmean_std(acc_c_list)
        row = {
            "dataset": "Geolife_bin",
            "k_label": k_label,
            "k_neighbors": -1 if k_val is None else int(k_val),
            "n": n,
            "l": l_4a,
            "u": n - l_4a,
            "sigma": round(sigma, 6),
            "n_valid_trials": int(np.sum(np.isfinite(acc_c_list))),
            "acc_thresh_mean": acc_t_m,
            "acc_thresh_std": acc_t_s,
            "acc_cmn_mean": acc_c_m,
            "acc_cmn_std": acc_c_s,
            "n_components_mean": float(np.mean(n_comp_list)),
            "n_components_std": float(np.std(n_comp_list)),
            "n_seedless_components_mean": float(np.mean(n_seedless_list)),
            "isolated_unlabeled_pct_mean": float(np.mean(iso_pct_list)),
            "avg_degree_mean": avg_deg,
            "edge_density": edge_dens,
        }
        scan_rows.append(row)
        cmn_str = (
            f"{row['acc_cmn_mean']*100:5.2f}% ± {row['acc_cmn_std']*100:4.2f}%"
            if np.isfinite(row["acc_cmn_mean"])
            else "N/A (singular)"
        )
        thr_str = f"{row['acc_thresh_mean']*100:5.2f}%" if np.isfinite(row["acc_thresh_mean"]) else " N/A "
        print(
            f"  k={k_label:<5} | CMN={cmn_str} | "
            f"Thresh={thr_str} | Comp={row['n_components_mean']:4.1f} | "
            f"IsoU={row['isolated_unlabeled_pct_mean']:5.2f}% | Deg={avg_deg:6.1f}"
        )

    _save_csv(metrics_dir / "appendix4_geolife_knn_scan.csv", scan_rows)

    knn_only_rows = [r for r in scan_rows if r["k_neighbors"] > 0]
    valid_knn_rows = [r for r in knn_only_rows if np.isfinite(r["acc_cmn_mean"])]
    best_knn_row = max(valid_knn_rows or knn_only_rows, key=lambda r: r["acc_cmn_mean"])
    best_k = int(best_knn_row["k_neighbors"])
    print(f"  Best k-NN at l=10: k={best_k} (CMN={best_knn_row['acc_cmn_mean']*100:.2f}%)")

    # -------------------------------------------------------------------------
    # App. 4B: Learning curve over l_grid = [2, 6, 10, 20, 40, 80]
    # -------------------------------------------------------------------------
    print("\n[App. 4B] Learning curves over l_grid = [2, 6, 10, 20, 40, 80]...")
    l_grid_4b = [2, 6, 10, 20, 40, 80]
    eval_configs: list[tuple[str, int | None]] = [("k=10", 10), ("Dense RBF", None)]
    if best_k != 10:
        eval_configs.insert(1, (f"k={best_k} (best)", best_k))

    # Precompute W once per config
    W_cache: dict[str, np.ndarray] = {}
    for label_cfg, k_val in eval_configs:
        s_tmp = HarmonicSolver(sigma=sigma, k_neighbors=k_val, knn_symmetrization="union")
        W_cache[label_cfg] = s_tmp.build_weight_matrix(X)

    l_curve_rows: list[dict[str, Any]] = []
    curve_plot_data: dict[str, dict[str, list[float]]] = {
        lbl: {"cmn_m": [], "cmn_s": [], "th_m": [], "th_s": []} for lbl, _ in eval_configs
    }

    for l_val in l_grid_4b:
        splits_l = [sample_stratified_split(y, l=l_val, u=None, seed=42 + t * 1000) for t in range(n_trials)]
        for label_cfg, k_val in eval_configs:
            s_tmp = HarmonicSolver(sigma=sigma, k_neighbors=k_val, knn_symmetrization="union")
            W_cfg = W_cache[label_cfg]
            acc_t_l, acc_c_l = [], []
            for L_idx, U_idx in splits_l:
                y_L = y[L_idx]
                y_U = y[U_idx]
                F_L = np.column_stack([(y_L == 0).astype(float), (y_L == 1).astype(float)])
                try:
                    F_U = s_tmp.solve_harmonic(W_cfg, L_idx, U_idx, F_L, compute_cond=False)
                    acc_t_l.append(float(accuracy_score(y_U, s_tmp.predict_thresh(F_U))))
                    acc_c_l.append(float(accuracy_score(y_U, s_tmp.predict_cmn(F_U, y_L))))
                except (scipy.linalg.LinAlgError, ValueError):
                    acc_t_l.append(float("nan"))
                    acc_c_l.append(float("nan"))

            acc_t_lm, acc_t_ls = _nanmean_std(acc_t_l)
            acc_c_lm, acc_c_ls = _nanmean_std(acc_c_l)
            row = {
                "dataset": "Geolife_bin",
                "graph_type": label_cfg,
                "k_neighbors": -1 if k_val is None else int(k_val),
                "l": l_val,
                "u": n - l_val,
                "acc_thresh_mean": acc_t_lm,
                "acc_thresh_std": acc_t_ls,
                "acc_cmn_mean": acc_c_lm,
                "acc_cmn_std": acc_c_ls,
            }
            l_curve_rows.append(row)
            curve_plot_data[label_cfg]["cmn_m"].append(row["acc_cmn_mean"] * 100.0)
            curve_plot_data[label_cfg]["cmn_s"].append(row["acc_cmn_std"] * 100.0)
            curve_plot_data[label_cfg]["th_m"].append(row["acc_thresh_mean"] * 100.0)
            curve_plot_data[label_cfg]["th_s"].append(row["acc_thresh_std"] * 100.0)

        msg = " | ".join(
            f"{lbl}: CMN={curve_plot_data[lbl]['cmn_m'][-1]:.2f}%" for lbl, _ in eval_configs
        )
        print(f"  l={l_val:2d} | {msg}")

    _save_csv(metrics_dir / "appendix4_geolife_knn_vs_dense_l_curve.csv", l_curve_rows)

    # -------------------------------------------------------------------------
    # FIGURES
    # -------------------------------------------------------------------------
    print("\nGenerating Appendix 4 figures...")

    # Fig 1: appendix4_geolife_knn_scan.{png,pdf} (1x2)
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))
    ks = [r["k_neighbors"] for r in knn_only_rows]
    cmn_m = np.array([r["acc_cmn_mean"] * 100.0 for r in knn_only_rows])
    cmn_s = np.array([r["acc_cmn_std"] * 100.0 for r in knn_only_rows])
    th_m = np.array([r["acc_thresh_mean"] * 100.0 for r in knn_only_rows])
    th_s = np.array([r["acc_thresh_std"] * 100.0 for r in knn_only_rows])
    dense_row = [r for r in scan_rows if r["k_label"] == "dense"][0]

    ax1.plot(ks, cmn_m, "o-", color="#1f77b4", linewidth=2.2, label="k-NN (CMN)")
    ax1.fill_between(ks, cmn_m - cmn_s, cmn_m + cmn_s, color="#1f77b4", alpha=0.16)
    ax1.plot(ks, th_m, "s--", color="#ff7f0e", linewidth=1.8, label="k-NN (Thresh)")
    ax1.fill_between(ks, th_m - th_s, th_m + th_s, color="#ff7f0e", alpha=0.12)
    ax1.axhline(dense_row["acc_cmn_mean"] * 100.0, color="#d62728", linestyle="-", linewidth=2.0,
                label=f"Dense RBF CMN ({dense_row['acc_cmn_mean']*100:.1f}%)")
    ax1.axhline(dense_row["acc_thresh_mean"] * 100.0, color="#9467bd", linestyle=":", linewidth=1.8,
                label=f"Dense RBF Thresh ({dense_row['acc_thresh_mean']*100:.1f}%)")
    ax1.set_xscale("log")
    ax1.set_xticks(ks)
    ax1.set_xticklabels([str(k) for k in ks])
    ax1.set_xlabel("Number of Neighbors $k$ (log scale)", fontsize=10.5)
    ax1.set_ylabel("Accuracy on $U$ (%)", fontsize=10.5)
    ax1.set_title(r"$\mathrm{Geolife\_bin}$ ($l=10$): Accuracy vs Sparsity $k$", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(True, alpha=0.28)

    n_comps = [r["n_components_mean"] for r in knn_only_rows]
    iso_pcts = [r["isolated_unlabeled_pct_mean"] for r in knn_only_rows]
    ax2.plot(ks, n_comps, "o-", color="#2ca02c", linewidth=2.2, label="Connected Components")
    ax2.set_xscale("log")
    ax2.set_xticks(ks)
    ax2.set_xticklabels([str(k) for k in ks])
    ax2.set_xlabel("Number of Neighbors $k$ (log scale)", fontsize=10.5)
    ax2.set_ylabel("Connected Components", color="#2ca02c", fontsize=10.5)
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax2.grid(True, alpha=0.28)

    ax2_r = ax2.twinx()
    ax2_r.plot(ks, iso_pcts, "d--", color="#d62728", linewidth=2.0, label="Isolated $U$ Nodes (%)")
    ax2_r.set_ylabel("Isolated Unlabeled Nodes (%)", color="#d62728", fontsize=10.5)
    ax2_r.tick_params(axis="y", labelcolor="#d62728")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9)
    ax2.set_title("Graph Fragmentation & Seedless Components vs $k$", fontsize=11.5, fontweight="bold")

    plt.tight_layout()
    fig1.savefig(figures_dir / "appendix4_geolife_knn_scan.png", dpi=300, bbox_inches="tight")
    fig1.savefig(figures_dir / "appendix4_geolife_knn_scan.pdf", bbox_inches="tight")
    plt.close(fig1)

    # Fig 2: appendix4_geolife_graph_map.{png,pdf} (1x4 on real 2D map with inset zoom)
    fig2, axes2 = plt.subplots(1, 4, figsize=(20.5, 5.4), sharex=True, sharey=True)
    x_km = X_raw[:, 0] / 1000.0
    y_km = X_raw[:, 1] / 1000.0
    coords_km = np.column_stack([x_km, y_km])
    # Center zoom box on densest arterial corridor (around median of points)
    zx_c, zy_c = float(np.median(x_km)), float(np.median(y_km))
    zoom_xlim = (zx_c - 1.2, zx_c + 1.2)
    zoom_ylim = (zy_c - 1.2, zy_c + 1.2)

    for ax, (k_key, title_k) in zip(
        axes2, [("2", "$k=2$"), ("10", "$k=10$"), ("50", "$k=50$"), ("dense", "Dense RBF")]
    ):
        mp = map_panels[k_key]
        W_p = mp["W"]
        L_p = mp["L_idx"]
        U_p = mp["U_idx"]
        fu_p = mp["f_u"]

        if W_p is not None:
            ii, jj = np.nonzero(np.triu(W_p > 0, k=1))
            # Limit plotted edges for crisp vector PDF if > 15000 edges
            if len(ii) > 12000:
                rng_e = np.random.default_rng(42)
                sel_e = rng_e.choice(len(ii), size=12000, replace=False)
                ii, jj = ii[sel_e], jj[sel_e]
            segs = np.stack([coords_km[ii], coords_km[jj]], axis=1)
            lc = LineCollection(segs, colors="gray", linewidths=0.35, alpha=0.22, zorder=1)
            ax.add_collection(lc)

        if fu_p is not None:
            sc = ax.scatter(x_km[U_p], y_km[U_p], c=fu_p, cmap="coolwarm", vmin=0.0, vmax=1.0,
                            s=8, alpha=0.80, edgecolors="none", zorder=2)
            acc_txt = f"CMN Acc = {mp['acc_cmn']*100:.2f}%"
        else:
            ax.scatter(x_km[U_p], y_km[U_p], c="lightgray", s=8, alpha=0.80, edgecolors="none", zorder=2)
            acc_txt = r"ZGL undef. ($\Delta_{UU}$ sing.)"
        ax.scatter(x_km[L_p], y_km[L_p], c=y[L_p], cmap="coolwarm", vmin=0.0, vmax=1.0,
                   marker="*", s=140, edgecolors="black", linewidths=0.7, zorder=4)
        ax.set_title(
            f"{title_k} (deg={mp['avg_deg']:.1f}, comp={mp['n_comp']})\n{acc_txt}",
            fontsize=10.5, fontweight="bold",
        )
        ax.set_xlabel("$x_m$ [km]", fontsize=10)
        if k_key == "2":
            ax.set_ylabel("$y_m$ [km]", fontsize=10)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.22)

        # Inset zoom on dense corridor
        axins = inset_axes(ax, width="36%", height="36%", loc="lower right", borderpad=0.7)
        if W_p is not None:
            ii_all, jj_all = np.nonzero(np.triu(W_p > 0, k=1))
            in_z = (
                (x_km[ii_all] >= zoom_xlim[0]) & (x_km[ii_all] <= zoom_xlim[1])
                & (y_km[ii_all] >= zoom_ylim[0]) & (y_km[ii_all] <= zoom_ylim[1])
            )
            segs_z = np.stack([coords_km[ii_all[in_z]], coords_km[jj_all[in_z]]], axis=1)
            if len(segs_z) > 3000:
                segs_z = segs_z[:3000]
            axins.add_collection(LineCollection(segs_z, colors="dimgray", linewidths=0.45, alpha=0.35, zorder=1))
        if fu_p is not None:
            axins.scatter(x_km[U_p], y_km[U_p], c=fu_p, cmap="coolwarm", vmin=0.0, vmax=1.0, s=10, zorder=2)
        else:
            axins.scatter(x_km[U_p], y_km[U_p], c="lightgray", s=10, zorder=2)
        axins.set_xlim(*zoom_xlim)
        axins.set_ylim(*zoom_ylim)
        axins.set_xticks([])
        axins.set_yticks([])

    fig2.colorbar(sc, ax=axes2.ravel().tolist(), fraction=0.015, pad=0.02, label="$f_u(x)$ (Car/Bus Score)")
    fig2.suptitle(
        r"$\mathrm{Geolife\_bin}$ ($l=10$, Trial 0): Symmetrized $k$-NN Graph Topology & Harmonic Potential (with Corridor Zoom)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    fig2.savefig(figures_dir / "appendix4_geolife_graph_map.png", dpi=300, bbox_inches="tight")
    fig2.savefig(figures_dir / "appendix4_geolife_graph_map.pdf", bbox_inches="tight")
    plt.close(fig2)

    # Fig 3: appendix4_geolife_knn_vs_dense_l.{png,pdf}
    fig3, ax3 = plt.subplots(figsize=(8.2, 5.2))
    palette_l = {"k=10": ("#1f77b4", "o-"), f"k={best_k} (best)": ("#2ca02c", "^-."), "Dense RBF": ("#d62728", "s--")}
    for lbl, _ in eval_configs:
        col, fmt = palette_l.get(lbl, ("#9467bd", "d-"))
        m_arr = np.array(curve_plot_data[lbl]["cmn_m"])
        s_arr = np.array(curve_plot_data[lbl]["cmn_s"])
        ax3.plot(l_grid_4b, m_arr, fmt, color=col, linewidth=2.2, label=f"{lbl} (CMN)")
        ax3.fill_between(l_grid_4b, m_arr - s_arr, m_arr + s_arr, color=col, alpha=0.15)
    ax3.set_xscale("log", base=2)
    ax3.set_xticks(l_grid_4b)
    ax3.set_xticklabels([str(lv) for lv in l_grid_4b])
    ax3.set_xlabel("Number of Labeled Points $l$ (log scale)", fontsize=10.5)
    ax3.set_ylabel("CMN Accuracy on $U$ (%)", fontsize=10.5)
    ax3.set_title(r"$\mathrm{Geolife\_bin}$: Sparse $k$-NN vs Dense RBF Across $l$", fontsize=12, fontweight="bold")
    ax3.legend(loc="lower right", fontsize=9.5)
    ax3.grid(True, alpha=0.3)
    plt.tight_layout()
    fig3.savefig(figures_dir / "appendix4_geolife_knn_vs_dense_l.png", dpi=300, bbox_inches="tight")
    fig3.savefig(figures_dir / "appendix4_geolife_knn_vs_dense_l.pdf", bbox_inches="tight")
    plt.close(fig3)

    print(f"\n[OK] Appendix 4 completed in {time.perf_counter() - t_start:.2f}s.")
    return scan_rows, l_curve_rows


if __name__ == "__main__":
    run_appendix4_geolife_knn()
