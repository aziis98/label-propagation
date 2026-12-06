"""
Phase 4: Sparse Symmetrized k-NN Graph on the 3 Toy 2D Datasets.

Applies sparse k-NN Harmonic Energy Minimization exclusively to the three
2D manifold datasets (Two Spirals, Two Moons, Concentric Circles), excluding MNIST,
and directly compares against the dense RBF baseline from Phases 1-2.

Sub-experiments:
- 4A: Scan over neighborhood size k in [2, 3, 5, 8, 10, 15, 25, 50, 100] vs Dense RBF
      with topological connectivity diagnostics (components, seedless components,
      isolated unlabeled percentage, average degree, edge density) over 10 trials.
- 4B: Label efficiency recovery Acc_CMN(l) vs l in [2, 4, 8, 16, 32] at u=500
      (n_pool=600) comparing k-NN (k=10) against Dense RBF.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg
from sklearn.metrics import accuracy_score
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import generate_nested_splits, load_dataset, sample_stratified_split
from src.experiment_utils import cached_step, write_csv
from src.harmonic_solver import HarmonicSolver


FIXED_SIGMA_FACTORS = {
    "spirals": 0.15,
    "moons": 0.25,
    "circles": 0.25,
}

TOY2D_SPECS = [
    {"name": "Two Spirals", "key": "spirals", "n": 400, "l": 6, "factor": FIXED_SIGMA_FACTORS["spirals"]},
    {"name": "Two Moons", "key": "moons", "n": 400, "l": 4, "factor": FIXED_SIGMA_FACTORS["moons"]},
    {"name": "Concentric Circles", "key": "circles", "n": 400, "l": 4, "factor": FIXED_SIGMA_FACTORS["circles"]},
]


def _save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    write_csv(path, list(rows[0].keys()), rows)


def _nanmean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(finite)), float(np.std(finite))


def _load_fixed_sigmas(metrics_dir: Path) -> dict[str, float]:
    """Load exact fixed sigmas from Phase 1 fixed_sigmas.json if available."""
    sig_path = metrics_dir / "fixed_sigmas.json"
    if sig_path.exists():
        with open(sig_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {name: float(info["sigma"]) for name, info in data.items()}
    return {}


def _graph_edge_stats(W: np.ndarray) -> tuple[float, float]:
    """Return (average_degree, edge_density) for symmetric affinity matrix W."""
    n = W.shape[0]
    adj_upper = np.triu(W > 0.0, k=1)
    n_edges = int(np.sum(adj_upper))
    avg_degree = float(2.0 * n_edges / n)
    max_edges = n * (n - 1) / 2.0
    edge_density = float(n_edges / max_edges) if max_edges > 0 else 0.0
    return avg_degree, edge_density


def _draw_graph_edges(ax: plt.Axes, X: np.ndarray, W: np.ndarray, alpha: float = 0.22, lw: float = 0.6) -> None:
    """Efficiently render undirected graph edges using LineCollection."""
    rows, cols = np.where(np.triu(W > 0.0, k=1))
    if len(rows) == 0:
        return
    segments = np.stack([X[rows], X[cols]], axis=1)
    lc = LineCollection(segments, colors="slategray", linewidths=lw, alpha=alpha, zorder=1)
    ax.add_collection(lc)


@cached_step("Phase 4a (k-NN Scan & Figures 1-2)")
def _run_phase4a_knn_scan(metrics_dir: Path, figures_dir: Path) -> None:
    saved_sigmas = _load_fixed_sigmas(metrics_dir)
    n_trials = 10
    k_grid = [2, 3, 5, 8, 10, 15, 25, 50, 100]
    k_configs: list[int | None] = [*k_grid, None]  # None represents dense RBF baseline

    # =========================================================================
    # EXPERIMENT 4A: k-NN Scan vs Dense RBF + Topological Diagnostics
    # =========================================================================
    print("\n[Experiment 4A] Scanning k-NN neighborhood sizes vs Dense RBF (10 trials)...")
    scan_rows: list[dict] = []
    comparison_rows: list[dict] = []
    plot_4a_data: dict[str, dict] = {}
    grid_panel_data: dict[str, dict] = {}

    panel_k_values: list[int | None] = [2, 10, 50, None]

    for spec in TOY2D_SPECS:
        d_name = spec["name"]
        d_key = spec["key"]
        n_samples = spec["n"]
        l_count = spec["l"]
        u_count = n_samples - l_count

        X, y, d_med = load_dataset(d_key, n_samples=n_samples, seed=42)
        sigma = saved_sigmas.get(d_name, spec["factor"] * d_med)
        print(f"\n  --- {d_name} (n={n_samples}, l={l_count}, d_med={d_med:.4f}, sigma={sigma:.4f}) ---")

        # Precompute identical stratified splits across all k values & dense baseline
        trial_splits = [
            sample_stratified_split(y, l=l_count, u=None, seed=42 + trial * 1000)
            for trial in range(n_trials)
        ]

        dataset_scan_rows: list[dict] = []
        grid_panel_data[d_name] = {"X": X, "y": y, "panels": {}}

        for k_val in tqdm(k_configs, desc=f"Phase 4A | {d_name}", leave=False):
            k_label = "dense" if k_val is None else str(k_val)
            solver = HarmonicSolver(
                sigma=sigma,
                k_neighbors=k_val,
                knn_symmetrization="union",
                epsilon_reg=1e-10,
            )
            W = solver.build_weight_matrix(X)
            avg_deg, edge_dens = _graph_edge_stats(W)

            acc_t_list: list[float] = []
            acc_c_list: list[float] = []
            n_comp_list: list[int] = []
            n_seedless_list: list[int] = []
            iso_pct_list: list[float] = []

            for trial, (L_idx, U_idx) in enumerate(trial_splits):
                y_L = y[L_idx]
                y_true_U = y[U_idx]

                F_L = np.zeros((l_count, 2), dtype=np.float64)
                F_L[y_L == 0, 0] = 1.0
                F_L[y_L == 1, 1] = 1.0

                conn = solver.analyze_connectivity(W, L_idx, U_idx)
                iso_pct = 100.0 * conn["n_isolated_unlabeled"] / len(U_idx)
                n_comp_list.append(conn["n_components"])
                n_seedless_list.append(conn["n_seedless_components"])
                iso_pct_list.append(iso_pct)

                try:
                    F_U = solver.solve_harmonic(W, L_idx, U_idx, F_L)
                    pred_t = solver.predict_thresh(F_U, classes=np.array([0, 1]))
                    pred_c = solver.predict_cmn(F_U, y_L, classes=np.array([0, 1]))
                    acc_t = float(accuracy_score(y_true_U, pred_t))
                    acc_c = float(accuracy_score(y_true_U, pred_c))
                    fu_panel: np.ndarray | None = F_U[:, 1].copy()
                except (scipy.linalg.LinAlgError, ValueError):
                    acc_t = float("nan")
                    acc_c = float("nan")
                    fu_panel = None

                acc_t_list.append(acc_t)
                acc_c_list.append(acc_c)

                if trial == 0 and k_val in panel_k_values:
                    grid_panel_data[d_name]["panels"][k_label] = {
                        "W": W if k_val is not None else None,
                        "L_idx": L_idx,
                        "U_idx": U_idx,
                        "f_u": fu_panel,
                        "acc_cmn": acc_c,
                        "n_components": conn["n_components"],
                        "n_isolated": conn["n_isolated_unlabeled"],
                    }

            acc_t_m, acc_t_s = _nanmean_std(acc_t_list)
            acc_c_m, acc_c_s = _nanmean_std(acc_c_list)
            n_valid = int(np.sum(np.isfinite(acc_c_list)))
            row = {
                "dataset": d_name,
                "k_label": k_label,
                "k_neighbors": -1 if k_val is None else k_val,
                "n": n_samples,
                "l": l_count,
                "u": u_count,
                "sigma": round(sigma, 6),
                "n_valid_trials": n_valid,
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
            dataset_scan_rows.append(row)

            cmn_str = (
                f"{row['acc_cmn_mean']*100:5.2f}% +/- {row['acc_cmn_std']*100:4.2f}%"
                if np.isfinite(row["acc_cmn_mean"])
                else "  N/A (singular)"
            )
            thr_str = f"{row['acc_thresh_mean']*100:5.2f}%" if np.isfinite(row["acc_thresh_mean"]) else "  N/A "
            print(
                f"    k={k_label:<5} | CMN: {cmn_str} "
                f"| Thresh: {thr_str} | Comp: {row['n_components_mean']:5.1f} "
                f"| Seedless: {row['n_seedless_components_mean']:4.1f} "
                f"| Iso(U): {row['isolated_unlabeled_pct_mean']:5.2f}% | Deg: {avg_deg:6.1f}"
            )

        # Build summary comparison row (Dense vs Best k-NN vs k=10)
        dense_row = next(r for r in dataset_scan_rows if r["k_label"] == "dense")
        knn_only_rows = [r for r in dataset_scan_rows if r["k_label"] != "dense"]
        valid_knn_rows = [r for r in knn_only_rows if np.isfinite(r["acc_cmn_mean"])]
        best_knn_row = max(valid_knn_rows or knn_only_rows, key=lambda r: r["acc_cmn_mean"])
        k10_row = next(r for r in knn_only_rows if r["k_neighbors"] == 10)

        comparison_rows.append({
            "dataset": d_name,
            "l": l_count,
            "sigma": round(sigma, 6),
            "dense_acc_thresh_mean": dense_row["acc_thresh_mean"],
            "dense_acc_cmn_mean": dense_row["acc_cmn_mean"],
            "dense_acc_cmn_std": dense_row["acc_cmn_std"],
            "best_k": best_knn_row["k_neighbors"],
            "best_knn_acc_thresh_mean": best_knn_row["acc_thresh_mean"],
            "best_knn_acc_cmn_mean": best_knn_row["acc_cmn_mean"],
            "best_knn_acc_cmn_std": best_knn_row["acc_cmn_std"],
            "best_knn_n_components_mean": best_knn_row["n_components_mean"],
            "best_knn_isolated_pct_mean": best_knn_row["isolated_unlabeled_pct_mean"],
            "delta_best_vs_dense_cmn": best_knn_row["acc_cmn_mean"] - dense_row["acc_cmn_mean"],
            "k10_acc_thresh_mean": k10_row["acc_thresh_mean"],
            "k10_acc_cmn_mean": k10_row["acc_cmn_mean"],
            "k10_acc_cmn_std": k10_row["acc_cmn_std"],
            "k10_n_components_mean": k10_row["n_components_mean"],
            "k10_isolated_pct_mean": k10_row["isolated_unlabeled_pct_mean"],
            "delta_k10_vs_dense_cmn": k10_row["acc_cmn_mean"] - dense_row["acc_cmn_mean"],
        })

        plot_4a_data[d_name] = {
            "k_grid": k_grid,
            "knn_rows": knn_only_rows,
            "dense_row": dense_row,
        }

    scan_csv = metrics_dir / "phase4_knn_scan.csv"
    comp_csv = metrics_dir / "phase4_dense_vs_best_knn.csv"
    _save_csv(scan_csv, scan_rows)
    _save_csv(comp_csv, comparison_rows)
    print(f"\n[OK] Saved {scan_csv}")
    print(f"[OK] Saved {comp_csv}")

    # =========================================================================
    # EXPERIMENT 4B: Label Recovery Curve vs l (n_pool=600, u=500, k=10 vs Dense)
    # =========================================================================
    # (Moved to _run_phase4b_l_curve for independent caching)
    _plot_phase4a_figures(figures_dir, plot_4a_data, grid_panel_data, comparison_rows)


def _plot_phase4a_figures(
    figures_dir: Path,
    plot_4a_data: dict[str, dict],
    grid_panel_data: dict[str, dict],
    comparison_rows: list[dict],
) -> None:

    # =========================================================================
    # FIGURE 1: 2x3 Accuracy & Topological Diagnostics vs k
    # =========================================================================
    print("\n[Figure 1/3] Generating phase4_knn_accuracy_and_components.{png,pdf}...")
    fig1, axes1 = plt.subplots(2, 3, figsize=(16.5, 9.2))
    toy_order = [spec["name"] for spec in TOY2D_SPECS]

    for col_idx, d_name in enumerate(toy_order):
        pdata = plot_4a_data[d_name]
        ks = np.array(pdata["k_grid"], dtype=float)
        knn_rows = pdata["knn_rows"]
        dense_row = pdata["dense_row"]

        cmn_m = np.array([r["acc_cmn_mean"] * 100.0 for r in knn_rows])
        cmn_s = np.array([r["acc_cmn_std"] * 100.0 for r in knn_rows])
        thr_m = np.array([r["acc_thresh_mean"] * 100.0 for r in knn_rows])
        thr_s = np.array([r["acc_thresh_std"] * 100.0 for r in knn_rows])
        dense_cmn = dense_row["acc_cmn_mean"] * 100.0

        n_comp_m = np.array([r["n_components_mean"] for r in knn_rows])
        iso_pct_m = np.array([r["isolated_unlabeled_pct_mean"] for r in knn_rows])

        # Top row: Accuracy vs k
        ax_top = axes1[0, col_idx]
        ax_top.plot(ks, cmn_m, "o-", color="darkblue", linewidth=2.1, label="k-NN CMN")
        ax_top.fill_between(ks, cmn_m - cmn_s, cmn_m + cmn_s, color="royalblue", alpha=0.18)

        ax_top.plot(ks, thr_m, "s--", color="crimson", linewidth=1.8, label="k-NN Thresh")
        ax_top.fill_between(ks, thr_m - thr_s, thr_m + thr_s, color="crimson", alpha=0.12)

        ax_top.axhline(
            dense_cmn,
            color="darkgreen",
            linestyle="-.",
            linewidth=2.0,
            label=f"Dense RBF CMN ({dense_cmn:.1f}%)",
        )
        ax_top.set_xscale("log")
        ax_top.set_xticks(ks)
        ax_top.set_xticklabels([str(int(k)) for k in ks], fontsize=8.5)
        ax_top.set_ylim(45.0, 103.0)
        ax_top.set_title(f"{d_name}\nAccuracy on $U$ vs Neighborhood Size $k$", fontsize=11, fontweight="bold")
        ax_top.set_xlabel("Neighbors $k$ (log scale)", fontsize=9.5)
        if col_idx == 0:
            ax_top.set_ylabel("Accuracy on $U$ (%)", fontsize=10)
        ax_top.grid(True, alpha=0.3)
        ax_top.legend(loc="lower left", fontsize=8.2)

        # Bottom row: Connected Components & Isolated Unlabeled (%)
        ax_bot = axes1[1, col_idx]
        ln1 = ax_bot.plot(ks, n_comp_m, "D-", color="darkorange", linewidth=2.0, label="Connected Components")
        ax_bot.axhline(1.0, color="gray", linestyle=":", linewidth=1.2)
        ax_bot.set_xscale("log")
        ax_bot.set_xticks(ks)
        ax_bot.set_xticklabels([str(int(k)) for k in ks], fontsize=8.5)
        ax_bot.set_xlabel("Neighbors $k$ (log scale)", fontsize=9.5)
        if col_idx == 0:
            ax_bot.set_ylabel("Connected Components", fontsize=10, color="darkorange")
        ax_bot.tick_params(axis="y", labelcolor="darkorange")
        ax_bot.grid(True, alpha=0.3)

        ax_bot_r = ax_bot.twinx()
        ln2 = ax_bot_r.plot(
            ks,
            iso_pct_m,
            "^--",
            color="purple",
            linewidth=1.8,
            label="Isolated $U$ in Seedless Comp. (%)",
        )
        ax_bot_r.set_ylim(-3.0, max(105.0, float(np.max(iso_pct_m)) + 8.0))
        if col_idx == 2:
            ax_bot_r.set_ylabel("Isolated $U$ Nodes (%)", fontsize=10, color="purple")
        ax_bot_r.tick_params(axis="y", labelcolor="purple")

        lines = ln1 + ln2
        labels = [l.get_label() for l in lines]
        ax_bot.legend(lines, labels, loc="upper right", fontsize=8.0)
        ax_bot.set_title("Graph Connectivity & Seedless Components", fontsize=10.5, fontweight="bold")

    plt.tight_layout()
    fig1.savefig(figures_dir / "phase4_knn_accuracy_and_components.png", dpi=300, bbox_inches="tight")
    fig1.savefig(figures_dir / "phase4_knn_accuracy_and_components.pdf", bbox_inches="tight")
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: 3x4 Graph Topology & Harmonic Potential Grid (Trial 0)
    # =========================================================================
    print("[Figure 2/3] Generating phase4_knn_graph_potential_grid.{png,pdf}...")
    fig2, axes2 = plt.subplots(3, 4, figsize=(18.5, 13.0))
    col_specs = [
        ("2", "k = 2 (Fragmented)"),
        ("10", "k = 10 (Manifold Sparse)"),
        ("50", "k = 50 (Over-connected)"),
        ("dense", "Dense RBF Graph"),
    ]

    for row_idx, d_name in enumerate(toy_order):
        X = grid_panel_data[d_name]["X"]
        y = grid_panel_data[d_name]["y"]
        panels = grid_panel_data[d_name]["panels"]

        for col_idx, (k_key, col_title) in enumerate(col_specs):
            ax = axes2[row_idx, col_idx]
            p = panels[k_key]
            L_idx = p["L_idx"]
            U_idx = p["U_idx"]

            if p["W"] is not None:
                edge_alpha = 0.35 if k_key == "2" else (0.24 if k_key == "10" else 0.08)
                _draw_graph_edges(ax, X, p["W"], alpha=edge_alpha, lw=0.65)

            if p["f_u"] is not None:
                sc = ax.scatter(
                    X[U_idx, 0],
                    X[U_idx, 1],
                    c=p["f_u"],
                    cmap="viridis",
                    s=18,
                    vmin=0.0,
                    vmax=1.0,
                    zorder=2,
                )
                status_str = f"CMN={p['acc_cmn']*100:.1f}%, Comp={p['n_components']}"
            else:
                ax.scatter(
                    X[U_idx, 0],
                    X[U_idx, 1],
                    c="lightgray",
                    s=18,
                    zorder=2,
                )
                status_str = f"ZGL undef. ($\\Delta_{{UU}}$ sing.), Comp={p['n_components']}"
            ax.scatter(
                X[L_idx, 0],
                X[L_idx, 1],
                c=y[L_idx],
                cmap="coolwarm",
                s=125,
                marker="*",
                edgecolors="black",
                linewidths=1.2,
                zorder=3,
            )

            prefix = f"{d_name} — " if col_idx == 0 else ""
            ax.set_title(
                f"{prefix}{col_title}\n{status_str}",
                fontsize=10.2,
                fontweight="bold",
            )
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])

            if col_idx == 3:
                fig2.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="$f_u(x)$ (Class 1)")

    plt.tight_layout()
    fig2.savefig(figures_dir / "phase4_knn_graph_potential_grid.png", dpi=300, bbox_inches="tight")
    fig2.savefig(figures_dir / "phase4_knn_graph_potential_grid.pdf", bbox_inches="tight")
    plt.close(fig2)

    print("\n" + "=" * 88)
    print("PHASE 4A COMPLETE. Dense RBF vs Best k-NN Summary:")
    print("=" * 88)
    for r in comparison_rows:
        print(
            f"  {r['dataset']:<20} | Dense CMN: {r['dense_acc_cmn_mean']*100:5.2f}% "
            f"| Best k={r['best_k']:<3}: {r['best_knn_acc_cmn_mean']*100:5.2f}% "
            f"({r['delta_best_vs_dense_cmn']*100:+5.2f}%) "
            f"| k=10: {r['k10_acc_cmn_mean']*100:5.2f}% ({r['delta_k10_vs_dense_cmn']*100:+5.2f}%)"
        )


@cached_step("Phase 4b (k-NN vs Dense vs l & Figure 3)")
def _run_phase4b_l_curve(metrics_dir: Path, figures_dir: Path) -> None:
    print("\n[Experiment 4B] Label recovery vs l in [2, 4, 8, 16, 32] at u=500 (n_pool=600)...")
    n_trials = 10
    l_grid_4b = [2, 4, 8, 16, 32]
    u_fixed_4b = 500
    n_pool_4b = 600
    l_curve_rows: list[dict] = []
    plot_4b_data: dict[str, dict] = {}
    toy_order = [spec["name"] for spec in TOY2D_SPECS]

    for spec in TOY2D_SPECS:
        d_name = spec["name"]
        d_key = spec["key"]
        factor = spec["factor"]

        X_pool, y_pool, d_med_pool = load_dataset(d_key, n_samples=n_pool_4b, seed=42)
        sigma_pool = factor * d_med_pool
        print(f"\n  --- {d_name} (n_pool={n_pool_4b}, u={u_fixed_4b}, sigma={sigma_pool:.4f}) ---")

        solver_dense = HarmonicSolver(sigma=sigma_pool, k_neighbors=None, epsilon_reg=1e-10)
        W_pool_dense = solver_dense.build_weight_matrix(X_pool)

        solver_knn10 = HarmonicSolver(
            sigma=sigma_pool,
            k_neighbors=10,
            knn_symmetrization="union",
            epsilon_reg=1e-10,
        )

        trials_splits = generate_nested_splits(
            y_pool, l_grid=l_grid_4b, u_grid=[u_fixed_4b], n_trials=n_trials, seed=42
        )

        d_l_summary: dict[str, list[float]] = {
            "dense_cmn_m": [],
            "dense_cmn_s": [],
            "dense_thr_m": [],
            "knn_cmn_m": [],
            "knn_cmn_s": [],
            "knn_thr_m": [],
        }

        for l_val in tqdm(l_grid_4b, desc=f"Phase 4B | {d_name}", leave=False):
            dense_c_list, dense_t_list = [], []
            knn_c_list, knn_t_list = [], []

            for t in range(n_trials):
                L_sub, U_sub = trials_splits[t][(l_val, u_fixed_4b)]
                sub_nodes = np.concatenate([L_sub, U_sub])
                local_L = np.arange(l_val)
                local_U = np.arange(l_val, l_val + u_fixed_4b)

                y_L = y_pool[L_sub]
                y_U = y_pool[U_sub]
                F_L = np.zeros((l_val, 2), dtype=np.float64)
                F_L[y_L == 0, 0] = 1.0
                F_L[y_L == 1, 1] = 1.0

                W_sub_dense = W_pool_dense[np.ix_(sub_nodes, sub_nodes)]
                try:
                    F_U_dense = solver_dense.solve_harmonic(W_sub_dense, local_L, local_U, F_L)
                    pred_dense_c = solver_dense.predict_cmn(F_U_dense, y_L, classes=np.array([0, 1]))
                    pred_dense_t = solver_dense.predict_thresh(F_U_dense, classes=np.array([0, 1]))
                    dense_c_list.append(float(np.mean(pred_dense_c == y_U)))
                    dense_t_list.append(float(np.mean(pred_dense_t == y_U)))
                except (scipy.linalg.LinAlgError, ValueError):
                    dense_c_list.append(float("nan"))
                    dense_t_list.append(float("nan"))

                W_sub_knn = solver_knn10.build_weight_matrix(X_pool[sub_nodes])
                try:
                    F_U_knn = solver_knn10.solve_harmonic(W_sub_knn, local_L, local_U, F_L)
                    pred_knn_c = solver_knn10.predict_cmn(F_U_knn, y_L, classes=np.array([0, 1]))
                    pred_knn_t = solver_knn10.predict_thresh(F_U_knn, classes=np.array([0, 1]))
                    knn_c_list.append(float(np.mean(pred_knn_c == y_U)))
                    knn_t_list.append(float(np.mean(pred_knn_t == y_U)))
                except (scipy.linalg.LinAlgError, ValueError):
                    knn_c_list.append(float("nan"))
                    knn_t_list.append(float("nan"))

            d_cmn_m, d_cmn_s = _nanmean_std(dense_c_list)
            d_thr_m, d_thr_s = _nanmean_std(dense_t_list)
            k_cmn_m, k_cmn_s = _nanmean_std(knn_c_list)
            k_thr_m, k_thr_s = _nanmean_std(knn_t_list)
            row_4b = {
                "dataset": d_name,
                "l": l_val,
                "u": u_fixed_4b,
                "dense_acc_cmn_mean": d_cmn_m,
                "dense_acc_cmn_std": d_cmn_s,
                "dense_acc_thresh_mean": d_thr_m,
                "dense_acc_thresh_std": d_thr_s,
                "knn10_acc_cmn_mean": k_cmn_m,
                "knn10_acc_cmn_std": k_cmn_s,
                "knn10_acc_thresh_mean": k_thr_m,
                "knn10_acc_thresh_std": k_thr_s,
                "delta_knn10_vs_dense_cmn": float(k_cmn_m - d_cmn_m),
            }
            l_curve_rows.append(row_4b)

            d_l_summary["dense_cmn_m"].append(row_4b["dense_acc_cmn_mean"] * 100.0)
            d_l_summary["dense_cmn_s"].append(row_4b["dense_acc_cmn_std"] * 100.0)
            d_l_summary["dense_thr_m"].append(row_4b["dense_acc_thresh_mean"] * 100.0)
            d_l_summary["knn_cmn_m"].append(row_4b["knn10_acc_cmn_mean"] * 100.0)
            d_l_summary["knn_cmn_s"].append(row_4b["knn10_acc_cmn_std"] * 100.0)
            d_l_summary["knn_thr_m"].append(row_4b["knn10_acc_thresh_mean"] * 100.0)

            print(
                f"    l={l_val:2d} | Dense CMN: {row_4b['dense_acc_cmn_mean']*100:5.2f}% "
                f"| kNN(10) CMN: {row_4b['knn10_acc_cmn_mean']*100:5.2f}% "
                f"| Delta: {row_4b['delta_knn10_vs_dense_cmn']*100:+5.2f}%"
            )

        plot_4b_data[d_name] = d_l_summary

    l_curve_csv = metrics_dir / "phase4_knn_vs_dense_l_curve.csv"
    _save_csv(l_curve_csv, l_curve_rows)
    print(f"\n[OK] Saved {l_curve_csv}")

    print("[Figure 3/3] Generating phase4_knn_vs_dense_vs_l.{png,pdf}...")
    fig3, axes3 = plt.subplots(1, 3, figsize=(16.5, 4.8))

    for col_idx, d_name in enumerate(toy_order):
        ax = axes3[col_idx]
        p = plot_4b_data[d_name]
        dense_m = np.array(p["dense_cmn_m"])
        dense_s = np.array(p["dense_cmn_s"])
        knn_m = np.array(p["knn_cmn_m"])
        knn_s = np.array(p["knn_cmn_s"])

        ax.plot(l_grid_4b, knn_m, "o-", color="darkblue", linewidth=2.2, label="Sparse k-NN (k=10, CMN)")
        ax.fill_between(l_grid_4b, knn_m - knn_s, knn_m + knn_s, color="royalblue", alpha=0.18)

        ax.plot(l_grid_4b, dense_m, "s--", color="crimson", linewidth=2.0, label="Dense RBF (CMN)")
        ax.fill_between(l_grid_4b, dense_m - dense_s, dense_m + dense_s, color="crimson", alpha=0.15)

        ax.set_xscale("log", base=2)
        ax.set_xticks(l_grid_4b)
        ax.set_xticklabels([str(l_v) for l_v in l_grid_4b])
        ax.set_ylim(45.0, 103.0)
        ax.set_xlabel("Number of Labeled Points $l$ (log scale)", fontsize=10)
        if col_idx == 0:
            ax.set_ylabel("CMN Accuracy on $U$ (%)", fontsize=10)
        ax.set_title(f"{d_name} ($u={u_fixed_4b}$)", fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig3.savefig(figures_dir / "phase4_knn_vs_dense_vs_l.png", dpi=300, bbox_inches="tight")
    fig3.savefig(figures_dir / "phase4_knn_vs_dense_vs_l.pdf", bbox_inches="tight")
    plt.close(fig3)


def run_phase4_knn_toy2d() -> None:
    print("=" * 88)
    print("PHASE 4: Sparse Symmetrized k-NN Graph on 2D Toy Manifolds (Excluding MNIST)")
    print("=" * 88)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    _run_phase4a_knn_scan(metrics_dir, figures_dir)
    _run_phase4b_l_curve(metrics_dir, figures_dir)


if __name__ == "__main__":
    run_phase4_knn_toy2d()
