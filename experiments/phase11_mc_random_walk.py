"""
Phase 11: Monte Carlo Random-Walk Convergence to the Harmonic Solution (Two Spirals).

Uses the exact Slide 12 Two-Spirals setup (n=400, l=12, fixed sigma = 0.15 * d_med,
no sigma-opt) and runs absorbing random walks from each unlabeled node i in U until
first hitting a labeled node in L, estimating f(i) = P(first hit is class 1).

Backed by a small C++17 shared library (cpp/mc_random_walk.cpp) compiled on demand.

Outputs:
  - results/metrics/phase11_mc_random_walk.csv
  - results/figures/phase11_mc_convergence.{png,pdf}
  - results/figures/phase11_mc_spiral_strip.{png,pdf}
  - results/figures/phase11_mc_rollout_frame_{1,2,3}.{png,pdf}
"""

from __future__ import annotations

import csv
import ctypes
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull
from sklearn.metrics import accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import load_dataset, sample_stratified_split
from src.experiment_utils import cached_step, write_csv
from src.harmonic_solver import HarmonicSolver

BLUE = "#1d4ed8"
RED = "#dc2626"
DIV_CMAP = LinearSegmentedColormap.from_list(
    "blue_white_red", ["#1d4ed8", "#60a5fa", "#f1f5f9", "#f87171", "#dc2626"]
)

S_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
STRIP_S = [1, 8, 64, 512, 4096]
SCATTER_S = [8, 64, 4096]
N_RUNS = 10
MAX_STEPS = 20000


def _load_cpp_lib() -> ctypes.CDLL:
    """Compile cpp/mc_random_walk.cpp to a shared library if needed and load it."""
    cpp_src = PROJECT_ROOT / "cpp" / "mc_random_walk.cpp"
    so_path = PROJECT_ROOT / "cpp" / "libmc_random_walk.so"
    if not so_path.exists() or cpp_src.stat().st_mtime > so_path.stat().st_mtime:
        print(f"[BUILD] Compiling {cpp_src.name} -> {so_path.name} ...")
        subprocess.run(
            ["g++", "-O3", "-shared", "-fPIC", "-std=c++17", str(cpp_src), "-o", str(so_path)],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    i32p = ctypes.POINTER(ctypes.c_int32)
    f64p = ctypes.POINTER(ctypes.c_double)

    lib.mc_estimate_harmonic.argtypes = [
        ctypes.c_int32, i32p, i32p, f64p, i32p, i32p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64, i32p,
    ]
    lib.mc_estimate_harmonic.restype = None

    lib.mc_sample_trajectories.argtypes = [
        ctypes.c_int32, i32p, i32p, f64p, i32p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
        i32p, i32p, i32p,
    ]
    lib.mc_sample_trajectories.restype = None
    return lib


def _build_csr_cdf(W: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert symmetric weight matrix W into CSR row CDFs for O(log deg) sampling."""
    n = W.shape[0]
    row_ptr = np.zeros(n + 1, dtype=np.int32)
    cols_list: list[np.ndarray] = []
    cdfs_list: list[np.ndarray] = []

    for i in range(n):
        row = W[i]
        nz = np.flatnonzero(row > tol)
        if nz.size == 0:
            row_ptr[i + 1] = row_ptr[i]
            continue
        probs = row[nz]
        probs = probs / probs.sum()
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0
        cols_list.append(nz.astype(np.int32))
        cdfs_list.append(cdf.astype(np.float64))
        row_ptr[i + 1] = row_ptr[i] + nz.size

    col_idx = np.concatenate(cols_list) if cols_list else np.empty(0, dtype=np.int32)
    cdf_arr = np.concatenate(cdfs_list) if cdfs_list else np.empty(0, dtype=np.float64)
    return row_ptr, col_idx, cdf_arr


def _setup_slide12_moons() -> dict[str, Any]:
    """Return exact Slide 12 Two-Moons data, split, weight matrix, and exact harmonic f*."""
    X, y, d_med = load_dataset("moons", n_samples=400, seed=42)
    sigma = 0.25 * d_med
    L_idx, U_idx = sample_stratified_split(y, l=12, u=None, seed=42)

    solver = HarmonicSolver(sigma=sigma, epsilon_reg=1e-10)
    W = solver.build_weight_matrix(X)
    F_L = np.column_stack([(y[L_idx] == 0).astype(np.float64), (y[L_idx] == 1).astype(np.float64)])
    F_U = solver.solve_harmonic(W, L_idx, U_idx, F_L)
    f_exact = np.clip(F_U[:, 1], 0.0, 1.0)
    acc_exact = float(accuracy_score(y[U_idx], (f_exact >= 0.5).astype(int)))

    labels = np.full(len(X), -1, dtype=np.int32)
    labels[L_idx] = y[L_idx].astype(np.int32)
    row_ptr, col_idx, cdf_arr = _build_csr_cdf(W)

    return {
        "X": X,
        "y": y,
        "d_med": d_med,
        "sigma": sigma,
        "L_idx": L_idx.astype(np.int32),
        "U_idx": U_idx.astype(np.int32),
        "W": W,
        "f_exact": f_exact,
        "acc_exact": acc_exact,
        "labels": labels,
        "row_ptr": row_ptr,
        "col_idx": col_idx,
        "cdf": cdf_arr,
    }


def _run_mc_walks(lib: ctypes.CDLL, ctx: dict[str, Any], n_walks: int, seed: int) -> np.ndarray:
    """Return Monte Carlo estimate f_hat of shape (len(U_idx),) for n_walks per node."""
    n_U = len(ctx["U_idx"])
    hits = np.zeros(n_U, dtype=np.int32)
    lib.mc_estimate_harmonic(
        len(ctx["X"]),
        ctx["row_ptr"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctx["col_idx"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctx["cdf"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctx["labels"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctx["U_idx"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n_U,
        n_walks,
        MAX_STEPS,
        ctypes.c_uint64(seed),
        hits.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return hits.astype(np.float64) / float(n_walks)


@cached_step("Phase 11a (Compute Monte Carlo Random-Walk Convergence)")
def _compute_phase11(metrics_dir: Path) -> None:
    print("=" * 90)
    print("PHASE 11: Monte Carlo Random-Walk Convergence (Two Moons, n=400, l=12, fixed sigma)")
    print("=" * 90)
    t0 = time.perf_counter()
    lib = _load_cpp_lib()
    ctx = _setup_slide12_moons()
    f_exact = ctx["f_exact"]
    y_U = ctx["y"][ctx["U_idx"]]
    var_mean = float(np.mean(f_exact * (1.0 - f_exact)))
    print(f"  sigma={ctx['sigma']:.4f} (0.25 * d_med={ctx['d_med']:.4f}) | Exact Harmonic acc={ctx['acc_exact']*100:.2f}%")

    rows: list[dict[str, Any]] = []
    for s_val in S_GRID:
        rmses: list[float] = []
        maes: list[float] = []
        accs: list[float] = []
        for run in range(N_RUNS):
            f_hat = _run_mc_walks(lib, ctx, s_val, seed=100000 + s_val * 31 + run)
            diff = f_hat - f_exact
            rmses.append(float(np.sqrt(np.mean(diff ** 2))))
            maes.append(float(np.mean(np.abs(diff))))
            accs.append(float(accuracy_score(y_U, (f_hat >= 0.5).astype(int))))

        theo_rmse = float(np.sqrt(var_mean / s_val))
        rows.append({
            "S": s_val,
            "rmse_mean": float(np.mean(rmses)),
            "rmse_p10": float(np.percentile(rmses, 10)),
            "rmse_p90": float(np.percentile(rmses, 90)),
            "rmse_theory": theo_rmse,
            "mae_mean": float(np.mean(maes)),
            "acc_mean": float(np.mean(accs)),
            "acc_p10": float(np.percentile(accs, 10)),
            "acc_p90": float(np.percentile(accs, 90)),
            "acc_exact": ctx["acc_exact"],
        })
        print(
            f"  S={s_val:4d} | RMSE={np.mean(rmses):.4f} (theory={theo_rmse:.4f}) "
            f"| MAE={np.mean(maes):.4f} | Acc={np.mean(accs)*100:5.1f}%"
        )

    csv_path = metrics_dir / "phase11_mc_random_walk.csv"
    write_csv(csv_path, list(rows[0].keys()), rows)
    print(f"[OK] Saved {csv_path} in {time.perf_counter() - t0:.2f}s")


@cached_step("Phase 11b (Plot Monte Carlo Convergence, Spiral Strip & Rollout Frames)")
def _plot_phase11(metrics_dir: Path, figures_dir: Path) -> None:
    lib = _load_cpp_lib()
    ctx = _setup_slide12_moons()
    X, y = ctx["X"], ctx["y"]
    L_idx, U_idx = ctx["L_idx"], ctx["U_idx"]
    f_exact = ctx["f_exact"]
    y_U = y[U_idx]

    with open(metrics_dir / "phase11_mc_random_walk.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["S"]) <= 256]

    Ss = np.array([int(r["S"]) for r in rows], dtype=float)
    rmse_m = np.array([float(r["rmse_mean"]) for r in rows])
    rmse_p10 = np.array([float(r["rmse_p10"]) for r in rows])
    rmse_p90 = np.array([float(r["rmse_p90"]) for r in rows])
    rmse_th = np.array([float(r["rmse_theory"]) for r in rows])
    acc_m = np.array([float(r["acc_mean"]) * 100.0 for r in rows])
    acc_p10 = np.array([float(r["acc_p10"]) * 100.0 for r in rows])
    acc_p90 = np.array([float(r["acc_p90"]) * 100.0 for r in rows])
    acc_ex = float(rows[0]["acc_exact"]) * 100.0

    # ------------------------------------------------------------------
    # Figure 1: 3-panel convergence summary
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), constrained_layout=True)

    # Panel 1: RMSE vs S (log-log)
    ax = axes[0]
    ax.plot(Ss, rmse_m, "o-", color="#be185d", lw=2.0, ms=4.5, label="Monte Carlo RMSE")
    ax.fill_between(Ss, rmse_p10, rmse_p90, color="#be185d", alpha=0.14, label="10th–90th pct")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    s_ticks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    s_labels = [str(v) for v in s_ticks]
    ax.set_xticks(s_ticks)
    ax.set_xticklabels(s_labels)
    ax.set_xlabel(r"Walks per node $S$ ($\log_2$ scale)")
    ax.set_ylabel(r"RMSE $\|\hat{f}_S - f^*\|_2 / \sqrt{u}$")
    ax.set_title("Error of Random-Walk Estimate", fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8.0, frameon=True, framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 2: Classification accuracy vs S
    ax = axes[1]
    ax.plot(Ss, acc_m, "o-", color="#be185d", lw=2.0, ms=4.5, label="Random-walk estimator (thresh 0.5)")
    ax.fill_between(Ss, acc_p10, acc_p90, color="#be185d", alpha=0.14, label="10th–90th pct")
    ax.axhline(acc_ex, color="#1e3a8a", ls="--", lw=1.5, label=f"Exact harmonic ({acc_ex:.1f}%)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(s_ticks)
    ax.set_xticklabels(s_labels)
    ax.set_ylim(55, 102)
    ax.set_xlabel(r"Walks per node $S$ ($\log_2$ scale)")
    ax.set_ylabel(r"Accuracy on $U$ (%)")
    ax.set_title("Classification Accuracy", fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 3: Scatter f_hat vs f_exact with convex hull envelopes
    ax = axes[2]
    scatter_styles = [(8, "#38bdf8", 13, 0.55), (64, "#d97706", 15, 0.70), (256, "#dc2626", 14, 0.88)]
    scatter_runs: list[tuple[int, str, int, float, np.ndarray]] = []
    for s_val, col, sz, alp in scatter_styles:
        f_hat = _run_mc_walks(lib, ctx, s_val, seed=777 + s_val)
        scatter_runs.append((s_val, col, sz, alp, f_hat))

    def _draw_scatter_with_hulls(target_ax: plt.Axes) -> None:
        for s_val, col, sz, alp, f_hat in scatter_runs:
            pts2d = np.column_stack([f_exact, f_hat])
            if len(pts2d) >= 3:
                hull = ConvexHull(pts2d)
                verts = pts2d[hull.vertices]
                target_ax.fill(verts[:, 0], verts[:, 1], color=col, alpha=0.05, zorder=1)
                poly = np.vstack([verts, verts[0]])
                target_ax.plot(poly[:, 0], poly[:, 1], color=col, lw=0.8, alpha=0.22, zorder=2)
            target_ax.scatter(f_exact, f_hat, s=sz, color=col, alpha=alp, edgecolors="none", label=f"$S={s_val}$", zorder=3)
        target_ax.plot([0, 1], [0, 1], "--", color="#334155", lw=1.2, zorder=4)

    _draw_scatter_with_hulls(ax)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(r"Exact harmonic $f^*(i)$")
    ax.set_ylabel(r"Random-walk estimate $\hat{f}_S(i)$")
    ax.set_title("Estimate vs. Exact (Single Run)", fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out1 = figures_dir / "phase11_mc_convergence"
    fig.savefig(f"{out1}.png", dpi=300)
    fig.savefig(f"{out1}.pdf")
    plt.close(fig)
    print(f"  Saved {out1}.{{png,pdf}}")

    # ------------------------------------------------------------------
    # Figure 1b: Slide left column (Accuracy + Estimate vs. Exact stacked)
    # ------------------------------------------------------------------
    fig, axes_s = plt.subplots(2, 1, figsize=(4.5, 5.6), constrained_layout=True)

    ax = axes_s[0]
    ax.plot(Ss, acc_m, "o-", color="#dc2626", lw=2.0, ms=4.2, label="Random-walk (thresh 0.5)")
    ax.fill_between(Ss, acc_p10, acc_p90, color="#dc2626", alpha=0.14, label="10th–90th pct")
    ax.axhline(acc_ex, color="#1e3a8a", ls="--", lw=1.4, label=f"Exact harmonic ({acc_ex:.1f}%)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(s_ticks)
    ax.set_xticklabels(s_labels, fontsize=8.0)
    ax.set_ylim(55, 102)
    ax.set_xlabel(r"Walks per node $S$ ($\log_2$ scale)", fontsize=9.0)
    ax.set_ylabel(r"Accuracy on $U$ (%)", fontsize=9.0)
    ax.set_title("Classification Accuracy", fontsize=10.0, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92, edgecolor="#cccccc")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_edgecolor("#444444")
        ax.spines[sp].set_linewidth(0.9)
    ax.tick_params(colors="#444444")

    ax = axes_s[1]
    _draw_scatter_with_hulls(ax)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(r"Exact harmonic $f^*(i)$", fontsize=9.0)
    ax.set_ylabel(r"Random-walk $\hat{f}_S(i)$", fontsize=9.0)
    ax.set_title("Estimate vs. Exact (Single Run)", fontsize=10.0, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.92, edgecolor="#cccccc")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_edgecolor("#444444")
        ax.spines[sp].set_linewidth(0.9)
    ax.tick_params(colors="#444444")

    out1b = figures_dir / "phase11_mc_slide_left"
    fig.savefig(f"{out1b}.png", dpi=300)
    fig.savefig(f"{out1b}.pdf")
    plt.close(fig)
    print(f"  Saved {out1b}.{{png,pdf}}")

    # ------------------------------------------------------------------
    # Figure 2: Spiral strip (Exact vs S = 1, 8, 64, 512, 4096)
    # ------------------------------------------------------------------
    panels: list[tuple[str, np.ndarray]] = [("Exact Harmonic", f_exact)]
    for s_val in STRIP_S:
        f_hat = _run_mc_walks(lib, ctx, s_val, seed=999 + s_val)
        mae = float(np.mean(np.abs(f_hat - f_exact)))
        wrong = int(np.sum((f_hat >= 0.5).astype(int) != y_U))
        panels.append((f"$S={s_val}$ walks/node\nMAE={mae:.3f}, {wrong} wrong", f_hat))

    fig, axes = plt.subplots(1, len(panels), figsize=(14.5, 3.1))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.18, wspace=0.06)
    L0 = L_idx[y[L_idx] == 0]
    L1 = L_idx[y[L_idx] == 1]

    sc_last = None
    for ax, (title, vals) in zip(axes, panels):
        sc_last = ax.scatter(
            X[U_idx, 0], X[U_idx, 1], s=14, c=vals, cmap=DIV_CMAP, vmin=0.0, vmax=1.0,
            edgecolors="#334155", linewidths=0.18, zorder=2,
        )
        ax.scatter(X[L0, 0], X[L0, 1], s=110, marker="*", color=BLUE, edgecolors="white", linewidths=0.6, zorder=4)
        ax.scatter(X[L1, 0], X[L1, 1], s=110, marker="*", color=RED, edgecolors="white", linewidths=0.6, zorder=4)
        ax.set_title(title, fontsize=8.8, fontweight="bold", pad=5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(0.7)

    cax = fig.add_axes([0.28, 0.08, 0.44, 0.045])
    cbar = fig.colorbar(sc_last, cax=cax, orientation="horizontal", ticks=[0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.ax.tick_params(labelsize=8.0)
    cbar.set_label(r"Estimate of $f(i) = \mathbb{P}(\text{first label hit is class } 1)$", fontsize=8.5, labelpad=2)

    out2 = figures_dir / "phase11_mc_spiral_strip"
    fig.savefig(f"{out2}.png", dpi=300)
    fig.savefig(f"{out2}.pdf")
    plt.close(fig)
    print(f"  Saved {out2}.{{png,pdf}}")

    # ------------------------------------------------------------------
    # Figure 3: 4 pixel-aligned Beamer rollout frames from a query node with f* ~ 0.66
    # ------------------------------------------------------------------
    q_local = int(np.argmin(np.abs(f_exact - 0.66)))
    q_node = int(U_idx[q_local])
    q_exact = float(f_exact[q_local])

    n_demo_walks = 25
    paths = np.zeros((n_demo_walks, MAX_STEPS), dtype=np.int32)
    lengths = np.zeros(n_demo_walks, dtype=np.int32)
    hit_labels = np.zeros(n_demo_walks, dtype=np.int32)
    lib.mc_sample_trajectories(
        len(X),
        ctx["row_ptr"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctx["col_idx"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctx["cdf"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctx["labels"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        q_node,
        n_demo_walks,
        MAX_STEPS,
        ctypes.c_uint64(2026),
        paths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        hit_labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )

    # Pick 4 fairly equispaced step timestamps based on hitting times
    max_len = int(np.max(lengths))
    t_steps = [
        int(np.quantile(lengths, 0.25)),
        int(np.quantile(lengths, 0.55)),
        int(np.quantile(lengths, 0.82)),
        max_len,
    ]
    # Ensure strictly increasing timestamps
    for idx_t in range(1, len(t_steps)):
        if t_steps[idx_t] <= t_steps[idx_t - 1]:
            t_steps[idx_t] = t_steps[idx_t - 1] + 1

    pad = 0.18
    xlim = (X[:, 0].min() - pad, X[:, 0].max() + pad)
    ylim = (X[:, 1].min() - pad, X[:, 1].max() + pad)

    vivid_blue = np.array([0x1D, 0x4E, 0xD8], dtype=float) / 255.0
    vivid_red = np.array([0xDC, 0x26, 0x26], dtype=float) / 255.0

    for f_idx, t_now in enumerate(t_steps, 1):
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        fig.subplots_adjust(left=0.03, right=0.97, top=0.84, bottom=0.04)

        # Base Two-Moons points
        ax.scatter(X[U_idx, 0], X[U_idx, 1], s=20, color="#cbd5e1", edgecolors="none", zorder=1)
        ax.scatter(X[L0, 0], X[L0, 1], s=220, marker="*", color=BLUE, edgecolors="white", linewidths=0.8, zorder=5)
        ax.scatter(X[L1, 0], X[L1, 1], s=220, marker="*", color=RED, edgecolors="white", linewidths=0.8, zorder=5)

        finished_mask = lengths <= t_now
        # Draw unfinished (gray) walks first, then finished (colored) walks on top
        for w in range(n_demo_walks):
            plen = min(int(lengths[w]), t_now)
            pts = X[paths[w, :plen]]
            if len(pts) < 2:
                continue
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            if finished_mask[w]:
                base_rgb = vivid_red if hit_labels[w] == 1 else vivid_blue
                t_norm = np.linspace(0.0, 1.0, len(segs))
                rgb = np.broadcast_to(base_rgb, (len(segs), 3))
                alpha = 0.20 + 0.30 * t_norm
                rgba = np.column_stack([rgb, alpha])
                lc = LineCollection(segs, colors=rgba, linewidths=1.15, zorder=3)
            else:
                lc = LineCollection(segs, colors="#94a3b8", linewidths=1.05, alpha=0.42, zorder=2)
            ax.add_collection(lc)

        # Highlight query start node
        ax.scatter(
            [X[q_node, 0]], [X[q_node, 1]], s=115, marker="o",
            color="#facc15", edgecolors="#0f172a", linewidths=1.4, zorder=6,
            label=r"Query node $x_i$",
        )

        n_fin = int(np.sum(finished_mask))
        hits_1 = int(np.sum(finished_mask & (hit_labels == 1)))
        if n_fin > 0:
            ratio = hits_1 / n_fin
            est_str = rf"$\hat{{f}}(x_i) = {hits_1}/{n_fin} = {ratio:.2f}$"
        else:
            est_str = r"$\hat{f}(x_i) = \text{—}$"

        ax.set_title(
            f"Step $t = {t_now}$  ({n_fin}/{n_demo_walks} walks hit $L$)\n"
            rf"{est_str}  (exact $f^*(x_i) = {q_exact:.2f}$)",
            fontsize=9.5,
            fontweight="bold",
            pad=6,
        )
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

        out3 = figures_dir / f"phase11_mc_rollout_frame_{f_idx}"
        fig.savefig(f"{out3}.png", dpi=300)
        fig.savefig(f"{out3}.pdf")
        plt.close(fig)
        print(f"  Saved {out3}.{{png,pdf}} (t={t_now}, hits={hits_1}/{n_fin})")


def run_phase11_mc_random_walk() -> None:
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    _compute_phase11(metrics_dir)
    _plot_phase11(metrics_dir, figures_dir)


if __name__ == "__main__":
    run_phase11_mc_random_walk()
