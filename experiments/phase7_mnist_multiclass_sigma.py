"""
Phase 7: 10-Class MNIST Anisotropic Sigma Optimization & ZGL Fig. 1 Digit Graph.

Extends ZGL (2003) Sec. 6-7.2 anisotropic entropy minimization to all 10 MNIST
digits via the multiclass Adjoint gradient (784 pixel length-scales sigma_d),
then visualizes:
  1. The learned 28x28 sigma_d relevance map (smallest sigma_d = most important)
     and optimization trajectory (entropy & CMN accuracy).
  2. A ZGL Fig. 1-style graph diagram of sampled MNIST digit thumbnails (with
     labeled boundary digits annotated) plotted directly on the 2 most important
     pixels (the 2 smallest learned sigma_d) with top graph edges from W_opt.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import compute_median_distance, load_mnist_multiclass, sample_multiclass_split
from src.experiment_utils import cached_step, write_csv
from src.harmonic_solver import HarmonicSolver

DIGIT_NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


@cached_step("Phase 7a (Compute 10-Class MNIST Sigma Optimization)")
def _compute_phase7_mnist10_sigma(
    metrics_dir: Path,
    n_samples: int = 1500,
    l_count: int = 100,
    eps: float = 0.01,
    max_iter: int = 40,
    seed: int = 42,
) -> None:
    print("=" * 90)
    print("PHASE 7: 10-Class MNIST Anisotropic Sigma Optimization (784D Adjoint)")
    print("=" * 90)

    per_class = n_samples // 10
    X, y = load_mnist_multiclass(n_samples=n_samples, class_counts=[per_class] * 10, seed=seed)
    d_med = compute_median_distance(X, max_samples=1500, seed=seed)
    sigma_init = 0.25 * d_med

    L_idx, U_idx = sample_multiclass_split(y, l=l_count, mode="balanced", seed=seed)
    y_labeled = np.full(len(y), -1, dtype=int)
    y_labeled[L_idx] = y[L_idx]

    print(
        f"  Loaded MNIST_10: n={len(y)}, l={len(L_idx)}, u={len(U_idx)}, "
        f"d_med={d_med:.4f}, sigma_init={sigma_init:.4f}"
    )

    solver = HarmonicSolver(sigma=sigma_init, epsilon_reg=1e-10)
    sigma_init_vec = np.full(X.shape[1], sigma_init, dtype=np.float64)
    opt = solver.optimize_sigma_entropy(
        X,
        y_labeled,
        sigma_init=sigma_init_vec,
        eps=eps,
        method="adjoint",
        anisotropic=True,
        max_iter=max_iter,
        ftol=1e-7,
        gtol=1e-6,
        sigma_bounds=(0.05 * d_med, 50.0 * d_med),
        y_true=y,
    )

    traj = opt["trajectory"]
    sigma_opt = np.asarray(opt["sigma_opt"], dtype=np.float64)
    top2 = np.argsort(sigma_opt)[:2]
    print(
        f"  Done in {opt['time_sec']:.1f}s ({opt['n_iter']} iters): "
        f"H {opt['entropy_init']:.4f} -> {opt['entropy_final']:.4f} | "
        f"CMN Acc {traj[0]['acc_cmn']*100:.2f}% -> {traj[-1]['acc_cmn']*100:.2f}%"
    )
    print(
        f"  Top-2 smallest sigma_d pixels: p1={top2[0]} (row={top2[0]//28}, col={top2[0]%28}, "
        f"sigma={sigma_opt[top2[0]]:.4f}), "
        f"p2={top2[1]} (row={top2[1]//28}, col={top2[1]%28}, sigma={sigma_opt[top2[1]]:.4f})"
    )

    traj_csv = metrics_dir / "phase7_mnist10_sigma_trajectory.csv"
    write_csv(traj_csv, list(traj[0].keys()), traj)
    npz_path = metrics_dir / "phase7_mnist10_learned_sigmas.npz"
    np.savez_compressed(
        npz_path,
        sigma_opt=sigma_opt,
        sigma_init=np.array(sigma_init),
        d_med=np.array(d_med),
        X=X,
        y=y,
        L_idx=L_idx,
        U_idx=U_idx,
        F_tilde_opt=opt["f_tilde"],
    )
    print(f"  [OK] Saved {traj_csv} and {npz_path}")


@cached_step("Phase 7b (Plot Learned Sigma Map & Trajectory)")
def _plot_phase7_sigma_map(metrics_dir: Path, figures_dir: Path) -> None:
    print("\n[Figure 1/2] Generating phase7_mnist10_sigma_map.{png,pdf}...")
    data = np.load(metrics_dir / "phase7_mnist10_learned_sigmas.npz")
    sigma_opt = data["sigma_opt"]
    sigma_init = float(data["sigma_init"])
    top2 = np.argsort(sigma_opt)[:2]

    with open(metrics_dir / "phase7_mnist10_sigma_trajectory.csv", newline="", encoding="utf-8") as f:
        traj = list(csv.DictReader(f))
    iters = [int(r["iter"]) for r in traj]
    ents = [float(r["entropy"]) for r in traj]
    accs = [float(r["acc_cmn"]) * 100.0 for r in traj]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), constrained_layout=True)

    # Panel 1: 28x28 learned sigma_d map (dark = small sigma = most important)
    ax0 = axes[0]
    sig_img = sigma_opt.reshape(28, 28)
    vmin, vmax = float(np.percentile(sigma_opt, 1)), float(np.percentile(sigma_opt, 99))
    im = ax0.imshow(sig_img, cmap="gray", vmin=vmin, vmax=vmax)
    for rank, (p_idx, col) in enumerate([(top2[0], "#e63946"), (top2[1], "#2a9d8f")], start=1):
        r, c = divmod(int(p_idx), 28)
        ax0.scatter([c], [r], s=95, facecolors="none", edgecolors=col, linewidths=2.0)
        ax0.annotate(
            f"$p_{rank}$",
            xy=(c, r),
            xytext=(c + 2.2, r - 2.2),
            color=col,
            fontsize=9.5,
            fontweight="bold",
        )
    ax0.set_title(
        f"Learned $\\sigma_d$ (28x28)\n(dark = small $\\sigma_d$ = most important)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax0.set_xticks([])
    ax0.set_yticks([])
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04, label=r"$\sigma_d$")

    # Panel 2: Entropy trajectory
    ax1 = axes[1]
    ax1.plot(iters, ents, "o-", color="#1f4e8c", lw=2.0, ms=4)
    ax1.set_xlabel("GD Iteration", fontsize=10)
    ax1.set_ylabel(r"CMN Entropy $H(\tilde{F})$ (nats)", fontsize=10)
    ax1.set_title("Entropy Minimization (10-Class)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, alpha=0.3)

    # Panel 3: Accuracy trajectory
    ax2 = axes[2]
    ax2.plot(iters, accs, "s-", color="#2a9d8f", lw=2.0, ms=4)
    ax2.axhline(accs[0], color="#888888", ls="--", lw=1.1, label=f"Init ($\\sigma_0={sigma_init:.2f}$): {accs[0]:.1f}%")
    ax2.set_xlabel("GD Iteration", fontsize=10)
    ax2.set_ylabel("CMN Accuracy on $U$ (%)", fontsize=10)
    ax2.set_title(f"Accuracy Gain: {accs[0]:.1f}% → {accs[-1]:.1f}%", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.8)
    ax2.grid(True, alpha=0.3)

    out_stem = figures_dir / "phase7_mnist10_sigma_map"
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_stem}.png and .pdf")


@cached_step("Phase 7c (Plot Digit Graph on 2 Smallest-Sigma Pixels)")
def _plot_phase7_digit_graph(metrics_dir: Path, figures_dir: Path, n_show: int = 36, seed: int = 42) -> None:
    print("[Figure 2/2] Generating phase7_mnist10_digit_graph.{png,pdf}...")
    data = np.load(metrics_dir / "phase7_mnist10_learned_sigmas.npz")
    sigma_opt = data["sigma_opt"]
    X = data["X"]
    y = data["y"]
    L_idx = data["L_idx"]

    # Pick the 2 most important pixels (2 smallest learned sigma_d)
    top2 = np.argsort(sigma_opt)[:2]
    p1, p2 = int(top2[0]), int(top2[1])
    coords_all = np.column_stack([X[:, p1], X[:, p2]])

    # Greedy spaced sampling: pick labeled seeds first, then unlabeled digits,
    # keeping thumbnails readable without piling on top of each other.
    rng = np.random.default_rng(seed)
    L_set = set(int(i) for i in L_idx)
    cand_L = rng.permutation(L_idx).tolist()
    cand_U = rng.permutation([i for i in range(len(y)) if i not in L_set]).tolist()

    selected: list[int] = []
    min_dist = 0.085
    for pool, cap in [(cand_L, 12), (cand_U, n_show)]:
        for idx in pool:
            if len(selected) >= cap:
                break
            pt = coords_all[idx]
            if all(np.linalg.norm(pt - coords_all[s]) >= min_dist for s in selected):
                selected.append(int(idx))

    sel = np.array(selected, dtype=int)
    X_sel = X[sel]
    coords = coords_all[sel]

    # Build graph edges among selected digits using learned anisotropic sigma_opt
    solver = HarmonicSolver(sigma=sigma_opt)
    W_sel = solver.build_weight_matrix(X_sel, sigma=sigma_opt, k_neighbors=3, knn_symmetrization="union")

    fig, ax = plt.subplots(figsize=(9.5, 8.2), constrained_layout=True)
    ax.set_facecolor("#fcfcfc")

    # Draw weighted graph edges (ZGL Fig. 1 style)
    rows, cols = np.where(np.triu(W_sel > 0.0, k=1))
    w_vals = W_sel[rows, cols]
    w_max = float(np.max(w_vals)) if len(w_vals) > 0 else 1.0
    for r_i, c_i, w_v in zip(rows, cols, w_vals):
        lw = 0.6 + 1.8 * (w_v / max(w_max, 1e-12))
        ax.plot(
            [coords[r_i, 0], coords[c_i, 0]],
            [coords[r_i, 1], coords[c_i, 1]],
            color="#4a5568",
            linewidth=lw,
            alpha=0.55,
            zorder=1,
        )

    # Place actual 28x28 MNIST digit thumbnails at (x[p1], x[p2])
    for local_i, orig_idx in enumerate(sel):
        img = 1.0 - X[orig_idx].reshape(28, 28)  # dark ink on white background
        is_labeled = int(orig_idx) in L_set
        imagebox = OffsetImage(img, zoom=0.78 if is_labeled else 0.68, cmap="gray", norm=plt.Normalize(0.0, 1.0))
        bboxprops = (
            {"edgecolor": "#c0392b", "linewidth": 1.6, "facecolor": "white"}
            if is_labeled
            else {"edgecolor": "#cccccc", "linewidth": 0.6, "facecolor": "white"}
        )
        ab = AnnotationBbox(
            imagebox,
            (coords[local_i, 0], coords[local_i, 1]),
            frameon=True,
            pad=0.12 if is_labeled else 0.08,
            bboxprops=bboxprops,
            zorder=4 if is_labeled else 3,
        )
        ax.add_artist(ab)

        if is_labeled:
            ax.annotate(
                DIGIT_NAMES[int(y[orig_idx])],
                xy=(coords[local_i, 0], coords[local_i, 1]),
                xytext=(0, 18),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color="#991b1b",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.0},
                zorder=6,
            )

    pad = 0.10
    ax.set_xlim(coords[:, 0].min() - pad, coords[:, 0].max() + pad)
    ax.set_ylim(coords[:, 1].min() - pad, coords[:, 1].max() + pad)
    ax.set_xlabel(
        f"Pixel $p_1={p1}$ (row {p1//28}, col {p1%28}) — smallest $\\sigma_{{p_1}}={sigma_opt[p1]:.3f}$",
        fontsize=10.5,
    )
    ax.set_ylabel(
        f"Pixel $p_2={p2}$ (row {p2//28}, col {p2%28}) — 2nd smallest $\\sigma_{{p_2}}={sigma_opt[p2]:.3f}$",
        fontsize=10.5,
    )
    ax.set_title(
        "MNIST 10-Class Graph on the 2 Most Important Learned Pixels (Red Border = Labeled Seeds)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, alpha=0.25)

    out_stem = figures_dir / "phase7_mnist10_digit_graph"
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_stem}.png and .pdf")


def run_phase7_mnist_multiclass_sigma() -> None:
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    _compute_phase7_mnist10_sigma(metrics_dir)
    _plot_phase7_sigma_map(metrics_dir, figures_dir)
    _plot_phase7_digit_graph(metrics_dir, figures_dir)


if __name__ == "__main__":
    run_phase7_mnist_multiclass_sigma()
