"""Generate minimal illustration figures for the Introduction slides."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import Voronoi, voronoi_plot_2d
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import make_two_spirals
from src.harmonic_solver import HarmonicSolver
from src.local_averaging import KNNLocalAverageClassifier


BLUE = "#1d4ed8"
RED = "#dc2626"
DIV_CMAP = LinearSegmentedColormap.from_list(
    "blue_white_red", ["#1d4ed8", "#60a5fa", "#f1f5f9", "#f87171", "#dc2626"]
)


def _load_intro_spiral() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return consistent Two-Spirals coordinates, labels, and labeled mask."""
    X, y = make_two_spirals(n_samples=320, noise=0.32, seed=42)
    r = np.linalg.norm(X, axis=1)
    L_idx_list: list[int] = []
    for cls in (0, 1):
        cls_idx = np.flatnonzero(y == cls)
        order = cls_idx[np.argsort(r[cls_idx])]
        picks = [order[int(len(order) * q)] for q in (0.08, 0.28, 0.50, 0.72, 0.92)]
        L_idx_list.extend(int(p) for p in picks)

    L_mask = np.zeros(len(X), dtype=bool)
    L_mask[L_idx_list] = True
    return X, y, L_mask


def _add_graph_edges(
    ax: plt.Axes,
    X: np.ndarray,
    sigma: float = 3.0,
    min_weight: float = 0.026,
    alpha_scale: float = 1.0,
) -> None:
    """Draw distance-induced Gaussian RBF edges weighted by w_ij."""
    sq_dists = cdist(X, X, metric="sqeuclidean")
    W = np.exp(-sq_dists / (sigma ** 2))
    np.fill_diagonal(W, 0.0)
    iu, ju = np.triu_indices(len(X), k=1)
    weights = W[iu, ju]
    keep = weights >= min_weight
    iu, ju, weights = iu[keep], ju[keep], weights[keep]

    order = np.argsort(weights)
    iu, ju, weights = iu[order], ju[order], weights[order]

    segments = np.stack([X[iu], X[ju]], axis=1)
    w_norm = (weights - min_weight) / max(1.0 - min_weight, 1e-12)
    rgba = np.zeros((len(weights), 4), dtype=float)
    rgba[:, :3] = (0.45, 0.50, 0.57)
    rgba[:, 3] = (0.07 + 0.36 * (w_norm ** 1.1)) * alpha_scale
    lws = 0.35 + 0.95 * w_norm

    lc = LineCollection(segments, colors=rgba, linewidths=lws, zorder=1)
    ax.add_collection(lc)


def _style_spiral_axes(ax: plt.Axes, X: np.ndarray, pad: float = 1.4) -> None:
    ax.set_xlim(X[:, 0].min() - pad, X[:, 0].max() + pad)
    ax.set_ylim(X[:, 1].min() - pad, X[:, 1].max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _draw_stars(ax: plt.Axes, X: np.ndarray, y: np.ndarray, L_mask: np.ndarray) -> None:
    L0 = L_mask & (y == 0)
    L1 = L_mask & (y == 1)
    ax.scatter(
        X[L0, 0], X[L0, 1], s=405, marker="*", color=BLUE,
        edgecolors="#eff6ff", linewidths=1.8, label=r"Labeled $L$ ($y=0$)", zorder=5,
    )
    ax.scatter(
        X[L1, 0], X[L1, 1], s=405, marker="*", color=RED,
        edgecolors="#fef2f2", linewidths=1.8, label=r"Labeled $L$ ($y=1$)", zorder=5,
    )


def _draw_spiral_base(
    ax: plt.Axes,
    X: np.ndarray,
    y: np.ndarray,
    L_mask: np.ndarray,
    show_graph: bool = False,
) -> None:
    """Draw the minimal spiral scatter (and optionally its RBF distance-induced graph)."""
    U_mask = ~L_mask
    if show_graph:
        _add_graph_edges(ax, X)

    ax.scatter(
        X[U_mask, 0], X[U_mask, 1], s=22, color="#6b7280", alpha=0.78,
        edgecolors="white", linewidths=0.25, label=r"Unlabeled ($U$)", zorder=3,
    )
    _draw_stars(ax, X, y, L_mask)
    _style_spiral_axes(ax, X)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        frameon=False,
        fontsize=8.2,
        handletextpad=0.25,
        columnspacing=0.9,
        markerscale=0.58,
    )


def make_ssl_spirals_figures(out_dir: Path) -> None:
    """Generate ground-truth spiral, plain SSL spiral, and distance-induced graph spiral."""
    X, y, L_mask = _load_intro_spiral()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Ground-truth spiral (all points colored blue / red)
    fig, ax = plt.subplots(figsize=(4.4, 4.6))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.10)
    ax.scatter(
        X[y == 0, 0], X[y == 0, 1], s=22, color=BLUE, alpha=0.85,
        edgecolors="white", linewidths=0.25, label=r"Class 0 ($y=0$)", zorder=3,
    )
    ax.scatter(
        X[y == 1, 0], X[y == 1, 1], s=22, color=RED, alpha=0.85,
        edgecolors="white", linewidths=0.25, label=r"Class 1 ($y=1$)", zorder=3,
    )
    _style_spiral_axes(ax, X)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        frameon=False,
        fontsize=8.2,
        handletextpad=0.25,
        columnspacing=1.2,
        markerscale=1.1,
    )
    fig.savefig(out_dir / "intro_ssl_spirals_truth.png", dpi=300, transparent=True)
    fig.savefig(out_dir / "intro_ssl_spirals_truth.pdf", transparent=True)
    plt.close(fig)
    print(f"[OK] Saved {out_dir / 'intro_ssl_spirals_truth'}.{{png,pdf}}")

    # 2) Plain SSL spiral and 3) Distance-induced graph spiral
    for name, show_graph in [
        ("intro_ssl_spirals", False),
        ("intro_ssl_spirals_graph", True),
    ]:
        fig, ax = plt.subplots(figsize=(4.4, 4.6))
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")
        fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.10)
        _draw_spiral_base(ax, X, y, L_mask, show_graph=show_graph)

        fig.savefig(out_dir / f"{name}.png", dpi=300, transparent=True)
        fig.savefig(out_dir / f"{name}.pdf", transparent=True)
        plt.close(fig)
        print(f"[OK] Saved {out_dir / name}.{{png,pdf}}")


def make_intuition_figures(out_dir: Path) -> None:
    """Generate side-by-side Method Intuition figures with continuous [0, 1] coloring."""
    X, y, L_mask = _load_intro_spiral()
    L_idx = np.flatnonzero(L_mask)
    U_idx = np.flatnonzero(~L_mask)
    X_L, y_L = X[L_idx], y[L_idx]
    X_U, y_U = X[U_idx], y[U_idx]
    classes = np.array([0, 1], dtype=int)

    pad = 1.4
    x_min, x_max = X[:, 0].min() - pad, X[:, 0].max() + pad
    y_min, y_max = X[:, 1].min() - pad, X[:, 1].max() + pad

    def _add_bottom_colorbar(fig: plt.Figure, mappable: plt.cm.ScalarMappable, label: str) -> None:
        cax = fig.add_axes([0.18, 0.085, 0.64, 0.026])
        cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal", ticks=[0.0, 0.5, 1.0])
        cbar.ax.set_xticklabels(["0", "0.5", "1"], fontsize=8.0)
        cbar.set_label(label, fontsize=8.5, labelpad=3)
        cbar.outline.set_linewidth(0.5)
        cbar.outline.set_edgecolor("#94a3b8")

    # 1) Supervised 1-NN (Euclidean Voronoi)
    knn = KNNLocalAverageClassifier(k=1, weights="uniform")
    y_pred_knn = knn.predict_from_split(X_L, y_L, X_U)
    acc_knn = accuracy_score(y_U, y_pred_knn) * 100.0

    gx, gy = np.meshgrid(np.linspace(x_min, x_max, 260), np.linspace(y_min, y_max, 260))
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])
    grid_pred = knn.predict_from_split(X_L, y_L, grid_pts).reshape(gx.shape)

    fig, ax = plt.subplots(figsize=(4.4, 5.0))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.16)

    ax.contourf(gx, gy, grid_pred, levels=[-0.5, 0.5, 1.5], colors=["#dbeafe", "#fee2e2"], alpha=0.55, zorder=0)
    voronoi_plot_2d(
        Voronoi(X_L), ax=ax, show_vertices=False, show_points=False,
        line_colors="#64748b", line_width=0.75, line_alpha=0.28,
    )
    ax.contour(gx, gy, grid_pred, levels=[0.5], colors=["#475569"], linestyles="--", linewidths=1.1, zorder=2)

    u_colors = np.where(y_pred_knn == 0, BLUE, RED)
    ax.scatter(X_U[:, 0], X_U[:, 1], s=24, c=u_colors, alpha=0.84, edgecolors="white", linewidths=0.25, zorder=3)
    _draw_stars(ax, X, y, L_mask)
    _style_spiral_axes(ax, X, pad=pad)
    ax.set_title(f"Supervised Only (1-NN on $L$) — {acc_knn:.0f}% acc", fontsize=10.2, fontweight="bold", pad=8)

    fig.savefig(out_dir / "intro_intuition_euclidean.png", dpi=300, transparent=True)
    fig.savefig(out_dir / "intro_intuition_euclidean.pdf", transparent=True)
    plt.close(fig)
    print(f"[OK] Saved intro_intuition_euclidean (acc={acc_knn:.1f}%)")

    # 2) Harmonic Label Propagation on the similarity graph (continuous [0, 1] field)
    solver = HarmonicSolver(sigma=2.2, epsilon_reg=1e-10)
    W = solver.build_weight_matrix(X)
    F_L = np.zeros((len(L_idx), 2), dtype=np.float64)
    F_L[y_L == 0, 0] = 1.0
    F_L[y_L == 1, 1] = 1.0
    F_U = solver.solve_harmonic(W, L_idx, U_idx, F_L)
    f_prob = np.clip(F_U[:, 1], 0.0, 1.0)
    acc_harm = accuracy_score(y_U, (f_prob >= 0.5).astype(int)) * 100.0

    fig, ax = plt.subplots(figsize=(4.4, 5.0))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.16)

    _add_graph_edges(ax, X, alpha_scale=0.85)
    sc_right = ax.scatter(
        X_U[:, 0], X_U[:, 1], s=26, c=f_prob, cmap=DIV_CMAP, vmin=0.0, vmax=1.0,
        alpha=0.95, edgecolors="#334155", linewidths=0.30, zorder=3,
    )
    _draw_stars(ax, X, y, L_mask)
    _style_spiral_axes(ax, X, pad=pad)
    ax.set_title(f"Harmonic Energy Minimization ($L \\cup U$) — {acc_harm:.0f}% acc", fontsize=9.4, fontweight="bold", pad=8)
    _add_bottom_colorbar(fig, sc_right, r"Harmonic function $f(x) \in [0, 1]$")

    fig.savefig(out_dir / "intro_intuition_harmonic.png", dpi=300, transparent=True)
    fig.savefig(out_dir / "intro_intuition_harmonic.pdf", transparent=True)
    plt.close(fig)
    print(f"[OK] Saved intro_intuition_harmonic (acc={acc_harm:.1f}%)")


if __name__ == "__main__":
    out = PROJECT_ROOT / "presentation" / "figures"
    make_ssl_spirals_figures(out)
    make_intuition_figures(out)
