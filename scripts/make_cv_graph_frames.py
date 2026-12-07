"""Generate 4 pixel-aligned frames illustrating Transductive 3-Fold Cross-Validation on a graph.

Frame 1: Full graph V = L U U (6 labeled stars: 3 blue, 3 red; 20 unlabeled gray nodes).
Frame 2: Fold 1 — 2 labeled nodes masked as validation (unlabeled, all edges kept intact).
Frame 3: Fold 2 — next 2 labeled nodes masked as validation (all edges kept intact).
Frame 4: Fold 3 — last 2 labeled nodes masked as validation (all edges kept intact).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BLUE = "#1d4ed8"
RED = "#dc2626"
AMBER = "#d97706"


def _build_random_two_cluster_graph(seed: int = 19) -> tuple[np.ndarray, np.ndarray, list[list[int]], np.ndarray]:
    """Build a clean, well-spaced 26-node geometric random graph with 3 stratified folds of L."""
    rng = np.random.default_rng(seed)

    # Rejection-sample well-separated nodes in two clusters
    def sample_cluster(center: tuple[float, float], count: int, min_dist: float = 0.42) -> np.ndarray:
        pts: list[np.ndarray] = []
        while len(pts) < count:
            cand = np.array(center) + rng.normal(0.0, [0.58, 0.55], size=2)
            if all(np.linalg.norm(cand - p) >= min_dist for p in pts):
                pts.append(cand)
        return np.vstack(pts)

    X0 = sample_cluster((-1.25, 0.0), 13)
    X1 = sample_cluster((1.25, 0.0), 13)
    X = np.vstack([X0, X1])
    y = np.hstack([np.zeros(13, dtype=int), np.ones(13, dtype=int)])

    # Pick 3 well-spaced labeled nodes per cluster (top, middle, bottom)
    L0 = list(np.argsort(X0[:, 1])[[1, 6, 11]])
    L1 = list(13 + np.argsort(X1[:, 1])[[1, 6, 11]])
    folds = [[int(L0[k]), int(L1[k])] for k in range(3)]

    # Build geometric similarity graph (RBF weights)
    D = cdist(X, X, metric="euclidean")
    sigma = 0.85
    W = np.exp(-(D ** 2) / (sigma ** 2))
    np.fill_diagonal(W, 0.0)
    return X, y, folds, W


def make_cv_graph_frames(out_dir: Path) -> list[Path]:
    X, y, folds, W = _build_random_two_cluster_graph()
    L_all = [idx for fold in folds for idx in fold]
    L_set = set(L_all)
    U_idx = [i for i in range(len(X)) if i not in L_set]

    iu, ju = np.triu_indices(len(X), k=1)
    weights = W[iu, ju]
    keep = weights >= 0.12
    iu, ju, weights = iu[keep], ju[keep], weights[keep]
    order = np.argsort(weights)
    iu, ju, weights = iu[order], ju[order], weights[order]
    segments = np.stack([X[iu], X[ju]], axis=1)
    w_norm = (weights - 0.12) / (1.0 - 0.12)
    edge_rgba = np.zeros((len(weights), 4), dtype=float)
    edge_rgba[:, :3] = (0.39, 0.45, 0.54)
    edge_rgba[:, 3] = 0.18 + 0.52 * w_norm
    edge_lw = 0.7 + 1.5 * w_norm

    pad = 0.45
    xlim = (X[:, 0].min() - pad, X[:, 0].max() + pad)
    ylim = (X[:, 1].min() - pad, X[:, 1].max() + pad)

    out_dir.mkdir(parents=True, exist_ok=True)
    saved_pngs: list[Path] = []

    frame_specs = [
        (1, None, r"Full Graph $G = (L \cup U, W)$ — 6 Labeled Seeds"),
        (2, 0, r"Fold 1: Mask $L_{\mathrm{val}}$ as Unlabeled (Graph Intact)"),
        (3, 1, r"Fold 2: Mask $L_{\mathrm{val}}$ as Unlabeled (Graph Intact)"),
        (4, 2, r"Fold 3: Mask $L_{\mathrm{val}}$ as Unlabeled (Graph Intact)"),
    ]

    for f_idx, val_fold_idx, title in frame_specs:
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")
        fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.14)

        # Graph edges (identical across all 4 frames!)
        ax.add_collection(LineCollection(segments, colors=edge_rgba, linewidths=edge_lw, zorder=1))

        # Unlabeled nodes U
        ax.scatter(
            X[U_idx, 0], X[U_idx, 1], s=75, color="#cbd5e1",
            edgecolors="#64748b", linewidths=0.8, zorder=2,
        )

        val_set = set(folds[val_fold_idx]) if val_fold_idx is not None else set()
        train_0 = [i for i in L_all if y[i] == 0 and i not in val_set]
        train_1 = [i for i in L_all if y[i] == 1 and i not in val_set]
        val_nodes = list(val_set)

        # Clamped labeled stars
        if train_0:
            ax.scatter(
                X[train_0, 0], X[train_0, 1], s=360, marker="*", color=BLUE,
                edgecolors="#eff6ff", linewidths=1.4, zorder=5,
            )
        if train_1:
            ax.scatter(
                X[train_1, 0], X[train_1, 1], s=360, marker="*", color=RED,
                edgecolors="#fef2f2", linewidths=1.4, zorder=5,
            )

        # Masked validation nodes (treated as unlabeled, highlighted with dashed amber ring)
        if val_nodes:
            ax.scatter(
                X[val_nodes, 0], X[val_nodes, 1], s=340, marker="o",
                facecolors="#fef3c7", edgecolors=AMBER, linewidths=1.8, linestyle="--", zorder=4,
            )
            for idx in val_nodes:
                ax.text(
                    X[idx, 0], X[idx, 1], "?", ha="center", va="center",
                    fontsize=10.0, fontweight="bold", color="#92400e", zorder=6,
                )

        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=6)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

        legend_handles = [
            Line2D([0], [0], marker="*", color="w", markerfacecolor=BLUE, markersize=11, label=r"$L_{\mathrm{train}}$ ($y=0$)"),
            Line2D([0], [0], marker="*", color="w", markerfacecolor=RED, markersize=11, label=r"$L_{\mathrm{train}}$ ($y=1$)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#cbd5e1", markeredgecolor="#64748b", markersize=7, label=r"Unlabeled $U$"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#fef3c7", markeredgecolor=AMBER, markeredgewidth=1.4, markersize=8, label=r"Masked $L_{\mathrm{val}}$ (?)"),
        ]
        ax.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=4,
            frameon=False,
            fontsize=7.6,
            handletextpad=0.25,
            columnspacing=0.8,
        )

        png_path = out_dir / f"cv_transductive_frame_{f_idx}.png"
        pdf_path = out_dir / f"cv_transductive_frame_{f_idx}.pdf"
        fig.savefig(png_path, dpi=300, transparent=True)
        fig.savefig(pdf_path, transparent=True)
        plt.close(fig)
        saved_pngs.append(png_path)
        print(f"[OK] Saved {png_path} and {pdf_path}")

    return saved_pngs


if __name__ == "__main__":
    make_cv_graph_frames(PROJECT_ROOT / "results" / "figures")
