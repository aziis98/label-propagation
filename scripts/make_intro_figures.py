"""Generate minimal illustration figures for the Introduction slides."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import make_two_spirals


def _load_intro_spiral() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return consistent Two-Spirals coordinates, labels, and labeled mask."""
    X, y = make_two_spirals(n_samples=320, noise=0.32, seed=42)
    r = np.linalg.norm(X, axis=1)
    L_idx_list: list[int] = []
    for cls in (0, 1):
        cls_idx = np.flatnonzero(y == cls)
        order = cls_idx[np.argsort(r[cls_idx])]
        picks = [order[int(len(order) * q)] for q in (0.12, 0.52, 0.88)]
        L_idx_list.extend(int(p) for p in picks)

    L_mask = np.zeros(len(X), dtype=bool)
    L_mask[L_idx_list] = True
    return X, y, L_mask


def _draw_spiral_base(
    ax: plt.Axes,
    X: np.ndarray,
    y: np.ndarray,
    L_mask: np.ndarray,
    show_graph: bool = False,
    sigma: float = 3.2,
    min_weight: float = 0.015,
) -> None:
    """Draw the minimal spiral scatter (and optionally its RBF distance-induced graph)."""
    U_mask = ~L_mask
    L0 = L_mask & (y == 0)
    L1 = L_mask & (y == 1)

    if show_graph:
        sq_dists = cdist(X, X, metric="sqeuclidean")
        W = np.exp(-sq_dists / (sigma ** 2))
        np.fill_diagonal(W, 0.0)
        iu, ju = np.triu_indices(len(X), k=1)
        weights = W[iu, ju]
        keep = weights >= min_weight
        iu, ju, weights = iu[keep], ju[keep], weights[keep]

        # Sort weakest-first so stronger edges render cleanly on top
        order = np.argsort(weights)
        iu, ju, weights = iu[order], ju[order], weights[order]

        segments = np.stack([X[iu], X[ju]], axis=1)
        # Map weight in [min_weight, 1] to alpha and linewidth
        w_norm = (weights - min_weight) / max(1.0 - min_weight, 1e-12)
        rgba = np.zeros((len(weights), 4), dtype=float)
        rgba[:, :3] = (0.45, 0.50, 0.57)  # softer slate gray (#738091)
        rgba[:, 3] = 0.07 + 0.36 * (w_norm ** 1.1)
        lws = 0.35 + 0.95 * w_norm

        lc = LineCollection(segments, colors=rgba, linewidths=lws, zorder=1)
        ax.add_collection(lc)

    # Unlabeled points U (identical styling across overlays for zero-jitter transitions)
    ax.scatter(
        X[U_mask, 0],
        X[U_mask, 1],
        s=22,
        color="#6b7280",
        alpha=0.78,
        edgecolors="white",
        linewidths=0.25,
        label=r"Unlabeled ($U$)",
        zorder=3,
    )

    # Labeled points L (stars)
    ax.scatter(
        X[L0, 0],
        X[L0, 1],
        s=270,
        marker="*",
        color="#1d4ed8",
        edgecolors="white",
        linewidths=0.9,
        label=r"Labeled $L$ ($y=0$)",
        zorder=5,
    )
    ax.scatter(
        X[L1, 0],
        X[L1, 1],
        s=270,
        marker="*",
        color="#dc2626",
        edgecolors="white",
        linewidths=0.9,
        label=r"Labeled $L$ ($y=1$)",
        zorder=5,
    )

    pad = 1.4
    ax.set_xlim(X[:, 0].min() - pad, X[:, 0].max() + pad)
    ax.set_ylim(X[:, 1].min() - pad, X[:, 1].max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        frameon=False,
        fontsize=8.2,
        handletextpad=0.25,
        columnspacing=0.9,
        markerscale=0.75,
    )


def make_ssl_spirals_figures(out_dir: Path) -> tuple[Path, Path]:
    """Generate both the plain SSL spiral and the distance-induced graph spiral."""
    X, y, L_mask = _load_intro_spiral()
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[Path] = []
    for name, show_graph in [
        ("intro_ssl_spirals", False),
        ("intro_ssl_spirals_graph", True),
    ]:
        fig, ax = plt.subplots(figsize=(4.4, 4.6))
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")
        fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.10)
        _draw_spiral_base(ax, X, y, L_mask, show_graph=show_graph)

        png_path = out_dir / f"{name}.png"
        pdf_path = out_dir / f"{name}.pdf"
        fig.savefig(png_path, dpi=300, transparent=True)
        fig.savefig(pdf_path, transparent=True)
        plt.close(fig)
        print(f"[OK] Saved {png_path} and {pdf_path}")
        outputs.append(png_path)

    return outputs[0], outputs[1]


if __name__ == "__main__":
    make_ssl_spirals_figures(PROJECT_ROOT / "presentation" / "figures")
