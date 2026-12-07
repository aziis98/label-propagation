"""Generate minimal illustration figures for the Introduction slides."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import make_two_spirals


def make_ssl_spirals_figure(out_dir: Path) -> Path:
    """Minimal Two-Spirals SSL diagram: many gray unlabeled dots, a few colored stars."""
    X, y = make_two_spirals(n_samples=320, noise=0.32, seed=42)

    # Pick 3 well-spaced labeled points per spiral (inner, middle, outer radius)
    r = np.linalg.norm(X, axis=1)
    L_idx_list: list[int] = []
    for cls in (0, 1):
        cls_idx = np.flatnonzero(y == cls)
        order = cls_idx[np.argsort(r[cls_idx])]
        picks = [order[int(len(order) * q)] for q in (0.12, 0.52, 0.88)]
        L_idx_list.extend(int(p) for p in picks)

    L_mask = np.zeros(len(X), dtype=bool)
    L_mask[L_idx_list] = True
    U_mask = ~L_mask

    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    # Unlabeled points U
    ax.scatter(
        X[U_mask, 0],
        X[U_mask, 1],
        s=22,
        color="#9ca3af",
        alpha=0.72,
        edgecolors="none",
        label=r"Unlabeled ($U$)",
        zorder=2,
    )

    # Labeled points L (stars)
    L0 = L_mask & (y == 0)
    L1 = L_mask & (y == 1)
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

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "intro_ssl_spirals.png"
    pdf_path = out_dir / "intro_ssl_spirals.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06, transparent=True)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06, transparent=True)
    plt.close(fig)
    print(f"[OK] Saved {png_path} and {pdf_path}")
    return png_path


if __name__ == "__main__":
    make_ssl_spirals_figure(PROJECT_ROOT / "presentation" / "figures")
