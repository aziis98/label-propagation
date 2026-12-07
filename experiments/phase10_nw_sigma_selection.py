"""
Phase 10: Nadaraya-Watson Bandwidth (sigma) Selection via Exact LOOCV.

Evaluates Leave-One-Out Cross-Validation (LOOCV) on the labeled set L across 4 datasets
(Two Spirals, Two Moons, Concentric Circles, MNIST_bin) over 25 log-spaced scales
c = sigma / d_med in [0.02, 1.50] and multiple labeled budgets l.

Outputs:
  - results/metrics/phase10_nw_sigma_scan.csv
  - results/metrics/phase10_nw_sigma_summary.csv
  - results/figures/phase10_nw_sigma_curves.{png,pdf}
  - results/figures/phase10_nw_sigma_vs_l.{png,pdf}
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
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import load_dataset, sample_stratified_split
from src.experiment_utils import cached_step, write_csv
from src.local_averaging import NadarayaWatsonClassifier

DATASET_SPECS: list[dict[str, Any]] = [
    {"name": "Two Spirals", "key": "spirals", "n": 400, "zgl_factor": 0.15, "l_grid": [8, 16, 32, 64], "ref_l": 32},
    {"name": "Two Moons", "key": "moons", "n": 400, "zgl_factor": 0.25, "l_grid": [8, 16, 32, 64], "ref_l": 16},
    {"name": "Concentric Circles", "key": "circles", "n": 400, "zgl_factor": 0.25, "l_grid": [8, 16, 32, 64], "ref_l": 16},
    {"name": "MNIST_bin (1 vs 2)", "key": "mnist", "n": 2000, "zgl_factor": 0.50, "l_grid": [16, 32, 64, 128, 256], "ref_l": 64},
]

C_GRID = np.geomspace(0.02, 1.50, 25)


@cached_step("Phase 10a (Compute NW LOOCV Sigma Selection)")
def _compute_phase10(metrics_dir: Path, n_trials: int = 10, seed: int = 42) -> None:
    print("=" * 90)
    print("PHASE 10: Nadaraya-Watson Bandwidth (sigma) Selection via Exact LOOCV")
    print("=" * 90)

    scan_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    classes = np.array([0, 1], dtype=int)

    for spec in DATASET_SPECS:
        name = spec["name"]
        X, y, d_med = load_dataset(spec["key"], n_samples=spec["n"], seed=seed)
        sigma_grid = C_GRID * d_med
        sigma_zgl = spec["zgl_factor"] * d_med
        print(f"\n--- {name} (n={len(y)}, d_med={d_med:.4f}, sigma_ZGL={sigma_zgl:.4f}) ---")

        for l_val in tqdm(spec["l_grid"], desc=f"Phase 10 | {name}", leave=False):
            loo_loss_mat = np.zeros((n_trials, len(C_GRID)), dtype=np.float64)
            loo_acc_mat = np.zeros((n_trials, len(C_GRID)), dtype=np.float64)
            test_acc_mat = np.zeros((n_trials, len(C_GRID)), dtype=np.float64)

            sel_sigmas, sel_accs, zgl_accs, oracle_sigmas, oracle_accs = [], [], [], [], []

            for t in range(n_trials):
                s = seed + t * 1000 + l_val
                L_idx, U_idx = sample_stratified_split(y, l=l_val, u=None, seed=s)
                X_L, y_L = X[L_idx], y[L_idx]
                X_U, y_U = X[U_idx], y[U_idx]

                loo = NadarayaWatsonClassifier.select_sigma_loocv(
                    X_L, y_L, sigma_grid, criterion="log_loss", classes=classes
                )
                loo_loss_mat[t] = loo["loo_log_loss"]
                loo_acc_mat[t] = loo["loo_acc"]

                for j, sig in enumerate(sigma_grid):
                    pred = NadarayaWatsonClassifier(sigma=float(sig)).predict_from_split(
                        X_L, y_L, X_U, decision_rule="thresh", classes=classes
                    )
                    test_acc_mat[t, j] = float(accuracy_score(y_U, pred))

                best_j = int(loo["best_idx"])
                sel_sigmas.append(float(sigma_grid[best_j]))
                sel_accs.append(float(test_acc_mat[t, best_j]))

                ora_j = int(np.argmax(test_acc_mat[t]))
                oracle_sigmas.append(float(sigma_grid[ora_j]))
                oracle_accs.append(float(test_acc_mat[t, ora_j]))

                pred_zgl = NadarayaWatsonClassifier(sigma=sigma_zgl).predict_from_split(
                    X_L, y_L, X_U, decision_rule="thresh", classes=classes
                )
                zgl_accs.append(float(accuracy_score(y_U, pred_zgl)))

            for j, (c_val, sig_val) in enumerate(zip(C_GRID, sigma_grid)):
                scan_rows.append({
                    "dataset": name,
                    "l": l_val,
                    "c": float(c_val),
                    "sigma": float(sig_val),
                    "loo_log_loss_mean": float(np.mean(loo_loss_mat[:, j])),
                    "loo_acc_mean": float(np.mean(loo_acc_mat[:, j])),
                    "test_acc_mean": float(np.mean(test_acc_mat[:, j])),
                    "test_acc_std": float(np.std(test_acc_mat[:, j])),
                })

            row_sum = {
                "dataset": name,
                "l": l_val,
                "d_med": float(d_med),
                "sigma_zgl": float(sigma_zgl),
                "sigma_loo_mean": float(np.mean(sel_sigmas)),
                "sigma_loo_std": float(np.std(sel_sigmas)),
                "c_loo_mean": float(np.mean(sel_sigmas) / d_med),
                "sigma_oracle_mean": float(np.mean(oracle_sigmas)),
                "acc_zgl_mean": float(np.mean(zgl_accs)),
                "acc_zgl_std": float(np.std(zgl_accs)),
                "acc_loo_mean": float(np.mean(sel_accs)),
                "acc_loo_std": float(np.std(sel_accs)),
                "acc_oracle_mean": float(np.mean(oracle_accs)),
                "delta_loo_vs_zgl": float(np.mean(sel_accs) - np.mean(zgl_accs)),
            }
            summary_rows.append(row_sum)
            print(
                f"  l={l_val:3d} | c_LOO*={row_sum['c_loo_mean']:.3f} (sigma={row_sum['sigma_loo_mean']:.3f}) "
                f"| NW(ZGL): {row_sum['acc_zgl_mean']*100:5.1f}% "
                f"-> NW(LOOCV): {row_sum['acc_loo_mean']*100:5.1f}% "
                f"(Oracle: {row_sum['acc_oracle_mean']*100:5.1f}%)"
            )

    write_csv(metrics_dir / "phase10_nw_sigma_scan.csv", list(scan_rows[0].keys()), scan_rows)
    write_csv(metrics_dir / "phase10_nw_sigma_summary.csv", list(summary_rows[0].keys()), summary_rows)
    print(f"\n[OK] Saved phase10_nw_sigma_scan.csv and phase10_nw_sigma_summary.csv")


@cached_step("Phase 10b (Plot NW Sigma Selection Curves)")
def _plot_phase10_curves(metrics_dir: Path, figures_dir: Path) -> None:
    print("\n[Figure 1/2] Generating phase10_nw_sigma_curves.{png,pdf}...")
    with open(metrics_dir / "phase10_nw_sigma_scan.csv", newline="", encoding="utf-8") as f:
        scan_rows = list(csv.DictReader(f))
    with open(metrics_dir / "phase10_nw_sigma_summary.csv", newline="", encoding="utf-8") as f:
        sum_rows = list(csv.DictReader(f))

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), constrained_layout=True)
    for ax, spec in zip(axes.flatten(), DATASET_SPECS):
        name = spec["name"]
        ref_l = spec["ref_l"]
        sub = sorted(
            [r for r in scan_rows if r["dataset"] == name and int(r["l"]) == ref_l],
            key=lambda r: float(r["c"]),
        )
        cs = np.array([float(r["c"]) for r in sub])
        test_m = np.array([float(r["test_acc_mean"]) * 100.0 for r in sub])
        test_s = np.array([float(r["test_acc_std"]) * 100.0 for r in sub])
        loo_acc = np.array([float(r["loo_acc_mean"]) * 100.0 for r in sub])

        s_row = next(r for r in sum_rows if r["dataset"] == name and int(r["l"]) == ref_l)
        c_loo = float(s_row["c_loo_mean"])
        c_zgl = spec["zgl_factor"]

        ax.plot(cs, test_m, "o-", color="#1e3a8a", lw=2.2, ms=4.5, label="Test Acc on $U$ (%)")
        ax.fill_between(cs, test_m - test_s, test_m + test_s, color="#1e3a8a", alpha=0.12)
        ax.plot(cs, loo_acc, "s--", color="#d97706", lw=1.7, ms=3.8, label="LOO Acc on $L$ (%)")

        ax.axvline(c_loo, color="#2a9d8f", ls="-", lw=2.0, label=f"LOOCV $c^* = {c_loo:.2f}$")
        ax.axvline(c_zgl, color="#c0392b", ls=":", lw=1.8, label=f"Fixed ZGL $c = {c_zgl:.2f}$")

        ax.set_xscale("log")
        ax.set_xlabel(r"Bandwidth factor $c = \sigma / d_{\mathrm{med}}$ (log scale)", fontsize=10)
        ax.set_ylabel("Accuracy (%)", fontsize=10)
        ax.set_title(
            f"{name} ($l={ref_l}$): NW(LOOCV)={float(s_row['acc_loo_mean'])*100:.1f}% vs Fixed={float(s_row['acc_zgl_mean'])*100:.1f}%",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.grid(True, alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower left", fontsize=8.3, frameon=True, framealpha=0.9)

    fig.suptitle(
        "Nadaraya-Watson Bandwidth Selection via Exact LOOCV (Test Acc vs. LOO Acc)",
        fontsize=12.5,
        fontweight="bold",
    )
    out_stem = figures_dir / "phase10_nw_sigma_curves"
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_stem}.png and .pdf")


@cached_step("Phase 10c (Plot Optimal NW Sigma & Accuracy vs l)")
def _plot_phase10_vs_l(metrics_dir: Path, figures_dir: Path) -> None:
    print("[Figure 2/2] Generating phase10_nw_sigma_vs_l.{png,pdf}...")
    with open(metrics_dir / "phase10_nw_sigma_summary.csv", newline="", encoding="utf-8") as f:
        sum_rows = list(csv.DictReader(f))

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6), constrained_layout=True)
    for col_idx, spec in enumerate(DATASET_SPECS):
        name = spec["name"]
        sub = sorted([r for r in sum_rows if r["dataset"] == name], key=lambda r: int(r["l"]))
        ls = np.array([int(r["l"]) for r in sub], dtype=float)
        c_loo = np.array([float(r["c_loo_mean"]) for r in sub])
        c_std = np.array([float(r["sigma_loo_std"]) / float(r["d_med"]) for r in sub])
        acc_loo = np.array([float(r["acc_loo_mean"]) * 100.0 for r in sub])
        acc_zgl = np.array([float(r["acc_zgl_mean"]) * 100.0 for r in sub])
        acc_ora = np.array([float(r["acc_oracle_mean"]) * 100.0 for r in sub])

        # Row 0: selected c* = sigma_LOO / d_med vs l
        ax_top = axes[0, col_idx]
        ax_top.plot(ls, c_loo, "o-", color="#2a9d8f", lw=2.0, ms=5, label=r"LOOCV $c^*$")
        ax_top.fill_between(ls, np.maximum(c_loo - c_std, 0.01), c_loo + c_std, color="#2a9d8f", alpha=0.15)
        ax_top.axhline(spec["zgl_factor"], color="#c0392b", ls=":", lw=1.6, label=f"Fixed ZGL ($c={spec['zgl_factor']:.2f}$)")
        ax_top.set_xscale("log", base=2)
        ax_top.set_xticks(spec["l_grid"])
        ax_top.set_xticklabels([str(v) for v in spec["l_grid"]])
        ax_top.set_title(name, fontsize=10.8, fontweight="bold")
        if col_idx == 0:
            ax_top.set_ylabel(r"Selected $c^* = \sigma^* / d_{\mathrm{med}}$", fontsize=9.8)
        ax_top.grid(True, alpha=0.28)
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)
        if col_idx == 0:
            ax_top.legend(loc="upper right", fontsize=8.0)

        # Row 1: NW(LOOCV) vs NW(Fixed ZGL) vs Oracle
        ax_bot = axes[1, col_idx]
        ax_bot.plot(ls, acc_loo, "o-", color="#1e3a8a", lw=2.1, ms=5, label="NW (LOOCV $\\sigma^*$)")
        ax_bot.plot(ls, acc_zgl, "s--", color="#d97706", lw=1.8, ms=4.5, label="NW (Fixed ZGL $\\sigma$)")
        ax_bot.plot(ls, acc_ora, "^:", color="#64748b", lw=1.4, ms=4.0, label="NW (Oracle $\\sigma$)")
        ax_bot.set_xscale("log", base=2)
        ax_bot.set_xticks(spec["l_grid"])
        ax_bot.set_xticklabels([str(v) for v in spec["l_grid"]])
        ax_bot.set_xlabel(r"Labeled points $l$ ($\log_2$ scale)", fontsize=9.5)
        if col_idx == 0:
            ax_bot.set_ylabel("Test Accuracy on $U$ (%)", fontsize=9.8)
        ax_bot.grid(True, alpha=0.28)
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)
        if col_idx == 0:
            ax_bot.legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        "Optimal Nadaraya-Watson Bandwidth $c^*(l)$ & Accuracy Gain over Fixed ZGL $\\sigma$",
        fontsize=12.5,
        fontweight="bold",
    )
    out_stem = figures_dir / "phase10_nw_sigma_vs_l"
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_stem}.png and .pdf")


def run_phase10_nw_sigma_selection() -> None:
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    _compute_phase10(metrics_dir)
    _plot_phase10_curves(metrics_dir, figures_dir)
    _plot_phase10_vs_l(metrics_dir, figures_dir)


if __name__ == "__main__":
    run_phase10_nw_sigma_selection()
