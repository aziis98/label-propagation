"""
Appendix 1: Binary Harmonic Benchmark on Geolife GPS Trajectories (Replica of Phase 1).

Dataset: Geolife_bin (n=2200, 1100 walk [0] vs 1100 car/bus [1], m=6, X_std), dense RBF.
Fixes sigma_fix = 0.50 * d_med (after pre-checking conditioning & deg_min > 0), saves
results/metrics/appendix_geolife_fixed_sigmas.json, and evaluates Thresh vs CMN across
10 trials in 3 settings:
  1. Geolife_bin (point-wise, l=10)
  2. Geolife_bin (point-wise, l=2)
  3. Geolife_bin (trajectory-wise, 3 traj/class) via sample_trajectory_split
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
import numpy as np
from sklearn.metrics import accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import (
    compute_median_distance,
    load_geolife,
    sample_stratified_split,
    sample_trajectory_split,
)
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


def _effective_cmn_threshold(f_u: np.ndarray, y_L: np.ndarray) -> float:
    l1 = float(np.sum(y_L == 1))
    l = float(len(y_L))
    q = (l1 + 1.0) / (l + 2.0)
    u = float(len(f_u))
    S = float(np.sum(f_u))
    num = (1.0 - q) * S
    den = num + q * (u - S)
    if den <= 0.0:
        return 0.5
    return float(np.clip(num / den, 0.0, 1.0))


@cached_step(
    outputs=[
        "results/metrics/appendix1_geolife_summary.csv",
        "results/metrics/appendix_geolife_fixed_sigmas.json",
        "results/figures/appendix1_geolife_potential_hist.png",
        "results/figures/appendix1_geolife_potential_hist.pdf",
        "results/figures/appendix1_geolife_potential_map.png",
        "results/figures/appendix1_geolife_potential_map.pdf",
    ],
    name="Appendix 1 (Geolife Binary)",
)
def run_appendix1_geolife_binary() -> list[dict[str, Any]]:
    t_start = time.perf_counter()
    print("=" * 92)
    print("APPENDIX 1: Binary Harmonic Benchmark on Geolife_bin (Thresh vs CMN)")
    print("=" * 92)

    data = load_geolife(task="binary", n_samples=2200, standardize=True, seed=42)
    X = data["X_std"]
    X_raw = data["X_raw"]
    y = data["y"]
    traj_id = data["traj_id"]
    n = len(y)

    d_med = compute_median_distance(X, max_samples=2200, seed=42)
    factor = 0.50
    sigma_fix = float(factor * d_med)

    # Pre-check graph degree and Laplacian conditioning (without using test labels)
    solver_check = HarmonicSolver(sigma=sigma_fix, k_neighbors=None, solver_type="cholesky")
    W_full = solver_check.build_weight_matrix(X)
    degs = np.sum(W_full, axis=1)
    deg_min = float(np.min(degs))
    L0, U0 = sample_stratified_split(y, l=10, u=None, seed=42)
    F_L0 = np.column_stack([(y[L0] == 0).astype(float), (y[L0] == 1).astype(float)])
    _ = solver_check.solve_harmonic(W_full, L0, U0, F_L0, compute_cond=True)
    cond0 = float(solver_check.cond_number_)
    print(f"  d_med = {d_med:.4f} | factor = {factor:.2f} -> sigma_fix = {sigma_fix:.4f}")
    print(f"  Pre-check (Trial 0, l=10): deg_min = {deg_min:.3e}, cond(Delta_UU) = {cond0:.2f}")
    if deg_min <= 0.0 or not np.isfinite(cond0) or cond0 > 1e14:
        factor = 0.70
        sigma_fix = float(factor * d_med)
        solver_check = HarmonicSolver(sigma=sigma_fix, k_neighbors=None, solver_type="cholesky")
        W_full = solver_check.build_weight_matrix(X)
        print(f"  [Fallback] Adjusted factor to {factor:.2f} -> sigma_fix = {sigma_fix:.4f}")

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    fixed_sigmas_path = metrics_dir / "appendix_geolife_fixed_sigmas.json"
    fixed_sigmas = {
        "Geolife_bin": {
            "d_med": float(d_med),
            "factor": float(factor),
            "sigma": float(sigma_fix),
            "deg_min": float(np.min(np.sum(W_full, axis=1))),
            "cond_trial0_l10": float(cond0),
        }
    }
    with open(fixed_sigmas_path, "w", encoding="utf-8") as f:
        json.dump(fixed_sigmas, f, indent=2)
    print(f"  Saved {fixed_sigmas_path}")

    n_trials = 10
    configs = [
        {"name": "Geolife_bin (point-wise, l=10)", "split_mode": "point-wise", "l": 10},
        {"name": "Geolife_bin (point-wise, l=2)", "split_mode": "point-wise", "l": 2},
        {"name": "Geolife_bin (trajectory-wise, 3 traj/class)", "split_mode": "trajectory-wise", "n_trajs": 3},
    ]

    solver = HarmonicSolver(sigma=sigma_fix, k_neighbors=None, solver_type="cholesky")
    summary_rows: list[dict[str, Any]] = []
    map_trial0_data: dict[str, Any] = {}
    hist_data: dict[str, Any] = {}

    for cfg in configs:
        name = cfg["name"]
        split_mode = cfg["split_mode"]
        print(f"\n--- Running {name} (10 trials) ---")

        acc_t_list, acc_c_list = [], []
        p1_t_list, p1_c_list = [], []
        cond_list, l_list, u_list = [], [], []

        for t in range(n_trials):
            t_seed = 42 + t * 1000
            if split_mode == "point-wise":
                L_idx, U_idx = sample_stratified_split(y, l=int(cfg["l"]), u=None, seed=t_seed)
            else:
                L_idx, U_idx = sample_trajectory_split(
                    y, traj_id, n_trajs_per_class=int(cfg["n_trajs"]), seed=t_seed
                )

            y_L = y[L_idx]
            y_U = y[U_idx]
            F_L = np.column_stack([(y_L == 0).astype(float), (y_L == 1).astype(float)])
            F_U = solver.solve_harmonic(W_full, L_idx, U_idx, F_L, compute_cond=(t == 0))
            if t == 0:
                cond_list.append(float(solver.cond_number_))

            pred_t = solver.predict_thresh(F_U)
            pred_c = solver.predict_cmn(F_U, y_L)

            acc_t = float(accuracy_score(y_U, pred_t))
            acc_c = float(accuracy_score(y_U, pred_c))
            acc_t_list.append(acc_t)
            acc_c_list.append(acc_c)
            p1_t_list.append(float(np.mean(pred_t == 1)))
            p1_c_list.append(float(np.mean(pred_c == 1)))
            l_list.append(len(L_idx))
            u_list.append(len(U_idx))

            if t == 0 and name == "Geolife_bin (point-wise, l=10)":
                map_trial0_data = {
                    "L_idx": L_idx,
                    "U_idx": U_idx,
                    "f_u": F_U[:, 1].copy(),
                    "pred_t": pred_t.copy(),
                    "pred_c": pred_c.copy(),
                    "acc_t": acc_t,
                    "acc_c": acc_c,
                }
            if t == 0 and split_mode == "point-wise":
                tau_cmn = _effective_cmn_threshold(F_U[:, 1], y_L)
                hist_data[f"l={cfg['l']}"] = {
                    "l": cfg["l"],
                    "f_u": F_U[:, 1].copy(),
                    "y_U": y_U.copy(),
                    "tau_cmn": tau_cmn,
                    "acc_t": acc_t,
                    "acc_c": acc_c,
                }

        l_mean = float(np.mean(l_list))
        u_mean = float(np.mean(u_list))
        acc_t_m, acc_t_s = float(np.mean(acc_t_list)), float(np.std(acc_t_list))
        acc_c_m, acc_c_s = float(np.mean(acc_c_list)), float(np.std(acc_c_list))
        delta = acc_c_m - acc_t_m

        row = {
            "dataset": name,
            "n": n,
            "l": round(l_mean, 1) if split_mode == "trajectory-wise" else int(l_mean),
            "u": round(u_mean, 1) if split_mode == "trajectory-wise" else int(u_mean),
            "d_med": round(d_med, 4),
            "sigma": round(sigma_fix, 4),
            "acc_thresh_mean": acc_t_m,
            "acc_thresh_std": acc_t_s,
            "acc_cmn_mean": acc_c_m,
            "acc_cmn_std": acc_c_s,
            "delta_cmn": delta,
            "pred1_frac_thresh": float(np.mean(p1_t_list)),
            "pred1_frac_cmn": float(np.mean(p1_c_list)),
            "cond_number_mean": float(np.mean(cond_list)) if cond_list else np.nan,
            "split_mode": split_mode,
        }
        summary_rows.append(row)
        print(
            f"  l={row['l']}, u={row['u']} | Thresh={acc_t_m*100:.2f}% ± {acc_t_s*100:.2f}% | "
            f"CMN={acc_c_m*100:.2f}% ± {acc_c_s*100:.2f}% | Delta={delta*100:+.2f}%"
        )

    csv_path = metrics_dir / "appendix1_geolife_summary.csv"
    _save_csv(csv_path, summary_rows)
    print(f"\n  Saved {csv_path}")

    # -------------------------------------------------------------------------
    # Figure 1: appendix1_geolife_potential_map.{png,pdf} (1x4 on real (x_m, y_m))
    # -------------------------------------------------------------------------
    print("\nGenerating appendix1_geolife_potential_map.{png,pdf}...")
    fig1, axes1 = plt.subplots(1, 4, figsize=(20.0, 5.2), sharex=True, sharey=True)
    x_km = X_raw[:, 0] / 1000.0
    y_km = X_raw[:, 1] / 1000.0
    L_idx0 = map_trial0_data["L_idx"]
    U_idx0 = map_trial0_data["U_idx"]
    f_u0 = map_trial0_data["f_u"]

    # Panel 1: Ground Truth + L seeds
    ax = axes1[0]
    for cls_v, col, lbl in [(0, "#1f77b4", "Walk (0)"), (1, "#d62728", "Car/Bus (1)")]:
        m = (y == cls_v)
        ax.scatter(x_km[m], y_km[m], c=col, s=9, alpha=0.55, label=lbl, edgecolors="none")
    for cls_v, col in [(0, "navy"), (1, "darkred")]:
        ml = L_idx0[y[L_idx0] == cls_v]
        ax.scatter(x_km[ml], y_km[ml], c=col, marker="*", s=180, edgecolors="white", linewidths=0.9, zorder=5)
    ax.set_title("Ground Truth + $L$ Seeds ($l=10$)", fontsize=11, fontweight="bold")
    ax.set_xlabel("$x_m$ [km]", fontsize=10)
    ax.set_ylabel("$y_m$ [km]", fontsize=10)
    ax.legend(loc="upper right", fontsize=8.5, markerscale=1.4)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)

    # Panel 2: Continuous harmonic potential f_u
    ax = axes1[1]
    sc = ax.scatter(
        x_km[U_idx0], y_km[U_idx0], c=f_u0, cmap="coolwarm", vmin=0.0, vmax=1.0,
        s=9, alpha=0.75, edgecolors="none",
    )
    ax.scatter(x_km[L_idx0], y_km[L_idx0], c=y[L_idx0], cmap="coolwarm", vmin=0.0, vmax=1.0,
               marker="*", s=160, edgecolors="black", linewidths=0.7, zorder=5)
    cbar = fig1.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("$f_u(x)$ (Car/Bus Score)", fontsize=9)
    ax.set_title(r"Harmonic Potential $f_u \in [0, 1]$", fontsize=11, fontweight="bold")
    ax.set_xlabel("$x_m$ [km]", fontsize=10)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)

    # Panel 3: Thresh predictions
    ax = axes1[2]
    pred_t0 = map_trial0_data["pred_t"]
    for cls_v, col, lbl in [(0, "#1f77b4", "Pred Walk"), (1, "#d62728", "Pred Car/Bus")]:
        mu = U_idx0[pred_t0 == cls_v]
        ax.scatter(x_km[mu], y_km[mu], c=col, s=9, alpha=0.60, label=lbl, edgecolors="none")
    ax.scatter(x_km[L_idx0], y_km[L_idx0], c="gold", marker="*", s=150, edgecolors="black", linewidths=0.7, zorder=5)
    ax.set_title(f"Standard Thresh (0.5)\nAcc = {map_trial0_data['acc_t']*100:.2f}%", fontsize=11, fontweight="bold")
    ax.set_xlabel("$x_m$ [km]", fontsize=10)
    ax.legend(loc="upper right", fontsize=8.5, markerscale=1.4)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)

    # Panel 4: CMN predictions
    ax = axes1[3]
    pred_c0 = map_trial0_data["pred_c"]
    for cls_v, col, lbl in [(0, "#1f77b4", "Pred Walk"), (1, "#d62728", "Pred Car/Bus")]:
        mu = U_idx0[pred_c0 == cls_v]
        ax.scatter(x_km[mu], y_km[mu], c=col, s=9, alpha=0.60, label=lbl, edgecolors="none")
    ax.scatter(x_km[L_idx0], y_km[L_idx0], c="gold", marker="*", s=150, edgecolors="black", linewidths=0.7, zorder=5)
    ax.set_title(f"Class Mass Normalization (CMN)\nAcc = {map_trial0_data['acc_c']*100:.2f}%", fontsize=11, fontweight="bold")
    ax.set_xlabel("$x_m$ [km]", fontsize=10)
    ax.legend(loc="upper right", fontsize=8.5, markerscale=1.4)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)

    fig1.suptitle(
        rf"$\mathrm{{Geolife\_bin}}$ ($n={n}$, $m=6$, $\sigma_{{\mathrm{{fix}}}}={sigma_fix:.3f}$): Spatial Potential & Decision Maps (Trial 0)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig1.savefig(figures_dir / "appendix1_geolife_potential_map.png", dpi=300, bbox_inches="tight")
    fig1.savefig(figures_dir / "appendix1_geolife_potential_map.pdf", bbox_inches="tight")
    plt.close(fig1)

    # -------------------------------------------------------------------------
    # Figure 2: appendix1_geolife_potential_hist.{png,pdf} (1x2)
    # -------------------------------------------------------------------------
    print("Generating appendix1_geolife_potential_hist.{png,pdf}...")
    fig2, axes2 = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for ax_h, key_l in zip(axes2, ["l=10", "l=2"]):
        hd = hist_data[key_l]
        fu = hd["f_u"]
        yu = hd["y_U"]
        tau_c = hd["tau_cmn"]
        bins = np.linspace(0.0, 1.0, 40)
        ax_h.hist(fu[yu == 0], bins=bins, density=True, alpha=0.55, color="#1f77b4", label="True: Walk (0)")
        ax_h.hist(fu[yu == 1], bins=bins, density=True, alpha=0.55, color="#d62728", label="True: Car/Bus (1)")
        ax_h.axvline(0.5, color="black", linestyle="--", linewidth=2.0, label="Thresh (0.500)")
        ax_h.axvline(tau_c, color="darkgreen", linestyle="-", linewidth=2.4, label=rf"CMN $\tau_{{\mathrm{{CMN}}}}={tau_c:.3f}$")
        ax_h.set_title(
            f"$\\mathrm{{Geolife\\_bin}}$ ({key_l}, Trial 0)\nAcc: Thresh={hd['acc_t']*100:.1f}% vs CMN={hd['acc_c']*100:.1f}%",
            fontsize=11, fontweight="bold",
        )
        ax_h.set_xlabel("Harmonic Score $f_u(x)$ (Class 1: Car/Bus)", fontsize=10)
        ax_h.set_ylabel("Density", fontsize=10)
        ax_h.legend(loc="upper center", fontsize=8.8)
        ax_h.grid(True, alpha=0.28)

    plt.tight_layout()
    fig2.savefig(figures_dir / "appendix1_geolife_potential_hist.png", dpi=300, bbox_inches="tight")
    fig2.savefig(figures_dir / "appendix1_geolife_potential_hist.pdf", bbox_inches="tight")
    plt.close(fig2)

    print(f"\n[OK] Appendix 1 completed in {time.perf_counter() - t_start:.2f}s.")
    return summary_rows


if __name__ == "__main__":
    run_appendix1_geolife_binary()
