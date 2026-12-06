"""
Appendix 3: Scale Selection & Anisotropic Feature Learning on Geolife_bin (Replica of Phase 3).

Compares the 4 scale selection & learning methods on Geolife_bin (n=2200, m=6, X_std)
under CMN decision rule on paired regimes l=92 (u=2108) and l=10 (u=2190) across 5
stratified splits (trial_seeds = [100, 101, 102, 103, 104]):
  1. Manual Fixed (sigma_fix from App. 1 + 0.20*d_med control)
  2. Entropy + PageRank 1D (25-pt log scan at eps=0.01 + multi-eps diagnostic)
  3. Direct GD 1D (ZGL Sec. 6, plain GD on sigma > 0) + Direct vs Adjoint benchmark on d=[1,2,4,6]
  4. Adjoint GD 6D (Adjoint extension, plain GD on anisotropic scales [x, y, v, a, |dtheta|, z])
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
import scipy.linalg
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import compute_median_distance, load_geolife, sample_stratified_split
from src.experiment_utils import cached_step
from src.harmonic_solver import HarmonicSolver


TRIAL_SEEDS = [100, 101, 102, 103, 104]
REGIMES = [92, 10]
EPS_PAGERANK = 0.01
FEAT_LABELS_PRETTY = [r"$x_m$", r"$y_m$", r"$v$", r"$a$", r"$|\Delta\theta|$", r"$z_m$"]


def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _make_labeled_array(n: int, L_idx: np.ndarray, y: np.ndarray) -> np.ndarray:
    y_lab = np.full(n, -1, dtype=int)
    y_lab[L_idx] = y[L_idx]
    return y_lab


def _compute_cmn_metrics(f_tilde: np.ndarray, y_u: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(f_tilde, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    y_pred = (p >= 0.5).astype(int)
    acc = float(accuracy_score(y_u, y_pred))
    mf1 = float(f1_score(y_u, y_pred, average="macro", zero_division=0))
    auc = float(roc_auc_score(y_u, p)) if len(np.unique(y_u)) == 2 else np.nan
    ll = float(log_loss(y_u, np.column_stack([1.0 - p, p]), labels=[0, 1]))
    bs = float(brier_score_loss(y_u, p))
    ent = float(HarmonicSolver.compute_binary_entropy(p))
    return {
        "acc_cmn": acc,
        "macro_f1": mf1,
        "roc_auc": auc,
        "log_loss": ll,
        "brier_score": bs,
        "entropy": ent,
    }


@cached_step("Appendix 3 (Geolife Sigma Study)")
def run_appendix3_geolife_sigma() -> list[dict[str, Any]]:
    t_start = time.perf_counter()
    print("=" * 92)
    print("APPENDIX 3: Scale Selection & Anisotropic Learning on Geolife_bin (m=6)")
    print("=" * 92)

    data = load_geolife(task="binary", n_samples=2200, standardize=True, seed=42)
    X = data["X_std"]
    y = data["y"]
    feature_names = data["feature_names"]
    n_samples, n_features = X.shape

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    fixed_path = metrics_dir / "appendix_geolife_fixed_sigmas.json"
    if fixed_path.exists():
        with open(fixed_path, "r", encoding="utf-8") as f:
            fixed_info = json.load(f)["Geolife_bin"]
        d_med = float(fixed_info["d_med"])
        sigma_fix = float(fixed_info["sigma"])
    else:
        d_med = compute_median_distance(X, max_samples=2200, seed=42)
        sigma_fix = 0.50 * d_med
    sigma_ctrl = 0.20 * d_med
    print(f"  n={n_samples}, m={n_features} | d_med={d_med:.4f} | sigma_fix={sigma_fix:.4f} | sigma_ctrl={sigma_ctrl:.4f}")

    # Paired splits
    splits: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for l_val in REGIMES:
        splits[l_val] = []
        for s in TRIAL_SEEDS:
            L_idx, U_idx = sample_stratified_split(y, l=l_val, u=None, seed=s)
            splits[l_val].append((L_idx, U_idx, _make_labeled_array(n_samples, L_idx, y)))

    solver = HarmonicSolver(sigma=sigma_fix, k_neighbors=None)

    # -------------------------------------------------------------------------
    # BLOCK 0: Gradient Verification
    # -------------------------------------------------------------------------
    print("\n" + "-" * 92)
    print("[Block 0] Gradient Verification (FD delta=1e-6 & Direct vs Adjoint on Geolife_bin m=6)")
    print("-" * 92)
    _, _, y_lab_92_0 = splits[92][0]
    gcheck = solver.verify_gradients(
        X,
        y_lab_92_0,
        sigma=sigma_fix,
        eps=EPS_PAGERANK,
        delta=1e-6,
        fd_dim_indices=np.arange(n_features),
    )
    print(
        f"  Iso Dir-FD={gcheck['iso_dir_fd_rel_err']:.2e}, Iso Adj-FD={gcheck['iso_adj_fd_rel_err']:.2e} | "
        f"Aniso Dir-FD={gcheck['aniso_dir_fd_rel_err']:.2e}, Aniso Adj-FD={gcheck['aniso_adj_fd_rel_err']:.2e} | "
        f"||Dir-Adj||_inf={gcheck['aniso_dir_adj_max_abs_err']:.2e}"
    )
    assert gcheck["iso_dir_fd_rel_err"] < 1e-5
    assert gcheck["iso_adj_fd_rel_err"] < 1e-5
    assert gcheck["aniso_dir_fd_rel_err"] < 1e-5
    assert gcheck["aniso_adj_fd_rel_err"] < 1e-5
    assert gcheck["aniso_dir_adj_max_abs_err"] < 1e-10

    method_trial_records: dict[tuple[int, str], list[dict[str, Any]]] = {}

    def _record_trial(l_val: int, method_name: str, rec: dict[str, Any]) -> None:
        method_trial_records.setdefault((l_val, method_name), []).append(rec)

    baseline_h001: dict[tuple[int, int], float] = {}
    baseline_acc001: dict[tuple[int, int], float] = {}

    # -------------------------------------------------------------------------
    # BLOCK 1: Method 1 — Manual Fixed Scales
    # -------------------------------------------------------------------------
    print("\n" + "-" * 92)
    print("[Block 1] Method 1: Manual Fixed Scales (sigma_fix & 0.20*d_med control)")
    print("-" * 92)
    manual_specs = [
        ("Manual Fixed (0.50 d_med)", sigma_fix),
        ("Manual Control (0.20 d_med)", sigma_ctrl),
    ]
    for m_label, sig_val in manual_specs:
        t_w0 = time.perf_counter()
        W_man = solver.build_weight_matrix(X, sigma=sig_val, k_neighbors=None)
        t_w_build = time.perf_counter() - t_w0
        degs_man = np.sum(W_man, axis=1)
        deg_min_man = float(np.min(degs_man))

        for l_val in REGIMES:
            for t_idx, (L_idx, U_idx, _) in enumerate(splits[l_val]):
                f_l = (y[L_idx] == 1).astype(np.float64)
                q = (float(np.sum(f_l)) + 1.0) / (float(l_val) + 2.0)

                t0 = time.perf_counter()
                F_L = np.column_stack([1.0 - f_l, f_l])
                F_U = solver.solve_harmonic(W_man, L_idx, U_idx, F_L, compute_cond=False)
                f_tilde = HarmonicSolver.cmn_probabilities_binary(F_U[:, 1], q)
                t_solve = (time.perf_counter() - t0) + t_w_build

                f_u_pr, _, _, _, _, _ = solver.solve_pagerank_harmonic(
                    W_man, L_idx, U_idx, f_l, eps=EPS_PAGERANK
                )
                ft_pr = HarmonicSolver.cmn_probabilities_binary(f_u_pr, q)
                h_001 = float(HarmonicSolver.compute_binary_entropy(ft_pr))
                acc_001 = float(accuracy_score(y[U_idx], (ft_pr >= 0.5).astype(int)))
                if m_label.startswith("Manual Fixed"):
                    baseline_h001[(l_val, t_idx)] = h_001
                    baseline_acc001[(l_val, t_idx)] = acc_001

                met = _compute_cmn_metrics(f_tilde, y[U_idx])
                _record_trial(
                    l_val,
                    m_label,
                    {
                        **met,
                        "acc_init": met["acc_cmn"],
                        "err_init": 1.0 - met["acc_cmn"],
                        "err_cmn": 1.0 - met["acc_cmn"],
                        "entropy_init": h_001,
                        "entropy_final": h_001,
                        "deg_min": deg_min_man,
                        "sigma_init": sig_val,
                        "sigma_min": sig_val,
                        "sigma_median": sig_val,
                        "sigma_max": sig_val,
                        "frac_suppressed": 0.0,
                        "frac_sharpened": 0.0,
                        "time_sec": t_solve,
                    },
                )
            recs = method_trial_records[(l_val, m_label)]
            print(
                f"  l={l_val:2d} | {m_label:<28} | Acc={np.mean([r['acc_cmn'] for r in recs])*100:5.2f}% | "
                f"H_0.01={np.mean([r['entropy_final'] for r in recs]):.4f} (ln) | "
                f"LogLoss={np.mean([r['log_loss'] for r in recs]):.4f}"
            )

    # -------------------------------------------------------------------------
    # BLOCK 2: Method 2 — 1D Entropy + PageRank Smoothing
    # -------------------------------------------------------------------------
    print("\n" + "-" * 92)
    print("[Block 2] Method 2: 1D Entropy Minimization + PageRank Smoothing (25-pt scan)")
    print("-" * 92)
    c_grid = np.logspace(-1.2, 0.8, 25)
    sigma_grid = c_grid * d_med
    eps_scan_list = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]

    t_wg0 = time.perf_counter()
    W_grid = [solver.build_weight_matrix(X, sigma=float(sig), k_neighbors=None) for sig in sigma_grid]
    t_build_grid = time.perf_counter() - t_wg0

    scan_1d_rows: list[dict[str, Any]] = []
    diag_scan_plot_data: dict[int, dict[str, Any]] = {}

    for l_val in REGIMES:
        L0, U0, _ = splits[l_val][0]
        f_l0 = (y[L0] == 1).astype(np.float64)
        q0 = (float(np.sum(f_l0)) + 1.0) / (float(l_val) + 2.0)

        diag_curves: dict[float, dict[str, np.ndarray]] = {}
        for eps_val in eps_scan_list:
            ents, accs, lls, dmins = [], [], [], []
            for c_val, sig_val, W_g in zip(c_grid, sigma_grid, W_grid):
                f_u_g, _, _, _, _, deg_m = solver.solve_pagerank_harmonic(
                    W_g, L0, U0, f_l0, eps=eps_val
                )
                ft_g = HarmonicSolver.cmn_probabilities_binary(f_u_g, q0)
                m_g = _compute_cmn_metrics(ft_g, y[U0])
                ents.append(m_g["entropy"])
                accs.append(m_g["acc_cmn"])
                lls.append(m_g["log_loss"])
                dmins.append(deg_m)
                scan_1d_rows.append({
                    "l": l_val,
                    "eps": eps_val,
                    "c": float(c_val),
                    "sigma": float(sig_val),
                    "entropy": m_g["entropy"],
                    "acc_cmn": m_g["acc_cmn"],
                    "log_loss": m_g["log_loss"],
                    "brier_score": m_g["brier_score"],
                    "deg_min": deg_m,
                })
            diag_curves[eps_val] = {
                "entropy": np.array(ents),
                "acc_cmn": np.array(accs),
                "log_loss": np.array(lls),
                "deg_min": np.array(dmins),
            }

        c001 = diag_curves[EPS_PAGERANK]
        idx_ent = int(np.argmin(c001["entropy"]))
        idx_ora = int(np.argmax(c001["acc_cmn"]))
        diag_scan_plot_data[l_val] = {
            "curves": diag_curves,
            "c_ent": float(c_grid[idx_ent]),
            "sigma_ent": float(sigma_grid[idx_ent]),
            "c_oracle": float(c_grid[idx_ora]),
            "sigma_oracle": float(sigma_grid[idx_ora]),
            "acc_oracle": float(c001["acc_cmn"][idx_ora]),
        }
        print(
            f"  [Diag Trial 0, l={l_val:2d}] eps=0.01: sigma*_ent={sigma_grid[idx_ent]:.4f} "
            f"({c_grid[idx_ent]:.3f}*d_med, Acc={c001['acc_cmn'][idx_ent]*100:.2f}%) | "
            f"sigma*_oracle={sigma_grid[idx_ora]:.4f} ({c_grid[idx_ora]:.3f}*d_med, Acc={c001['acc_cmn'][idx_ora]*100:.2f}%)"
        )

    _save_csv(metrics_dir / "appendix3_geolife_entropy_scan_1d.csv", scan_1d_rows)

    for l_val in REGIMES:
        for t_idx, (L_idx, U_idx, _) in enumerate(splits[l_val]):
            f_l = (y[L_idx] == 1).astype(np.float64)
            q = (float(np.sum(f_l)) + 1.0) / (float(l_val) + 2.0)

            t0 = time.perf_counter()
            best_ent = np.inf
            best_state: tuple[float, np.ndarray, float] | None = None
            for sig_val, W_g in zip(sigma_grid, W_grid):
                f_u_g, _, _, _, _, deg_m = solver.solve_pagerank_harmonic(
                    W_g, L_idx, U_idx, f_l, eps=EPS_PAGERANK
                )
                ft_g = HarmonicSolver.cmn_probabilities_binary(f_u_g, q)
                ent_g = HarmonicSolver.compute_binary_entropy(ft_g)
                if ent_g < best_ent:
                    best_ent = ent_g
                    best_state = (float(sig_val), ft_g, deg_m)
            t_elapsed = (time.perf_counter() - t0) + t_build_grid

            assert best_state is not None
            sig_star, ft_star, deg_star = best_state
            met = _compute_cmn_metrics(ft_star, y[U_idx])
            _record_trial(
                l_val,
                "Entropy + PageRank 1D",
                {
                    **met,
                    "acc_init": baseline_acc001[(l_val, t_idx)],
                    "err_init": 1.0 - baseline_acc001[(l_val, t_idx)],
                    "err_cmn": 1.0 - met["acc_cmn"],
                    "entropy_init": baseline_h001[(l_val, t_idx)],
                    "entropy_final": met["entropy"],
                    "deg_min": deg_star,
                    "sigma_init": sigma_fix,
                    "sigma_min": sig_star,
                    "sigma_median": sig_star,
                    "sigma_max": sig_star,
                    "frac_suppressed": 0.0,
                    "frac_sharpened": 0.0,
                    "time_sec": t_elapsed,
                },
            )
        recs = method_trial_records[(l_val, "Entropy + PageRank 1D")]
        print(
            f"  l={l_val:2d} | Entropy + PageRank 1D        | "
            f"Acc={np.mean([r['acc_cmn'] for r in recs])*100:5.2f}% | "
            f"sigma*={np.mean([r['sigma_median'] for r in recs]):.4f} | "
            f"Time={np.mean([r['time_sec'] for r in recs]):.2f}s"
        )

    # -------------------------------------------------------------------------
    # BLOCK 3: Benchmark Direct vs Adjoint on d in [1, 2, 4, 6]
    # -------------------------------------------------------------------------
    print("\n" + "-" * 92)
    print("[Block 3] Gradient Benchmark: Direct (Naive & LU) vs Adjoint on d=[1, 2, 4, 6]")
    print("-" * 92)
    L_92_0, U_92_0, y_lab_92_0 = splits[92][0]
    sigma_bench = np.full(n_features, sigma_fix, dtype=np.float64)

    _ = solver.entropy_and_gradient_adjoint(X, y_lab_92_0, sigma_bench, eps=EPS_PAGERANK, anisotropic=True)
    adj_times = []
    grad_adj_full = None
    for _ in range(3):
        t0 = time.perf_counter()
        _, grad_adj_full = solver.entropy_and_gradient_adjoint(
            X, y_lab_92_0, sigma_bench, eps=EPS_PAGERANK, anisotropic=True
        )
        adj_times.append(time.perf_counter() - t0)
    time_adjoint_sec = float(np.mean(adj_times))
    assert grad_adj_full is not None

    bench_rows: list[dict[str, Any]] = []
    for d_val in [1, 2, 4, 6]:
        dims = np.arange(d_val, dtype=int)
        t0 = time.perf_counter()
        _, grad_dir_lu = solver.entropy_and_gradient_direct(
            X, y_lab_92_0, sigma_bench, eps=EPS_PAGERANK, anisotropic=True, dim_indices=dims, reuse_lu=True
        )
        time_dir_lu = time.perf_counter() - t0

        t0 = time.perf_counter()
        _, _ = solver.entropy_and_gradient_direct(
            X, y_lab_92_0, sigma_bench, eps=EPS_PAGERANK, anisotropic=True, dim_indices=dims, reuse_lu=False
        )
        time_dir_naive = time.perf_counter() - t0

        grad_adj_sub = grad_adj_full[dims]
        max_abs_err = float(np.max(np.abs(grad_dir_lu - grad_adj_sub)))
        rel_l2_err = float(
            np.linalg.norm(grad_dir_lu - grad_adj_sub) / max(float(np.linalg.norm(grad_adj_sub)), 1e-12)
        )
        bench_rows.append({
            "d": int(d_val),
            "time_adjoint_sec": time_adjoint_sec,
            "time_direct_lu_sec": float(time_dir_lu),
            "time_direct_naive_sec": float(time_dir_naive),
            "speedup_lu_vs_adj": float(time_dir_lu / time_adjoint_sec),
            "speedup_naive_vs_adj": float(time_dir_naive / time_adjoint_sec),
            "max_abs_err": max_abs_err,
            "rel_l2_err": rel_l2_err,
        })
        print(
            f"  d={d_val} | Adj={time_adjoint_sec:.3f}s | Dir_LU={time_dir_lu:.3f}s | "
            f"Dir_Naive={time_dir_naive:.3f}s ({time_dir_naive/time_adjoint_sec:.2f}x) | "
            f"MaxAbsErr={max_abs_err:.2e}"
        )
    _save_csv(metrics_dir / "appendix3_geolife_gradient_benchmark.csv", bench_rows)

    # -------------------------------------------------------------------------
    # BLOCK 4: Method 3 (Direct GD 1D) & Method 4 (Adjoint GD 6D)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 92)
    print("[Block 4] Method 3 (Direct GD 1D) & Method 4 (Adjoint GD 6D) on l=92 and l=10")
    print("-" * 92)
    sigma_bounds = (0.02 * d_med, 100.0 * d_med)
    trajectory_rows: list[dict[str, Any]] = []
    aniso_sigmas_store: dict[int, list[np.ndarray]] = {92: [], 10: []}

    for l_val in REGIMES:
        u_val = n_samples - l_val

        # Method 3: Direct GD 1D
        for t_idx, (_, _, y_lab) in enumerate(splits[l_val]):
            opt3 = solver.optimize_sigma_entropy(
                X, y_lab, sigma_init=sigma_fix, eps=EPS_PAGERANK,
                method="direct", anisotropic=False, lr=1.5,
                max_iter=40, ftol=1e-9, gtol=1e-6, sigma_bounds=sigma_bounds, y_true=y,
            )
            U_idx = opt3["U_idx"]
            met = _compute_cmn_metrics(opt3["f_tilde"], y[U_idx])
            sig_opt = float(opt3["sigma_opt"])
            acc_init_3 = float(opt3["acc_init"]) if opt3["acc_init"] is not None else baseline_acc001[(l_val, t_idx)]
            _record_trial(
                l_val,
                "Direct GD 1D",
                {
                    **met,
                    "acc_init": acc_init_3,
                    "err_init": 1.0 - acc_init_3,
                    "err_cmn": 1.0 - met["acc_cmn"],
                    "entropy_init": opt3["entropy_init"],
                    "entropy_final": opt3["entropy_final"],
                    "deg_min": opt3["deg_min"],
                    "sigma_init": sigma_fix,
                    "sigma_min": sig_opt,
                    "sigma_median": sig_opt,
                    "sigma_max": sig_opt,
                    "frac_suppressed": 0.0,
                    "frac_sharpened": 0.0,
                    "time_sec": opt3["time_sec"],
                },
            )
            for tr in opt3["trajectory"]:
                trajectory_rows.append({"l": l_val, "u": u_val, "method": "Direct GD 1D", "trial": t_idx, **tr})

        recs3 = method_trial_records[(l_val, "Direct GD 1D")]
        print(
            f"  l={l_val:2d} | Direct GD 1D                 | "
            f"Acc={np.mean([r['acc_cmn'] for r in recs3])*100:5.2f}% | "
            f"sigma*={np.mean([r['sigma_median'] for r in recs3]):.4f} | "
            f"H={np.mean([r['entropy_final'] for r in recs3]):.4f} (ln) | Time={np.mean([r['time_sec'] for r in recs3]):.2f}s"
        )

        # Method 4: Adjoint GD 6D
        sigma_init_vec = np.full(n_features, sigma_fix, dtype=np.float64)
        for t_idx, (_, _, y_lab) in enumerate(splits[l_val]):
            opt4 = solver.optimize_sigma_entropy(
                X, y_lab, sigma_init=sigma_init_vec, eps=EPS_PAGERANK,
                method="adjoint", anisotropic=True, lr=3.0,
                max_iter=60, ftol=1e-9, gtol=1e-6, sigma_bounds=sigma_bounds, y_true=y,
            )
            U_idx = opt4["U_idx"]
            met = _compute_cmn_metrics(opt4["f_tilde"], y[U_idx])
            sig_vec = np.asarray(opt4["sigma_opt"], dtype=np.float64)
            aniso_sigmas_store[l_val].append(sig_vec.copy())
            acc_init_4 = float(opt4["acc_init"]) if opt4["acc_init"] is not None else baseline_acc001[(l_val, t_idx)]

            frac_supp = float(np.mean(sig_vec > 1.25 * sigma_fix))
            frac_sharp = float(np.mean(sig_vec < 0.80 * sigma_fix))
            _record_trial(
                l_val,
                "Adjoint GD 6D",
                {
                    **met,
                    "acc_init": acc_init_4,
                    "err_init": 1.0 - acc_init_4,
                    "err_cmn": 1.0 - met["acc_cmn"],
                    "entropy_init": opt4["entropy_init"],
                    "entropy_final": opt4["entropy_final"],
                    "deg_min": opt4["deg_min"],
                    "sigma_init": sigma_fix,
                    "sigma_min": float(np.min(sig_vec)),
                    "sigma_median": float(np.median(sig_vec)),
                    "sigma_max": float(np.max(sig_vec)),
                    "frac_suppressed": frac_supp,
                    "frac_sharpened": frac_sharp,
                    "time_sec": opt4["time_sec"],
                },
            )
            for tr in opt4["trajectory"]:
                trajectory_rows.append({"l": l_val, "u": u_val, "method": "Adjoint GD 6D", "trial": t_idx, **tr})

        recs4 = method_trial_records[(l_val, "Adjoint GD 6D")]
        mean_vec = np.mean(aniso_sigmas_store[l_val], axis=0)
        print(
            f"  l={l_val:2d} | Adjoint GD 6D                | "
            f"Acc={np.mean([r['acc_cmn'] for r in recs4])*100:5.2f}% | "
            f"H={np.mean([r['entropy_final'] for r in recs4]):.4f} (ln) | "
            f"sig={[round(float(x), 3) for x in mean_vec]} | Time={np.mean([r['time_sec'] for r in recs4]):.2f}s"
        )

    _save_csv(metrics_dir / "appendix3_geolife_trajectories.csv", trajectory_rows)

    # Save anisotropic sigmas summary CSV
    aniso_rows: list[dict[str, Any]] = []
    for l_val in REGIMES:
        mat = np.vstack(aniso_sigmas_store[l_val])  # (5, 6)
        rel_mat = 1.0 / (mat ** 2)
        for d_idx, fname in enumerate(feature_names):
            vals = mat[:, d_idx]
            ratios = vals / sigma_fix
            rels = rel_mat[:, d_idx]
            aniso_rows.append({
                "l": l_val,
                "feature": fname,
                "sigma_init": sigma_fix,
                "sigma_opt_mean": float(np.mean(vals)),
                "sigma_opt_std": float(np.std(vals)),
                "ratio_vs_init_mean": float(np.mean(ratios)),
                "ratio_vs_init_std": float(np.std(ratios)),
                "relevance_inv_sigma2_mean": float(np.mean(rels)),
                "relevance_inv_sigma2_std": float(np.std(rels)),
            })
    _save_csv(metrics_dir / "appendix3_geolife_anisotropic_sigmas.csv", aniso_rows)

    # Save methods comparison CSV
    method_order = [
        "Manual Fixed (0.50 d_med)",
        "Manual Control (0.20 d_med)",
        "Entropy + PageRank 1D",
        "Direct GD 1D",
        "Adjoint GD 6D",
    ]
    comp_rows: list[dict[str, Any]] = []
    for l_val in REGIMES:
        u_val = n_samples - l_val
        fix_acc_mean = float(np.mean([r["acc_cmn"] for r in method_trial_records[(l_val, "Manual Fixed (0.50 d_med)")]]))
        for m_name in method_order:
            recs = method_trial_records[(l_val, m_name)]
            acc_m = float(np.mean([r["acc_cmn"] for r in recs]))
            acc_s = float(np.std([r["acc_cmn"] for r in recs]))
            sig_min_m = float(np.mean([r["sigma_min"] for r in recs]))
            sig_med_m = float(np.mean([r["sigma_median"] for r in recs]))
            sig_max_m = float(np.mean([r["sigma_max"] for r in recs]))
            sig_str = f"{sig_med_m:.4f}" if m_name != "Adjoint GD 6D" else f"{sig_min_m:.2f} / {sig_med_m:.2f} / {sig_max_m:.2f}"
            comp_rows.append({
                "l": l_val,
                "u": u_val,
                "method": m_name,
                "entropy_init_mean": float(np.mean([r["entropy_init"] for r in recs])),
                "entropy_init_std": float(np.std([r["entropy_init"] for r in recs])),
                "entropy_final_mean": float(np.mean([r["entropy_final"] for r in recs])),
                "entropy_final_std": float(np.std([r["entropy_final"] for r in recs])),
                "acc_init_mean": float(np.mean([r["acc_init"] for r in recs])),
                "err_init_mean": float(np.mean([r["err_init"] for r in recs])),
                "acc_cmn_mean": acc_m,
                "acc_cmn_std": acc_s,
                "err_cmn_mean": 1.0 - acc_m,
                "err_cmn_std": acc_s,
                "delta_acc_vs_fix": acc_m - fix_acc_mean,
                "sigma_init": float(np.mean([r["sigma_init"] for r in recs])),
                "sigma_min": sig_min_m,
                "sigma_median": sig_med_m,
                "sigma_max": sig_max_m,
                "sigma_summary": sig_str,
                "macro_f1_mean": float(np.mean([r["macro_f1"] for r in recs])),
                "macro_f1_std": float(np.std([r["macro_f1"] for r in recs])),
                "roc_auc_mean": float(np.mean([r["roc_auc"] for r in recs])),
                "roc_auc_std": float(np.std([r["roc_auc"] for r in recs])),
                "log_loss_mean": float(np.mean([r["log_loss"] for r in recs])),
                "log_loss_std": float(np.std([r["log_loss"] for r in recs])),
                "brier_score_mean": float(np.mean([r["brier_score"] for r in recs])),
                "brier_score_std": float(np.std([r["brier_score"] for r in recs])),
                "deg_min_mean": float(np.mean([r["deg_min"] for r in recs])),
                "frac_suppressed": float(np.mean([r["frac_suppressed"] for r in recs])),
                "frac_sharpened": float(np.mean([r["frac_sharpened"] for r in recs])),
                "time_sec_mean": float(np.mean([r["time_sec"] for r in recs])),
                "time_sec_std": float(np.std([r["time_sec"] for r in recs])),
            })
    _save_csv(metrics_dir / "appendix3_geolife_methods_comparison.csv", comp_rows)
    print(f"\n  Saved all 5 Appendix 3 CSV metrics in {metrics_dir}")
    print("\n" + "-" * 108)
    print("ZGL Table 1 Summary — Geolife_bin (H in ln, Err% & Acc_CMN% before -> after)")
    print("-" * 108)
    for r in comp_rows:
        print(
            f"  l={r['l']:2d} | {r['method']:<27} | "
            f"H: {r['entropy_init_mean']:.4f}->{r['entropy_final_mean']:.4f} | "
            f"Err: {r['err_init_mean']*100:5.2f}%->{r['err_cmn_mean']*100:5.2f}% | "
            f"Acc: {r['acc_init_mean']*100:5.2f}%->{r['acc_cmn_mean']*100:5.2f}% | "
            f"sigma: {r['sigma_init']:.3f} -> {r['sigma_summary']}"
        )

    # -------------------------------------------------------------------------
    # FIGURES
    # -------------------------------------------------------------------------
    print("\nGenerating Appendix 3 figures...")

    # Fig 1: appendix3_geolife_entropy_1d.{png,pdf} (2x2)
    fig1, axes1 = plt.subplots(2, 2, figsize=(14.5, 10.2))
    eps_colors = {0.0: "#7f7f7f", 1e-4: "#1f77b4", 1e-3: "#2ca02c", 1e-2: "#d62728", 1e-1: "#9467bd"}
    for row_idx, l_val in enumerate(REGIMES):
        dd = diag_scan_plot_data[l_val]
        ax_l = axes1[row_idx, 0]
        ax_r = axes1[row_idx, 1]
        for eps_val in eps_scan_list:
            lbl = r"$\epsilon=0$ (unreg.)" if eps_val == 0.0 else rf"$\epsilon={eps_val:g}$"
            lw = 2.4 if eps_val == EPS_PAGERANK else 1.5
            ls = "--" if eps_val == 0.0 else "-"
            ax_l.plot(c_grid, dd["curves"][eps_val]["entropy"], linestyle=ls, linewidth=lw,
                      color=eps_colors[eps_val], label=lbl)
        ax_l.axvline(0.50, color="black", linestyle=":", linewidth=1.6, label=r"$\sigma_{\mathrm{fix}} = 0.50\,d_{\mathrm{med}}$")
        ax_l.axvline(dd["c_ent"], color="#d62728", linestyle="-.", linewidth=1.8, label=rf"$\sigma^*_{{\mathrm{{ent}}}}={dd['c_ent']:.2f}\,d_{{\mathrm{{med}}}}$")
        ax_l.set_xscale("log")
        ax_l.set_xlabel(r"Normalized Scale $c = \sigma / d_{\mathrm{med}}$", fontsize=10)
        ax_l.set_ylabel(r"CMN Entropy $H_\epsilon(\tilde{f})$ ($\ln$)", fontsize=10)
        ax_l.set_title(rf"$\mathrm{{Geolife\_bin}}$ ($l={l_val}$, Trial 0): PageRank Smoothing", fontsize=11, fontweight="bold")
        ax_l.legend(loc="lower right", fontsize=8.2)
        ax_l.grid(True, alpha=0.28)

        acc001 = dd["curves"][EPS_PAGERANK]["acc_cmn"] * 100.0
        ll001 = dd["curves"][EPS_PAGERANK]["log_loss"]
        ax_r.plot(c_grid, acc001, "o-", color="#1f77b4", linewidth=2.2, markersize=4, label=r"CMN Acc ($\epsilon=0.01$)")
        ax_r.set_xscale("log")
        ax_r.set_xlabel(r"Normalized Scale $c = \sigma / d_{\mathrm{med}}$", fontsize=10)
        ax_r.set_ylabel("CMN Accuracy on $U$ (%)", color="#1f77b4", fontsize=10)
        ax_r.tick_params(axis="y", labelcolor="#1f77b4")
        ax_r.axvline(0.50, color="black", linestyle=":", linewidth=1.5, label=r"$\sigma_{\mathrm{fix}}$")
        ax_r.axvline(dd["c_ent"], color="#d62728", linestyle="-.", linewidth=1.7, label=r"$\sigma^*_{\mathrm{ent}}$")
        ax_r.axvline(dd["c_oracle"], color="#2ca02c", linestyle="--", linewidth=1.7, label=rf"$\sigma^*_{{\mathrm{{oracle}}}}={dd['c_oracle']:.2f}\,d_{{\mathrm{{med}}}}$")
        ax_r.grid(True, alpha=0.28)

        ax_r2 = ax_r.twinx()
        ax_r2.plot(c_grid, ll001, "s--", color="#ff7f0e", linewidth=1.8, markersize=3.5, label="Log-Loss")
        ax_r2.set_ylabel("Log-Loss", color="#ff7f0e", fontsize=10)
        ax_r2.tick_params(axis="y", labelcolor="#ff7f0e")
        h1, l1 = ax_r.get_legend_handles_labels()
        h2, l2 = ax_r2.get_legend_handles_labels()
        ax_r.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8.0)
        ax_r.set_title(rf"$\mathrm{{Geolife\_bin}}$ ($l={l_val}$, Trial 0): Accuracy & Calibration", fontsize=11, fontweight="bold")

    plt.tight_layout()
    fig1.savefig(figures_dir / "appendix3_geolife_entropy_1d.png", dpi=300, bbox_inches="tight")
    fig1.savefig(figures_dir / "appendix3_geolife_entropy_1d.pdf", bbox_inches="tight")
    plt.close(fig1)

    # Fig 2: appendix3_geolife_grad_and_trajectories.{png,pdf} (2x2: H(t) and Acc(t)/LogLoss(t) for l=92, l=10)
    fig2, axes2 = plt.subplots(2, 2, figsize=(14.5, 10.0))
    for row_idx, l_val in enumerate(REGIMES):
        ax_h = axes2[row_idx, 0]
        ax_m = axes2[row_idx, 1]
        for m_name, col, ls in [("Direct GD 1D", "#1f77b4", "--"), ("Adjoint GD 6D", "#d62728", "-")]:
            tr_t0 = [tr for tr in trajectory_rows if tr["l"] == l_val and tr["method"] == m_name and tr["trial"] == 0]
            iters = [tr["iter"] for tr in tr_t0]
            ents = [tr["entropy"] for tr in tr_t0]
            accs = [tr["acc_cmn"] * 100.0 for tr in tr_t0]
            lls = [tr["log_loss"] for tr in tr_t0]
            ax_h.plot(iters, ents, linestyle=ls, marker="o", markersize=3.5, linewidth=2.0, color=col, label=m_name)
            ax_m.plot(iters, accs, linestyle=ls, marker="o", markersize=3.5, linewidth=2.0, color=col, label=f"{m_name} Acc")
        ax_h.set_xlabel("GD Iteration $t$", fontsize=10)
        ax_h.set_ylabel(r"Entropy $H_{0.01}(t)$ ($\ln$)", fontsize=10)
        ax_h.set_title(rf"Optimization Convergence ($l={l_val}$, Trial 0)", fontsize=11, fontweight="bold")
        ax_h.legend(loc="upper right", fontsize=9)
        ax_h.grid(True, alpha=0.28)

        ax_m2 = ax_m.twinx()
        for m_name, col, ls in [("Direct GD 1D", "#17becf", ":"), ("Adjoint GD 6D", "#ff7f0e", "-.")]:
            tr_t0 = [tr for tr in trajectory_rows if tr["l"] == l_val and tr["method"] == m_name and tr["trial"] == 0]
            iters = [tr["iter"] for tr in tr_t0]
            lls = [tr["log_loss"] for tr in tr_t0]
            ax_m2.plot(iters, lls, linestyle=ls, linewidth=1.8, color=col, label=f"{m_name} LogLoss")
        ax_m.set_xlabel("GD Iteration $t$", fontsize=10)
        ax_m.set_ylabel("CMN Accuracy (%)", fontsize=10)
        ax_m2.set_ylabel("Log-Loss", fontsize=10, color="darkorange")
        h1, l1 = ax_m.get_legend_handles_labels()
        h2, l2 = ax_m2.get_legend_handles_labels()
        ax_m.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8.0)
        ax_m.set_title(rf"Accuracy & Log-Loss Trajectory ($l={l_val}$, Trial 0)", fontsize=11, fontweight="bold")
        ax_m.grid(True, alpha=0.28)

    plt.tight_layout()
    fig2.savefig(figures_dir / "appendix3_geolife_grad_and_trajectories.png", dpi=300, bbox_inches="tight")
    fig2.savefig(figures_dir / "appendix3_geolife_grad_and_trajectories.pdf", bbox_inches="tight")
    plt.close(fig2)

    # Fig 3: appendix3_geolife_feature_scales.{png,pdf} (1x2)
    fig3, (ax_s1, ax_s2) = plt.subplots(1, 2, figsize=(14.5, 5.6))
    x_pos = np.arange(n_features)
    w_bar = 0.36
    for idx_l, (l_val, col) in enumerate([(92, "#1f77b4"), (10, "#ff7f0e")]):
        rows_l = [r for r in aniso_rows if r["l"] == l_val]
        ratios_m = np.array([r["ratio_vs_init_mean"] for r in rows_l])
        ratios_s = np.array([r["ratio_vs_init_std"] for r in rows_l])
        rels_m = np.array([r["relevance_inv_sigma2_mean"] for r in rows_l])
        rels_s = np.array([r["relevance_inv_sigma2_std"] for r in rows_l])
        # Normalize relevance by sum of means for clean comparison
        rel_norm = np.sum(rels_m)
        rels_m_norm = (rels_m / rel_norm) * 100.0
        rels_s_norm = (rels_s / rel_norm) * 100.0

        offset = -w_bar / 2 if idx_l == 0 else w_bar / 2
        ax_s1.bar(x_pos + offset, ratios_m, width=w_bar, yerr=ratios_s, capsize=3.5, color=col, alpha=0.85,
                  label=rf"Adjoint GD 6D ($l={l_val}$)")
        ax_s2.bar(x_pos + offset, rels_m_norm, width=w_bar, yerr=rels_s_norm, capsize=3.5, color=col, alpha=0.85,
                  label=rf"Adjoint GD 6D ($l={l_val}$)")

    ax_s1.axhline(1.0, color="black", linestyle="--", linewidth=1.6, label=r"Initial $\sigma^{(0)} = \sigma_{\mathrm{fix}}$")
    ax_s1.set_yscale("log")
    ax_s1.set_xticks(x_pos)
    ax_s1.set_xticklabels(FEAT_LABELS_PRETTY, fontsize=11)
    ax_s1.set_ylabel(r"Learned Scale Ratio $\sigma_d^* / \sigma^{(0)}$ (log scale)", fontsize=10.5)
    ax_s1.set_title("Learned Physical Scales (< 1: Sharpened, > 1: Suppressed)", fontsize=11.5, fontweight="bold")
    ax_s1.legend(loc="upper left", fontsize=9)
    ax_s1.grid(True, axis="y", alpha=0.28)

    ax_s2.set_xticks(x_pos)
    ax_s2.set_xticklabels(FEAT_LABELS_PRETTY, fontsize=11)
    ax_s2.set_ylabel(r"Normalized Feature Relevance $\propto 1 / (\sigma_d^*)^2$ (%)", fontsize=10.5)
    ax_s2.set_title("ARD Feature Importance Across 6 Kinematic Dimensions", fontsize=11.5, fontweight="bold")
    ax_s2.legend(loc="upper right", fontsize=9)
    ax_s2.grid(True, axis="y", alpha=0.28)

    plt.tight_layout()
    fig3.savefig(figures_dir / "appendix3_geolife_feature_scales.png", dpi=300, bbox_inches="tight")
    fig3.savefig(figures_dir / "appendix3_geolife_feature_scales.pdf", bbox_inches="tight")
    plt.close(fig3)

    print(f"\n[OK] Appendix 3 completed in {time.perf_counter() - t_start:.2f}s.")
    return comp_rows


if __name__ == "__main__":
    run_appendix3_geolife_sigma()
