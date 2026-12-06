"""
Phase 3: Scale Selection and Learning Study on MNIST_bin ("1" vs "2", CMN).

Compares 4 rigorous methods for selecting / learning the RBF kernel length-scale(s)
sigma (and vector sigma in R^784) on MNIST_bin (n=2200, m=784) with dense RBF graph
and Class Mass Normalization (CMN) decision rule, across two paired regimes:
    - Regime A: l = 92, u = 2108 (46 seeds per class — Zhu et al. 2003 Exp. 6 / Fig. 6)
    - Regime B: l = 10, u = 2190 (5 seeds per class — link with Phase 1)

Methods:
    1. Manual Fixed Scale: sigma_fix = 0.50 * d_med (plus Phase 5 control 0.20 * d_med)
    2. 1D Isotropic Entropy Minimization with PageRank Smoothing (eps=0.01)
    3. 1D Isotropic Gradient Descent (Theorem 3, Direct gradient)
    4. 784D Anisotropic Gradient Descent / ARD (Corollary 1, Adjoint gradient)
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
from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tqdm import tqdm

from src.datasets import compute_median_distance, load_mnist_binary, sample_stratified_split
from src.experiment_utils import cached_step, write_csv
from src.harmonic_solver import HarmonicSolver


TRIAL_SEEDS = [100, 101, 102, 103, 104]
REGIMES = [92, 10]
EPS_PAGERANK = 0.01


def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    write_csv(path, list(rows[0].keys()), rows)


def _compute_cmn_metrics(f_tilde: np.ndarray, y_U: np.ndarray) -> dict[str, float]:
    """Compute classification and probabilistic calibration metrics on U."""
    y_pred = (f_tilde >= 0.5).astype(int)
    f_tilde_clip = np.clip(f_tilde, 1e-15, 1.0 - 1e-15)
    return {
        "acc_cmn": float(accuracy_score(y_U, y_pred)),
        "macro_f1": float(f1_score(y_U, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_U, f_tilde)),
        "log_loss": float(log_loss(y_U, f_tilde_clip, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_U, f_tilde)),
        "entropy": HarmonicSolver.compute_binary_entropy(f_tilde),
    }


def _make_labeled_array(n: int, L_idx: np.ndarray, y: np.ndarray) -> np.ndarray:
    y_labeled = np.full(n, -1, dtype=int)
    y_labeled[L_idx] = y[L_idx]
    return y_labeled


@cached_step("Phase 3 (Sigma Study)")
def run_phase3_sigma_study() -> None:
    print("=" * 92)
    print("PHASE 3: Scale Selection & Learning (Manual vs PageRank Entropy vs Direct vs Adjoint)")
    print("Dataset: MNIST_bin ('1' vs '2', n=2200, m=784) | Decision Rule: CMN | Dense RBF")
    print("=" * 92)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # STEP 0: Load MNIST_bin and reference fixed_sigmas.json
    # -------------------------------------------------------------------------
    print("\n[Setup] Loading MNIST_bin (n=2200, seed=42) and fixed_sigmas.json...")
    X, y = load_mnist_binary(digits=(1, 2), n_samples=2200, seed=42)
    n_samples, n_features = X.shape
    assert (n_samples, n_features) == (2200, 784), f"Unexpected shape: {X.shape}"
    assert np.sum(y == 0) == 1100 and np.sum(y == 1) == 1100

    fixed_path = metrics_dir / "fixed_sigmas.json"
    with open(fixed_path, "r", encoding="utf-8") as f:
        fixed_sigmas = json.load(f)

    ref_entry = fixed_sigmas["MNIST_bin (l=10)"]
    d_med = float(ref_entry["d_med"])
    sigma_fix = float(ref_entry["sigma"])
    sigma_ctrl = 0.20 * d_med

    assert abs(d_med - 9.4742) < 1e-3, f"Unexpected d_med={d_med}"
    assert abs(sigma_fix - 0.50 * d_med) < 1e-6, f"Unexpected sigma_fix={sigma_fix}"

    active_pixel_mask = np.var(X, axis=0) > 0.0
    active_idx = np.flatnonzero(active_pixel_mask)
    n_active = int(np.sum(active_pixel_mask))

    mean_digit1 = np.mean(X[y == 0], axis=0).reshape(28, 28)
    mean_digit2 = np.mean(X[y == 1], axis=0).reshape(28, 28)

    print(f"  d_med = {d_med:.4f} | sigma_fix (0.50*d_med) = {sigma_fix:.4f} | sigma_ctrl (0.20*d_med) = {sigma_ctrl:.4f}")
    print(f"  Active pixels (var > 0): {n_active} / {n_features}")

    # Pre-generate paired splits for l=92 and l=10
    splits: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for l_val in REGIMES:
        splits[l_val] = []
        for seed in TRIAL_SEEDS:
            L_idx, U_idx = sample_stratified_split(y, l=l_val, u=None, seed=seed)
            y_lab = _make_labeled_array(n_samples, L_idx, y)
            splits[l_val].append((L_idx, U_idx, y_lab))

    solver = HarmonicSolver(sigma=sigma_fix, k_neighbors=None, epsilon_reg=1e-10)

    # -------------------------------------------------------------------------
    # BLOCCO 0: Gradient Verification (Direct vs FD, Adjoint vs FD, Direct vs Adjoint)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 92)
    print("[Block 0] Gradient Verification (Central Finite Differences delta=1e-6 & Direct vs Adjoint)")
    print("-" * 92)

    # 0A: Diagnostic subset (n=120, m=16)
    X_sub_diag = X[:120, active_idx[np.linspace(0, n_active - 1, 16, dtype=int)]]
    y_sub_diag = y[:120]
    L_sub, _ = sample_stratified_split(y_sub_diag, l=12, u=None, seed=100)
    y_lab_sub = _make_labeled_array(120, L_sub, y_sub_diag)
    d_med_sub = compute_median_distance(X_sub_diag, seed=42)
    gcheck_sub = solver.verify_gradients(
        X_sub_diag,
        y_lab_sub,
        sigma=0.5 * d_med_sub,
        eps=EPS_PAGERANK,
        delta=1e-6,
        fd_dim_indices=np.arange(16),
    )
    assert gcheck_sub["passed"], f"Diagnostic subset gradient check failed: {gcheck_sub}"

    # 0B: Full MNIST_bin (n=2200, l=92, m=784)
    _, _, y_lab_92_t0 = splits[92][0]
    fd_dims_mnist = active_idx[np.linspace(0, n_active - 1, 8, dtype=int)]
    gcheck_mnist = solver.verify_gradients(
        X,
        y_lab_92_t0,
        sigma=sigma_fix,
        eps=EPS_PAGERANK,
        delta=1e-6,
        fd_dim_indices=fd_dims_mnist,
    )
    assert gcheck_mnist["iso_dir_fd_rel_err"] < 1e-5
    assert gcheck_mnist["iso_adj_fd_rel_err"] < 1e-5
    assert gcheck_mnist["aniso_dir_fd_rel_err"] < 1e-5
    assert gcheck_mnist["aniso_adj_fd_rel_err"] < 1e-5
    assert gcheck_mnist["aniso_dir_adj_max_abs_err"] < 1e-10
    assert gcheck_mnist["aniso_dir_adj_rel_err"] < 1e-10
    assert gcheck_mnist["passed"], f"MNIST_bin gradient check failed: {gcheck_mnist}"

    print(
        f"  Subset (n=120, m=16): Iso Dir-FD={gcheck_sub['iso_dir_fd_rel_err']:.2e}, "
        f"Aniso Adj-FD={gcheck_sub['aniso_adj_fd_rel_err']:.2e}, "
        f"||Dir-Adj||_inf={gcheck_sub['aniso_dir_adj_max_abs_err']:.2e}"
    )
    print(
        f"  MNIST_bin (n=2200, m=784, l=92): "
        f"Iso Dir-FD={gcheck_mnist['iso_dir_fd_rel_err']:.2e}, "
        f"Iso Adj-FD={gcheck_mnist['iso_adj_fd_rel_err']:.2e}, "
        f"Aniso Dir-FD (10 dims)={gcheck_mnist['aniso_dir_fd_rel_err']:.2e}, "
        f"Aniso Adj-FD (10 dims)={gcheck_mnist['aniso_adj_fd_rel_err']:.2e}, "
        f"||Dir-Adj||_inf (784 dims)={gcheck_mnist['aniso_dir_adj_max_abs_err']:.2e}, "
        f"Rel L2 (784 dims)={gcheck_mnist['aniso_dir_adj_rel_err']:.2e}"
    )
    print("  GRADIENT CHECK: PASS")

    # Store per-(l, method, trial) results for summary table
    method_trial_records: dict[tuple[int, str], list[dict[str, Any]]] = {}

    def _record_trial(l_val: int, method_name: str, rec: dict[str, Any]) -> None:
        method_trial_records.setdefault((l_val, method_name), []).append(rec)

    # -------------------------------------------------------------------------
    # BLOCCO 1: Method 1 — Manual Fixed Scale (0.50 d_med) & Control (0.20 d_med)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 92)
    print("[Block 1] Method 1: Manual Fixed Scales (0.50 * d_med and 0.20 * d_med)")
    print("-" * 92)

    fixed_configs = [
        ("Manual Fixed (0.50 d_med)", sigma_fix),
        ("Manual Control (0.20 d_med)", sigma_ctrl),
    ]
    baseline_h001: dict[tuple[int, int], float] = {}
    baseline_acc001: dict[tuple[int, int], float] = {}

    for l_val in REGIMES:
        for m_label, sig_val in fixed_configs:
            for t_idx, (L_idx, U_idx, y_lab) in enumerate(splits[l_val]):
                f_l = (y[L_idx] == 1).astype(np.float64)
                F_L = np.column_stack([1.0 - f_l, f_l])
                q = (float(np.sum(f_l)) + 1.0) / (float(l_val) + 2.0)

                t0 = time.perf_counter()
                W = solver.build_weight_matrix(X, sigma=sig_val, k_neighbors=None)
                F_U = solver.solve_harmonic(W, L_idx, U_idx, F_L)
                f_u = F_U[:, 1]
                f_tilde = HarmonicSolver.cmn_probabilities_binary(f_u, q)
                t_elapsed = time.perf_counter() - t0

                deg_min = float(np.min(np.sum(W, axis=1)))
                met = _compute_cmn_metrics(f_tilde, y[U_idx])

                # Homogeneous H_{0.01} at this fixed sigma for fair entropy comparison
                f_u_eps, _, _, _, _, _ = solver.solve_pagerank_harmonic(
                    W, L_idx, U_idx, f_l, eps=EPS_PAGERANK
                )
                f_tilde_eps = HarmonicSolver.cmn_probabilities_binary(f_u_eps, q)
                h_001 = HarmonicSolver.compute_binary_entropy(f_tilde_eps)
                acc_001 = float(accuracy_score(y[U_idx], (f_tilde_eps >= 0.5).astype(int)))

                if m_label == "Manual Fixed (0.50 d_med)":
                    baseline_h001[(l_val, t_idx)] = h_001
                    baseline_acc001[(l_val, t_idx)] = acc_001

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
                        "deg_min": deg_min,
                        "sigma_init": sig_val,
                        "sigma_min": sig_val,
                        "sigma_median": sig_val,
                        "sigma_max": sig_val,
                        "frac_suppressed": 0.0,
                        "frac_sharpened": 0.0,
                        "time_sec": t_elapsed,
                    },
                )
            recs = method_trial_records[(l_val, m_label)]
            print(
                f"  l={l_val:2d} | {m_label:<27} | "
                f"Acc={np.mean([r['acc_cmn'] for r in recs])*100:5.2f}% | "
                f"H_0.01={np.mean([r['entropy_final'] for r in recs]):.4f} (ln) | "
                f"LogLoss={np.mean([r['log_loss'] for r in recs]):.4f}"
            )

    # -------------------------------------------------------------------------
    # BLOCCO 2: Method 2 — 1D Entropy Minimization + PageRank Smoothing
    # -------------------------------------------------------------------------
    print("\n" + "-" * 92)
    print("[Block 2] Method 2: 1D Entropy + PageRank Smoothing (25-point grid)")
    print("-" * 92)

    c_grid = np.logspace(-1.2, 0.8, 25)
    sigma_grid = c_grid * d_med
    eps_scan_list = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]

    # Time building the 25 weight matrices once (included in per-split Method 2 time_sec)
    t_wg0 = time.perf_counter()
    W_diag_grid = [
        solver.build_weight_matrix(X, sigma=float(sig), k_neighbors=None)
        for sig in tqdm(sigma_grid, desc="Phase 3 | 1D W_grid", leave=False)
    ]
    t_build_grid = time.perf_counter() - t_wg0

    scan_1d_rows: list[dict[str, Any]] = []
    diag_scan_plot_data: dict[int, dict[str, Any]] = {}

    for l_val in REGIMES:
        L_idx0, U_idx0, _ = splits[l_val][0]
        u_val = len(U_idx0)
        f_l0 = (y[L_idx0] == 1).astype(np.float64)
        q0 = (float(np.sum(f_l0)) + 1.0) / (float(l_val) + 2.0)

        diag_curves: dict[float, dict[str, list[float]]] = {
            eps_v: {"c": [], "sigma": [], "entropy": [], "acc": [], "log_loss": [], "brier": [], "deg_min": []}
            for eps_v in eps_scan_list
        }

        for eps_v in eps_scan_list:
            for c_val, sig_val, W_g in zip(c_grid, sigma_grid, W_diag_grid):
                f_u, _, _, _, _, deg_min = solver.solve_pagerank_harmonic(
                    W_g, L_idx0, U_idx0, f_l0, eps=eps_v
                )
                f_tilde = HarmonicSolver.cmn_probabilities_binary(f_u, q0)
                met = _compute_cmn_metrics(f_tilde, y[U_idx0])

                scan_1d_rows.append(
                    {
                        "l": l_val,
                        "u": u_val,
                        "eps": eps_v,
                        "c_factor": float(c_val),
                        "sigma": float(sig_val),
                        "entropy": met["entropy"],
                        "acc_cmn": met["acc_cmn"],
                        "macro_f1": met["macro_f1"],
                        "roc_auc": met["roc_auc"],
                        "log_loss": met["log_loss"],
                        "brier_score": met["brier_score"],
                        "deg_min": deg_min,
                    }
                )
                diag_curves[eps_v]["c"].append(float(c_val))
                diag_curves[eps_v]["sigma"].append(float(sig_val))
                diag_curves[eps_v]["entropy"].append(met["entropy"])
                diag_curves[eps_v]["acc"].append(met["acc_cmn"])
                diag_curves[eps_v]["log_loss"].append(met["log_loss"])
                diag_curves[eps_v]["brier"].append(met["brier_score"])
                diag_curves[eps_v]["deg_min"].append(deg_min)

        ent_001 = np.array(diag_curves[EPS_PAGERANK]["entropy"])
        acc_001 = np.array(diag_curves[EPS_PAGERANK]["acc"])
        idx_ent = int(np.argmin(ent_001))
        idx_ora = int(np.argmax(acc_001))
        diag_scan_plot_data[l_val] = {
            "curves": diag_curves,
            "c_ent": float(c_grid[idx_ent]),
            "sigma_ent": float(sigma_grid[idx_ent]),
            "c_oracle": float(c_grid[idx_ora]),
            "sigma_oracle": float(sigma_grid[idx_ora]),
            "acc_oracle": float(acc_001[idx_ora]),
        }
        print(
            f"  [Diag Trial 0, l={l_val:2d}] eps=0.01: "
            f"sigma*_ent={sigma_grid[idx_ent]:.4f} ({c_grid[idx_ent]:.3f}*d_med, Acc={acc_001[idx_ent]*100:.2f}%) | "
            f"sigma*_oracle={sigma_grid[idx_ora]:.4f} ({c_grid[idx_ora]:.3f}*d_med, Acc={acc_001[idx_ora]*100:.2f}%)"
        )

    _save_csv(metrics_dir / "phase3_entropy_scan_1d.csv", scan_1d_rows)

    # Full 5-split evaluation of Method 2 (t_build_grid + per-split LU solve time)
    for l_val in REGIMES:
        for t_idx, (L_idx, U_idx, _) in enumerate(splits[l_val]):
            f_l = (y[L_idx] == 1).astype(np.float64)
            q = (float(np.sum(f_l)) + 1.0) / (float(l_val) + 2.0)

            t0 = time.perf_counter()
            best_ent = np.inf
            best_state: tuple[float, np.ndarray, float] | None = None
            for sig_val, W in zip(sigma_grid, W_diag_grid):
                f_u, _, _, _, _, deg_min = solver.solve_pagerank_harmonic(
                    W, L_idx, U_idx, f_l, eps=EPS_PAGERANK
                )
                f_tilde = HarmonicSolver.cmn_probabilities_binary(f_u, q)
                ent = HarmonicSolver.compute_binary_entropy(f_tilde)
                if ent < best_ent:
                    best_ent = ent
                    best_state = (float(sig_val), f_tilde, deg_min)
            t_elapsed = t_build_grid + (time.perf_counter() - t0)

            assert best_state is not None
            sig_star, f_tilde_star, deg_min_star = best_state
            met = _compute_cmn_metrics(f_tilde_star, y[U_idx])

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
                    "deg_min": deg_min_star,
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
            f"  l={l_val:2d} | Entropy + PageRank 1D | "
            f"Acc={np.mean([r['acc_cmn'] for r in recs])*100:5.2f}% | "
            f"sigma*={np.mean([r['sigma_median'] for r in recs]):.4f} | "
            f"Time={np.mean([r['time_sec'] for r in recs]):.2f}s"
        )
    del W_diag_grid

    # -------------------------------------------------------------------------
    # BLOCCO 3: Benchmark Equivalence & Scalability (Direct vs Adjoint)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 92)
    print("[Block 3] Gradient Benchmark: Direct (Naive & LU) vs Adjoint (MNIST_bin, l=92, Trial 0)")
    print("-" * 92)

    L_92_0, U_92_0, y_lab_92_0 = splits[92][0]
    sigma_bench = np.full(n_features, sigma_fix, dtype=np.float64)

    # Warmup BLAS / SciPy
    _ = solver.entropy_and_gradient_adjoint(
        X, y_lab_92_0, sigma_bench, eps=EPS_PAGERANK, anisotropic=True
    )

    # Measure Adjoint (computes all 784 gradients simultaneously)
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

    # Pre-measure setup and 1 linear solve cost to decide naive extrapolation threshold (25s)
    f_l_92_0 = (y[L_92_0] == 1).astype(np.float64)
    t_s0 = time.perf_counter()
    W_b = solver.build_weight_matrix(X, sigma=sigma_bench, k_neighbors=None)
    f_u_b, _, _, d_b, P_b, _ = solver.solve_pagerank_harmonic(
        W_b, L_92_0, U_92_0, f_l_92_0, eps=EPS_PAGERANK
    )
    u_b = len(U_92_0)
    A_sys_b = P_b[np.ix_(U_92_0, U_92_0)]
    A_sys_b *= -(1.0 - EPS_PAGERANK)
    A_sys_b -= EPS_PAGERANK / float(n_samples)
    A_sys_b.flat[:: u_b + 1] += 1.0
    t_naive_setup_est = time.perf_counter() - t_s0

    rng_probe = np.ones(u_b, dtype=np.float64)
    t_p0 = time.perf_counter()
    _ = scipy.linalg.solve(A_sys_b, rng_probe, check_finite=False)
    t_one_solve_est = time.perf_counter() - t_p0

    d_list = [1, 16, 64, 256, 784]
    bench_rows: list[dict[str, Any]] = []

    for d_val in tqdm(d_list, desc="Phase 3 | Gradient benchmark", leave=False):
        dims = active_idx[:d_val] if d_val < n_features else np.arange(n_features, dtype=int)

        # Direct (LU reused)
        t0 = time.perf_counter()
        _, grad_dir_lu = solver.entropy_and_gradient_direct(
            X, y_lab_92_0, sigma_bench, eps=EPS_PAGERANK,
            anisotropic=True, dim_indices=dims, reuse_lu=True
        )
        time_dir_lu = time.perf_counter() - t0

        grad_adj_sub = grad_adj_full[dims]
        max_abs_err = float(np.max(np.abs(grad_dir_lu - grad_adj_sub)))
        rel_l2_err = float(
            np.linalg.norm(grad_dir_lu - grad_adj_sub)
            / max(float(np.linalg.norm(grad_adj_sub)), 1e-12)
        )

        # Direct (Naive)
        est_naive_time = t_naive_setup_est + d_val * t_one_solve_est
        if d_val <= 16 or est_naive_time <= 25.0:
            t0 = time.perf_counter()
            _, _ = solver.entropy_and_gradient_direct(
                X, y_lab_92_0, sigma_bench, eps=EPS_PAGERANK,
                anisotropic=True, dim_indices=dims, reuse_lu=False
            )
            time_dir_naive = time.perf_counter() - t0
            naive_extrapolated = False
        else:
            # Time setup + 20 real scipy.linalg.solve calls and scale linearly
            n_probe = 20
            probe_dims = dims[:n_probe]
            t0 = time.perf_counter()
            W_n = solver.build_weight_matrix(X, sigma=sigma_bench, k_neighbors=None)
            f_u_n, _, _, d_n, P_n, _ = solver.solve_pagerank_harmonic(
                W_n, L_92_0, U_92_0, f_l_92_0, eps=EPS_PAGERANK
            )
            f_full_n = np.empty(n_samples, dtype=np.float64)
            f_full_n[L_92_0] = f_l_92_0
            f_full_n[U_92_0] = f_u_n
            f_bar_n = P_n[U_92_0] @ f_full_n
            d_U_n = d_n[U_92_0]
            inv_d_U_n = np.where(d_U_n > 0.0, 1.0 / np.maximum(d_U_n, 1e-300), 0.0)
            A_diff_n = W_n[U_92_0] * (f_full_n[None, :] - f_bar_n[:, None])
            A_diff_n *= ((1.0 - EPS_PAGERANK) * inv_d_U_n)[:, None]
            A_sys_n = P_n[np.ix_(U_92_0, U_92_0)]
            A_sys_n *= -(1.0 - EPS_PAGERANK)
            A_sys_n -= EPS_PAGERANK / float(n_samples)
            A_sys_n.flat[:: u_b + 1] += 1.0
            row_sum_n = np.sum(A_diff_n, axis=1)
            X_U_n = X[U_92_0]
            t_setup = time.perf_counter() - t0

            t1 = time.perf_counter()
            for d_col in probe_dims:
                x_all_d = X[:, d_col]
                x_u_d = X_U_n[:, d_col]
                r_d = (2.0 / (sigma_fix ** 3)) * (
                    row_sum_n * (x_u_d ** 2)
                    - 2.0 * x_u_d * (A_diff_n @ x_all_d)
                    + (A_diff_n @ (x_all_d ** 2))
                )
                _ = scipy.linalg.solve(A_sys_n, r_d, check_finite=False)
            t_probe = time.perf_counter() - t1
            time_dir_naive = float(t_setup + (float(d_val) / float(n_probe)) * t_probe)
            naive_extrapolated = True

        speedup_lu = float(time_dir_lu / time_adjoint_sec)
        speedup_naive = float(time_dir_naive / time_adjoint_sec)

        bench_rows.append(
            {
                "d": int(d_val),
                "time_adjoint_sec": time_adjoint_sec,
                "time_direct_lu_sec": float(time_dir_lu),
                "time_direct_naive_sec": float(time_dir_naive),
                "naive_extrapolated": bool(naive_extrapolated),
                "speedup_lu_vs_adj": speedup_lu,
                "speedup_naive_vs_adj": speedup_naive,
                "max_abs_err": max_abs_err,
                "rel_l2_err": rel_l2_err,
            }
        )
        extrap_tag = " (extrap. from 20 solves)" if naive_extrapolated else ""
        print(
            f"  d={d_val:3d} | Adj={time_adjoint_sec:.3f}s | Dir_LU={time_dir_lu:.3f}s ({speedup_lu:5.2f}x) | "
            f"Dir_Naive={time_dir_naive:6.2f}s{extrap_tag} ({speedup_naive:6.1f}x) | "
            f"MaxAbsErr={max_abs_err:.2e} | RelL2={rel_l2_err:.2e}"
        )

    _save_csv(metrics_dir / "phase3_gradient_benchmark.csv", bench_rows)

    # -------------------------------------------------------------------------
    # BLOCCO 4: Method 3 (Direct GD 1D) & Method 4 (Adjoint GD 784D)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 92)
    print("[Block 4] Method 3 (Direct GD 1D) & Method 4 (Adjoint GD 784D) on l=92 and l=10")
    print("-" * 92)

    sigma_bounds = (0.05 * d_med, 50.0 * d_med)
    trajectory_rows: list[dict[str, Any]] = []
    aniso_sigmas_store: dict[int, list[np.ndarray]] = {92: [], 10: []}

    for l_val in REGIMES:
        u_val = n_samples - l_val

        # --- Method 3: Direct GD 1D ---
        for t_idx, (_, _, y_lab) in enumerate(
            tqdm(splits[l_val], desc=f"Phase 3 | Direct GD 1D (l={l_val})", leave=False)
        ):
            opt3 = solver.optimize_sigma_entropy(
                X,
                y_lab,
                sigma_init=sigma_fix,
                eps=EPS_PAGERANK,
                method="direct",
                anisotropic=False,
                lr=5.0,
                max_iter=40,
                ftol=1e-9,
                gtol=1e-6,
                sigma_bounds=sigma_bounds,
                y_true=y,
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
                trajectory_rows.append(
                    {
                        "l": l_val,
                        "u": u_val,
                        "method": "Direct GD 1D",
                        "trial": t_idx,
                        **tr,
                    }
                )

        recs3 = method_trial_records[(l_val, "Direct GD 1D")]
        print(
            f"  l={l_val:2d} | Direct GD 1D     | "
            f"Acc={np.mean([r['acc_cmn'] for r in recs3])*100:5.2f}% | "
            f"sigma*={np.mean([r['sigma_median'] for r in recs3]):.4f} | "
            f"H={np.mean([r['entropy_final'] for r in recs3]):.4f} (ln) | "
            f"Time={np.mean([r['time_sec'] for r in recs3]):.2f}s"
        )

        # --- Method 4: Adjoint GD 784D ---
        sigma_init_vec = np.full(n_features, sigma_fix, dtype=np.float64)
        for t_idx, (_, _, y_lab) in enumerate(
            tqdm(splits[l_val], desc=f"Phase 3 | Adjoint GD 784D (l={l_val})", leave=False)
        ):
            opt4 = solver.optimize_sigma_entropy(
                X,
                y_lab,
                sigma_init=sigma_init_vec,
                eps=EPS_PAGERANK,
                method="adjoint",
                anisotropic=True,
                lr=25.0,
                max_iter=50,
                ftol=1e-9,
                gtol=1e-6,
                sigma_bounds=sigma_bounds,
                y_true=y,
            )
            U_idx = opt4["U_idx"]
            met = _compute_cmn_metrics(opt4["f_tilde"], y[U_idx])
            sig_vec = np.asarray(opt4["sigma_opt"], dtype=np.float64)
            aniso_sigmas_store[l_val].append(sig_vec)
            acc_init_4 = float(opt4["acc_init"]) if opt4["acc_init"] is not None else baseline_acc001[(l_val, t_idx)]

            sig_act = sig_vec[active_pixel_mask]
            frac_supp = float(np.mean(sig_act > 1.5 * sigma_fix))
            frac_sharp = float(np.mean(sig_act < 0.7 * sigma_fix))

            _record_trial(
                l_val,
                "Adjoint GD 784D",
                {
                    **met,
                    "acc_init": acc_init_4,
                    "err_init": 1.0 - acc_init_4,
                    "err_cmn": 1.0 - met["acc_cmn"],
                    "entropy_init": opt4["entropy_init"],
                    "entropy_final": opt4["entropy_final"],
                    "deg_min": opt4["deg_min"],
                    "sigma_init": sigma_fix,
                    "sigma_min": float(np.min(sig_act)),
                    "sigma_median": float(np.median(sig_act)),
                    "sigma_max": float(np.max(sig_act)),
                    "frac_suppressed": frac_supp,
                    "frac_sharpened": frac_sharp,
                    "time_sec": opt4["time_sec"],
                },
            )
            for tr in opt4["trajectory"]:
                trajectory_rows.append(
                    {
                        "l": l_val,
                        "u": u_val,
                        "method": "Adjoint GD 784D",
                        "trial": t_idx,
                        **tr,
                    }
                )

        recs4 = method_trial_records[(l_val, "Adjoint GD 784D")]
        print(
            f"  l={l_val:2d} | Adjoint GD 784D  | "
            f"Acc={np.mean([r['acc_cmn'] for r in recs4])*100:5.2f}% | "
            f"sigma_act [min/med/max]={np.mean([r['sigma_min'] for r in recs4]):.2f}/"
            f"{np.mean([r['sigma_median'] for r in recs4]):.2f}/"
            f"{np.mean([r['sigma_max'] for r in recs4]):.2f} | "
            f"Supp={np.mean([r['frac_suppressed'] for r in recs4])*100:4.1f}% | "
            f"Sharp={np.mean([r['frac_sharpened'] for r in recs4])*100:4.1f}% | "
            f"Time={np.mean([r['time_sec'] for r in recs4]):.2f}s"
        )

    _save_csv(metrics_dir / "phase3_optimization_trajectories.csv", trajectory_rows)

    # Save anisotropic sigmas npz
    l92_all = np.vstack(aniso_sigmas_store[92])
    l10_all = np.vstack(aniso_sigmas_store[10])
    l92_mean = np.mean(l92_all, axis=0)
    l10_mean = np.mean(l10_all, axis=0)

    np.savez(
        metrics_dir / "phase3_anisotropic_sigmas.npz",
        l92_trial0=l92_all[0],
        l92_mean=l92_mean,
        l92_all=l92_all,
        l10_trial0=l10_all[0],
        l10_mean=l10_mean,
        l10_all=l10_all,
        active_pixel_mask=active_pixel_mask,
        mean_digit1=mean_digit1,
        mean_digit2=mean_digit2,
        sigma_init=np.array(sigma_fix, dtype=np.float64),
    )

    # -------------------------------------------------------------------------
    # Build master table: phase3_methods_comparison.csv
    # -------------------------------------------------------------------------
    method_order = [
        "Manual Fixed (0.50 d_med)",
        "Manual Control (0.20 d_med)",
        "Entropy + PageRank 1D",
        "Direct GD 1D",
        "Adjoint GD 784D",
    ]
    comparison_rows: list[dict[str, Any]] = []
    for l_val in REGIMES:
        u_val = n_samples - l_val
        base_acc = float(
            np.mean([r["acc_cmn"] for r in method_trial_records[(l_val, "Manual Fixed (0.50 d_med)")]])
        )
        for m_name in method_order:
            recs = method_trial_records[(l_val, m_name)]
            acc_m = float(np.mean([r["acc_cmn"] for r in recs]))
            acc_s = float(np.std([r["acc_cmn"] for r in recs]))
            s_min_m = float(np.mean([r["sigma_min"] for r in recs]))
            s_med_m = float(np.mean([r["sigma_median"] for r in recs]))
            s_max_m = float(np.mean([r["sigma_max"] for r in recs]))
            if m_name == "Adjoint GD 784D":
                sig_summary = f"{s_min_m:.2f} / {s_med_m:.2f} / {s_max_m:.2f}"
            else:
                sig_summary = f"{s_med_m:.4f}"

            comparison_rows.append(
                {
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
                    "delta_acc_vs_fix": acc_m - base_acc,
                    "sigma_init": float(np.mean([r["sigma_init"] for r in recs])),
                    "sigma_min": s_min_m,
                    "sigma_median": s_med_m,
                    "sigma_max": s_max_m,
                    "sigma_summary": sig_summary,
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
                }
            )

    _save_csv(metrics_dir / "phase3_methods_comparison.csv", comparison_rows)
    print(f"\n[OK] All 5 metric files saved under {metrics_dir}")
    print("\n" + "-" * 108)
    print("ZGL Table 1 Summary — MNIST_bin (H in ln, Err% & Acc_CMN% before -> after)")
    print("-" * 108)
    for r in comparison_rows:
        print(
            f"  l={r['l']:2d} | {r['method']:<27} | "
            f"H: {r['entropy_init_mean']:.4f}->{r['entropy_final_mean']:.4f} | "
            f"Err: {r['err_init_mean']*100:5.2f}%->{r['err_cmn_mean']*100:5.2f}% | "
            f"Acc: {r['acc_init_mean']*100:5.2f}%->{r['acc_cmn_mean']*100:5.2f}% | "
            f"sigma: {r['sigma_init']:.3f} -> {r['sigma_summary']}"
        )

    # =========================================================================
    # FIGURES
    # =========================================================================
    print("\n[Figures] Generating 4 publication figures (.png 300 dpi + .pdf)...")

    # -------------------------------------------------------------------------
    # FIGURE 1: phase3_entropy_smoothing_1d (2x2)
    # -------------------------------------------------------------------------
    fig1, axes1 = plt.subplots(2, 2, figsize=(14.5, 10.0))
    eps_styles = {
        0.0: ("crimson", "--", 2.1, r"$\epsilon = 0$ (unsmoothed)"),
        1e-4: ("darkorange", ":", 1.6, r"$\epsilon = 10^{-4}$"),
        1e-3: ("goldenrod", "-.", 1.6, r"$\epsilon = 10^{-3}$"),
        1e-2: ("darkblue", "-", 2.5, r"$\epsilon = 0.01$ (PageRank)"),
        1e-1: ("teal", "-", 1.8, r"$\epsilon = 0.1$"),
    }

    for r_idx, l_val in enumerate(REGIMES):
        u_val = n_samples - l_val
        pdata = diag_scan_plot_data[l_val]
        curves = pdata["curves"]

        # Col 0: H_eps(sigma)
        ax_h = axes1[r_idx, 0]
        for eps_v in eps_scan_list:
            col, ls, lw, lbl = eps_styles[eps_v]
            ax_h.plot(curves[eps_v]["c"], curves[eps_v]["entropy"], color=col, linestyle=ls, linewidth=lw, label=lbl)

        ax_h.axvline(0.50, color="dimgray", linestyle="--", linewidth=1.3, label=r"$\sigma_{\mathrm{fix}} = 0.50\,d_{\mathrm{med}}$")
        ax_h.axvline(pdata["c_ent"], color="darkblue", linestyle=":", linewidth=1.6, label=rf"$\sigma^*_{{\mathrm{{ent}}}} = {pdata['c_ent']:.2f}\,d_{{\mathrm{{med}}}}$")
        ax_h.set_xscale("log")
        ax_h.set_ylim(-0.02, 0.74)
        ax_h.set_xlabel(r"Normalized Scale $\sigma / d_{\mathrm{med}}$ (log scale)", fontsize=10)
        ax_h.set_ylabel(r"CMN Entropy $H_\epsilon(\tilde{f})$ ($\ln$)", fontsize=10)
        ax_h.set_title(
            f"MNIST_bin ($l={l_val}, u={u_val}$): PageRank Smoothing Eliminates Degenerate Minimum",
            fontsize=11, fontweight="bold",
        )
        ax_h.legend(loc="lower right", fontsize=8.3, ncol=2)
        ax_h.grid(True, which="both", alpha=0.25)

        # Col 1: Acc_CMN vs Log-Loss at eps=0.01
        ax_a = axes1[r_idx, 1]
        c_arr = np.array(curves[EPS_PAGERANK]["c"])
        acc_arr = np.array(curves[EPS_PAGERANK]["acc"]) * 100.0
        ll_arr = np.array(curves[EPS_PAGERANK]["log_loss"])

        l1_line = ax_a.plot(c_arr, acc_arr, "o-", color="darkblue", linewidth=2.2, markersize=4, label=r"$\mathrm{Acc}_{\mathrm{CMN}}$ (%)")
        ax_a.set_xscale("log")
        ax_a.set_xlabel(r"Normalized Scale $\sigma / d_{\mathrm{med}}$ (log scale)", fontsize=10)
        ax_a.set_ylabel(r"CMN Accuracy on $U$ (%)", color="darkblue", fontsize=10)
        ax_a.tick_params(axis="y", labelcolor="darkblue")
        ax_a.set_ylim(max(45.0, float(np.min(acc_arr)) - 4.0), 101.0)

        ax_ll = ax_a.twinx()
        l2_line = ax_ll.plot(c_arr, ll_arr, "s--", color="crimson", linewidth=1.9, markersize=3.8, alpha=0.85, label="Log-Loss (nats)")
        ax_ll.set_ylabel("CMN Log-Loss on $U$", color="crimson", fontsize=10)
        ax_ll.tick_params(axis="y", labelcolor="crimson")

        v1 = ax_a.axvline(0.50, color="dimgray", linestyle="--", linewidth=1.4, label=r"$\sigma_{\mathrm{fix}} = 0.50\,d_{\mathrm{med}}$")
        v2 = ax_a.axvline(pdata["c_ent"], color="darkblue", linestyle=":", linewidth=1.8, label=rf"$\sigma^*_{{\mathrm{{ent}}}} = {pdata['c_ent']:.2f}\,d_{{\mathrm{{med}}}}$")
        v3 = ax_a.axvline(pdata["c_oracle"], color="darkgreen", linestyle="-.", linewidth=1.6, label=rf"$\sigma^*_{{\mathrm{{oracle}}}} = {pdata['c_oracle']:.2f}\,d_{{\mathrm{{med}}}}$")

        lines = l1_line + l2_line + [v1, v2, v3]
        labels = [ln.get_label() for ln in lines]
        ax_a.legend(lines, labels, loc="lower left", fontsize=8.2)
        ax_a.set_title(
            f"MNIST_bin ($l={l_val}, u={u_val}$, $\\epsilon=0.01$): Accuracy & Calibration vs Scale",
            fontsize=11, fontweight="bold",
        )
        ax_a.grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    fig1.savefig(figures_dir / "phase3_entropy_smoothing_1d.png", dpi=300, bbox_inches="tight")
    fig1.savefig(figures_dir / "phase3_entropy_smoothing_1d.pdf", bbox_inches="tight")
    plt.close(fig1)

    # -------------------------------------------------------------------------
    # FIGURE 2: phase3_gradient_direct_vs_adjoint (1x2)
    # -------------------------------------------------------------------------
    fig2, (ax_t, ax_sp) = plt.subplots(1, 2, figsize=(14.0, 5.4))
    d_vals = np.array([r["d"] for r in bench_rows], dtype=float)
    t_adj = np.array([r["time_adjoint_sec"] for r in bench_rows], dtype=float)
    t_dir_lu = np.array([r["time_direct_lu_sec"] for r in bench_rows], dtype=float)
    t_dir_naive = np.array([r["time_direct_naive_sec"] for r in bench_rows], dtype=float)
    extrap_flags = np.array([r["naive_extrapolated"] for r in bench_rows], dtype=bool)
    sp_lu = np.array([r["speedup_lu_vs_adj"] for r in bench_rows], dtype=float)
    sp_naive = np.array([r["speedup_naive_vs_adj"] for r in bench_rows], dtype=float)

    ax_t.plot(d_vals, t_dir_naive, "s--", color="crimson", linewidth=2.1, markersize=6, label=r"Direct Naive: $O(d \cdot u^3)$")
    if np.any(extrap_flags):
        ax_t.scatter(d_vals[extrap_flags], t_dir_naive[extrap_flags], s=95, facecolors="none", edgecolors="crimson", linewidths=1.8, zorder=5, label="Naive extrap. (20 solves)")
    ax_t.plot(d_vals, t_dir_lu, "^-", color="darkorange", linewidth=2.1, markersize=6, label=r"Direct LU-reused: $O(u^3 + d \cdot u^2)$")
    ax_t.plot(d_vals, t_adj, "o-", color="darkblue", linewidth=2.4, markersize=6.5, label=r"Adjoint (Coroll. 1): $O(u^3 + n^2)$ (784D)")

    ax_t.set_xscale("log")
    ax_t.set_yscale("log")
    ax_t.set_xticks(d_vals)
    ax_t.set_xticklabels([str(int(x)) for x in d_vals])
    ax_t.set_xlabel("Number of Optimized Scale Parameters $d$", fontsize=10.5)
    ax_t.set_ylabel("Gradient Wall-Clock Time [s] (log scale)", fontsize=10.5)
    ax_t.set_title("Gradient Scalability on MNIST_bin ($n=2200, u=2108$)", fontsize=11.5, fontweight="bold")
    ax_t.legend(loc="upper left", fontsize=8.8)
    ax_t.grid(True, which="both", alpha=0.28)

    ax_sp.plot(d_vals, sp_naive, "s--", color="crimson", linewidth=2.1, markersize=6, label=r"Speedup: Direct Naive / Adjoint")
    ax_sp.plot(d_vals, sp_lu, "^-", color="darkorange", linewidth=2.1, markersize=6, label=r"Speedup: Direct LU / Adjoint")
    ax_sp.axhline(1.0, color="dimgray", linestyle=":", linewidth=1.2)
    ax_sp.set_xscale("log")
    ax_sp.set_yscale("log")
    ax_sp.set_xticks(d_vals)
    ax_sp.set_xticklabels([str(int(x)) for x in d_vals])
    ax_sp.set_xlabel("Number of Optimized Scale Parameters $d$", fontsize=10.5)
    ax_sp.set_ylabel("Speedup Factor ($t_{\\mathrm{dir}} / t_{\\mathrm{adj}}$)", fontsize=10.5)
    ax_sp.set_title("Adjoint Speedup & Algebraic Equivalence ($d=784$)", fontsize=11.5, fontweight="bold")
    ax_sp.legend(loc="upper left", fontsize=9.0)
    ax_sp.grid(True, which="both", alpha=0.28)

    row_784 = bench_rows[-1]
    verify_box = (
        f"Exact Equivalence at $d=784$:\n"
        f"$\\|\\nabla_{{\\mathrm{{dir}}}} - \\nabla_{{\\mathrm{{adj}}}}\\|_\\infty = {row_784['max_abs_err']:.2e}$\n"
        f"Rel. $L_2$ error $= {row_784['rel_l2_err']:.2e}$\n"
        f"Speedup vs LU: ${row_784['speedup_lu_vs_adj']:.1f}\\times$\n"
        f"Speedup vs Naive: ${row_784['speedup_naive_vs_adj']:.0f}\\times$"
    )
    ax_sp.text(
        0.97, 0.06, verify_box,
        transform=ax_sp.transAxes,
        ha="right", va="bottom",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="whitesmoke", edgecolor="navy", alpha=0.92),
    )

    plt.tight_layout()
    fig2.savefig(figures_dir / "phase3_gradient_direct_vs_adjoint.png", dpi=300, bbox_inches="tight")
    fig2.savefig(figures_dir / "phase3_gradient_direct_vs_adjoint.pdf", bbox_inches="tight")
    plt.close(fig2)

    # -------------------------------------------------------------------------
    # FIGURE 3: phase3_gd_trajectories (2x2, Trial 0)
    # -------------------------------------------------------------------------
    fig3, axes3 = plt.subplots(2, 2, figsize=(14.5, 9.8))
    for r_idx, l_val in enumerate(REGIMES):
        u_val = n_samples - l_val
        t3_rows = [r for r in trajectory_rows if r["l"] == l_val and r["method"] == "Direct GD 1D" and r["trial"] == 0]
        t4_rows = [r for r in trajectory_rows if r["l"] == l_val and r["method"] == "Adjoint GD 784D" and r["trial"] == 0]

        it3 = [r["iter"] for r in t3_rows]
        ent3 = [r["entropy"] for r in t3_rows]
        acc3 = [r["acc_cmn"] * 100.0 for r in t3_rows]
        ll3 = [r["log_loss"] for r in t3_rows]

        it4 = [r["iter"] for r in t4_rows]
        ent4 = [r["entropy"] for r in t4_rows]
        acc4 = [r["acc_cmn"] * 100.0 for r in t4_rows]
        ll4 = [r["log_loss"] for r in t4_rows]

        h_fix_t0 = method_trial_records[(l_val, "Manual Fixed (0.50 d_med)")][0]["entropy_final"]
        h_scan_t0 = method_trial_records[(l_val, "Entropy + PageRank 1D")][0]["entropy_final"]

        # Col 0: Entropy convergence
        ax_e = axes3[r_idx, 0]
        ax_e.plot(it3, ent3, "o-", color="darkorange", linewidth=2.1, markersize=4.5, label="Direct GD 1D (Isotropic)")
        ax_e.plot(it4, ent4, "s-", color="darkblue", linewidth=2.2, markersize=4.2, label="Adjoint GD 784D (Anisotropic)")
        ax_e.axhline(h_fix_t0, color="dimgray", linestyle="--", linewidth=1.4, label=f"Manual Fixed ({h_fix_t0:.3f})")
        ax_e.axhline(h_scan_t0, color="teal", linestyle=":", linewidth=1.7, label=f"Entropy Scan 1D ({h_scan_t0:.3f})")
        ax_e.set_xlabel("GD Iteration $t$", fontsize=10)
        ax_e.set_ylabel(r"CMN Entropy $H_{0.01}(t)$ ($\ln$)", fontsize=10)
        ax_e.set_title(f"MNIST_bin ($l={l_val}, u={u_val}$, Trial 0): Entropy Minimization", fontsize=11, fontweight="bold")
        ax_e.legend(loc="upper right", fontsize=8.5)
        ax_e.grid(True, alpha=0.28)

        # Col 1: Accuracy & Log-Loss evolution
        ax_m = axes3[r_idx, 1]
        l_a3 = ax_m.plot(it3, acc3, "o-", color="darkorange", linewidth=2.0, markersize=4.2, label="Acc 1D (%)")
        l_a4 = ax_m.plot(it4, acc4, "s-", color="darkblue", linewidth=2.2, markersize=4.2, label="Acc 784D (%)")
        ax_m.set_xlabel("GD Iteration $t$", fontsize=10)
        ax_m.set_ylabel(r"CMN Accuracy on $U$ (%)", color="darkblue", fontsize=10)
        ax_m.tick_params(axis="y", labelcolor="darkblue")

        ax_ml = ax_m.twinx()
        l_l3 = ax_ml.plot(it3, ll3, "o--", color="darkorange", alpha=0.65, linewidth=1.6, markersize=3.5, label="Log-Loss 1D")
        l_l4 = ax_ml.plot(it4, ll4, "s--", color="crimson", alpha=0.85, linewidth=1.8, markersize=3.5, label="Log-Loss 784D")
        ax_ml.set_ylabel("CMN Log-Loss on $U$", color="crimson", fontsize=10)
        ax_ml.tick_params(axis="y", labelcolor="crimson")

        lines = l_a3 + l_a4 + l_l3 + l_l4
        labels = [ln.get_label() for ln in lines]
        ax_m.legend(lines, labels, loc="center right", fontsize=8.3)
        ax_m.set_title(f"MNIST_bin ($l={l_val}, u={u_val}$, Trial 0): Accuracy & Calibration Along Descent", fontsize=11, fontweight="bold")
        ax_m.grid(True, alpha=0.28)

    plt.tight_layout()
    fig3.savefig(figures_dir / "phase3_gd_trajectories.png", dpi=300, bbox_inches="tight")
    fig3.savefig(figures_dir / "phase3_gd_trajectories.pdf", bbox_inches="tight")
    plt.close(fig3)

    # -------------------------------------------------------------------------
    # FIGURE 4: phase3_mnist_sigma_map (2x4, Zhu et al. Fig. 6 replica)
    # -------------------------------------------------------------------------
    fig4, axes4 = plt.subplots(2, 4, figsize=(16.5, 8.6))

    mean_maps = {92: l92_mean, 10: l10_mean}
    trial0_maps = {92: l92_all[0], 10: l10_all[0]}
    mask_2d = active_pixel_mask.reshape(28, 28)

    # Shared symmetric range for log10(sigma_d* / sigma_0) across both regimes
    log_ratios = {}
    relevances = {}
    max_abs_log = 0.25
    rel_vmax = 0.0
    for l_val in REGIMES:
        lr = np.log10(mean_maps[l_val] / sigma_fix).reshape(28, 28)
        rel = (1.0 / (mean_maps[l_val] ** 2)).reshape(28, 28)
        log_ratios[l_val] = np.ma.masked_where(~mask_2d, lr)
        relevances[l_val] = np.ma.masked_where(~mask_2d, rel)
        max_abs_log = max(max_abs_log, float(np.max(np.abs(lr[mask_2d]))))
        rel_vmax = max(rel_vmax, float(np.percentile(rel[mask_2d], 99.5)))

    cmap_div = plt.get_cmap("RdBu_r").copy()
    cmap_div.set_bad(color="#d4d4d4")
    norm_div = TwoSlopeNorm(vmin=-max_abs_log, vcenter=0.0, vmax=max_abs_log)

    cmap_rel = plt.get_cmap("inferno").copy()
    cmap_rel.set_bad(color="#2b2b2b")

    for r_idx, l_val in enumerate(REGIMES):
        corr_t0 = float(
            np.corrcoef(
                np.log10(mean_maps[l_val][active_pixel_mask] / sigma_fix),
                np.log10(trial0_maps[l_val][active_pixel_mask] / sigma_fix),
            )[0, 1]
        )

        # Col 0: Mean Digit "1"
        ax0 = axes4[r_idx, 0]
        ax0.imshow(mean_digit1, cmap="gray_r", vmin=0.0, vmax=1.0)
        ax0.set_title(f"$l={l_val}$: Mean Digit \"1\"", fontsize=11, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])

        # Col 1: Mean Digit "2"
        ax1 = axes4[r_idx, 1]
        ax1.imshow(mean_digit2, cmap="gray_r", vmin=0.0, vmax=1.0)
        ax1.set_title(f"$l={l_val}$: Mean Digit \"2\"", fontsize=11, fontweight="bold")
        ax1.set_xticks([])
        ax1.set_yticks([])

        # Col 2: log10(sigma_d* / sigma_0)
        ax2 = axes4[r_idx, 2]
        im2 = ax2.imshow(log_ratios[l_val], cmap=cmap_div, norm=norm_div)
        ax2.set_title(
            f"$l={l_val}$: $\\log_{{10}}(\\sigma_d^* / \\sigma^{{(0)}})$ (5-trial mean)\n"
            f"Blue=sharpened, Red=suppressed (r vs T0={corr_t0:.2f})",
            fontsize=9.8, fontweight="bold",
        )
        ax2.set_xticks([])
        ax2.set_yticks([])
        fig4.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

        # Col 3: Pixel relevance 1 / sigma_d*^2
        ax3 = axes4[r_idx, 3]
        im3 = ax3.imshow(relevances[l_val], cmap=cmap_rel, vmin=0.0, vmax=rel_vmax)
        ax3.set_title(
            f"$l={l_val}$: Pixel Relevance $1 / (\\sigma_d^*)^2$\n(Active pixels; border masked)",
            fontsize=10.0, fontweight="bold",
        )
        ax3.set_xticks([])
        ax3.set_yticks([])
        fig4.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    fig4.suptitle(
        "Phase 3 — Learned Anisotropic Feature Scales on MNIST_bin (\"1\" vs \"2\"): "
        "Zhu et al. (2003) Fig. 6 Replica & Stability Across $l=92$ vs $l=10$",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig4.savefig(figures_dir / "phase3_mnist_sigma_map.png", dpi=300, bbox_inches="tight")
    fig4.savefig(figures_dir / "phase3_mnist_sigma_map.pdf", bbox_inches="tight")
    plt.close(fig4)

    print("  Saved phase3_entropy_smoothing_1d.{png,pdf}")
    print("  Saved phase3_gradient_direct_vs_adjoint.{png,pdf}")
    print("  Saved phase3_gd_trajectories.{png,pdf}")
    print("  Saved phase3_mnist_sigma_map.{png,pdf}")
    print("\n" + "=" * 92)
    print("PHASE 3 COMPLETE.")
    print("=" * 92)


if __name__ == "__main__":
    run_phase3_sigma_study()
