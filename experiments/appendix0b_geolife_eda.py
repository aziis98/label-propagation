"""
Appendix 0-bis: Anti-Data-Leakage Diagnostic EDA on Prepared Geolife Data.

Verifies the 5 structural and topological assumptions of Harmonic Energy
Minimization prior to running Appendix 1-5 benchmarks, WITHOUT using test/unlabeled
labels y to tune sigma or k:
1. Scale & anisotropy (X_raw vs X_std, pairwise distance share from (x_m, y_m)).
2. Absence of residual sentinels/outliers (-777, NaN/Inf, v>45, |a|>15) and
   dense RBF degree check deg_min(W) > 0 for c in {0.20, 0.35, 0.50} * d_med.
3. Stationary / duplicate points (ds < 0.5 m, v < 0.1 m/s, ||x_i-x_j|| < 1e-6)
   and k-NN connectivity analysis (k=5, 10, symmetrization='average').
4. Pairwise Euclidean distance quantiles and 1-NN distance window on X_std
   for Geolife_bin and Geolife_4 (Balanced & Natural Imbalanced).
5. Class balance, distinct traj_id counts/lengths, split feasibility, and 2D
   500m x 500m spatial overlap across modes.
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
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import compute_median_distance, load_geolife, sample_stratified_split, sample_trajectory_split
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


@cached_step(
    outputs=[
        "results/metrics/appendix0b_geolife_eda_report.json",
        "results/metrics/appendix0b_geolife_eda_summary.csv",
        "results/figures/appendix0b_geolife_eda_diagnostics.png",
        "results/figures/appendix0b_geolife_eda_diagnostics.pdf",
    ],
    name="Appendix 0-bis (Geolife EDA)",
)
def run_appendix0b_geolife_eda() -> dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 92)
    print("APPENDIX 0-BIS: Geolife Anti-Leakage Diagnostic EDA (5 Structural Checks)")
    print("=" * 92)

    npz_path = PROJECT_ROOT / "data" / "geolife_processed.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found at {npz_path}. Run appendix0_geolife_prep.py first."
        )

    raw_npz = np.load(npz_path, allow_pickle=False)
    X_raw = raw_npz["X_raw"].astype(np.float64)
    X_std = raw_npz["X_std"].astype(np.float64)
    y_4class = raw_npz["y_4class"].astype(np.int64)
    traj_id = raw_npz["traj_id"].astype(np.int64)
    ds_m = raw_npz["ds_m"].astype(np.float64)
    feature_names = [str(f) for f in raw_npz["feature_names"]]
    class_names = [str(c) for c in raw_npz["class_names"]]
    nat_props = raw_npz["natural_class_props"].astype(np.float64)

    geolife_bin = load_geolife(task="binary", n_samples=2200, standardize=True, seed=42)
    geolife_4_bal = load_geolife(task="multiclass", scenario="balanced", n_samples=4000, standardize=True, seed=42)
    geolife_4_nat = load_geolife(task="multiclass", scenario="natural_imbalanced", n_samples=4000, standardize=True, seed=42)

    report: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # CHECK 1: Scale & Anisotropy (X_raw vs X_std)
    # -------------------------------------------------------------------------
    print("\n[Check 1] Feature scales & spatial dominance (X_raw vs X_std)...")
    var_raw = np.var(X_raw, axis=0)
    var_std = np.var(X_std, axis=0)
    total_var_raw = float(np.sum(var_raw))
    total_var_std = float(np.sum(var_std))

    scale_stats: dict[str, Any] = {"raw": {}, "std": {}}
    for d_idx, fname in enumerate(feature_names):
        col_r = X_raw[:, d_idx]
        q25_r, q50_r, q75_r = np.percentile(col_r, [25.0, 50.0, 75.0])
        scale_stats["raw"][fname] = {
            "min": float(np.min(col_r)),
            "max": float(np.max(col_r)),
            "mean": float(np.mean(col_r)),
            "std": float(np.std(col_r)),
            "median": float(q50_r),
            "iqr": float(q75_r - q25_r),
            "var_share": float(var_raw[d_idx] / total_var_raw),
        }
        col_s = X_std[:, d_idx]
        q25_s, q50_s, q75_s = np.percentile(col_s, [25.0, 50.0, 75.0])
        scale_stats["std"][fname] = {
            "min": float(np.min(col_s)),
            "max": float(np.max(col_s)),
            "mean": float(np.mean(col_s)),
            "std": float(np.std(col_s)),
            "median": float(q50_s),
            "iqr": float(q75_s - q25_s),
            "var_share": float(var_std[d_idx] / total_var_std),
        }

    # Pairwise squared Euclidean distance share explained by (x_m, y_m)
    rng = np.random.default_rng(42)
    n_master = len(X_raw)
    pair_i = rng.integers(0, n_master, size=100_000)
    pair_j = rng.integers(0, n_master, size=100_000)
    diff_mask = pair_i != pair_j
    pair_i, pair_j = pair_i[diff_mask], pair_j[diff_mask]

    d2_raw_total = np.sum((X_raw[pair_i] - X_raw[pair_j]) ** 2, axis=1)
    d2_raw_xy = np.sum((X_raw[pair_i, :2] - X_raw[pair_j, :2]) ** 2, axis=1)
    d2_std_total = np.sum((X_std[pair_i] - X_std[pair_j]) ** 2, axis=1)
    d2_std_xy = np.sum((X_std[pair_i, :2] - X_std[pair_j, :2]) ** 2, axis=1)

    share_xy_raw = float(np.mean(d2_raw_xy / np.maximum(d2_raw_total, 1e-12)))
    share_xy_std = float(np.mean(d2_std_xy / np.maximum(d2_std_total, 1e-12)))
    c1_status = "PASS" if (share_xy_raw > 0.99 and abs(share_xy_std - 1.0 / 3.0) < 0.10) else "WARN"

    report["check1_scale_anisotropy"] = {
        "status": c1_status,
        "feature_stats": scale_stats,
        "pairwise_d2_xy_share_raw": share_xy_raw,
        "pairwise_d2_xy_share_std": share_xy_std,
    }
    summary_rows.append({
        "check_id": "Check_1_Scale_Anisotropy",
        "status": c1_status,
        "key_metric": f"xy_d2_share_raw={share_xy_raw*100:.3f}%; xy_d2_share_std={share_xy_std*100:.2f}%",
        "detail": (
            f"std(x_m)={scale_stats['raw']['x_m']['std']:.1f}m vs "
            f"std(a)={scale_stats['raw']['a_ms2']['std']:.3f}m/s^2 -> all std=1.0 in X_std"
        ),
    })
    print(f"  [{c1_status}] Pairwise ||dx||^2 share from (x_m, y_m): raw={share_xy_raw*100:.4f}% -> std={share_xy_std*100:.2f}%")

    # -------------------------------------------------------------------------
    # CHECK 2: Residual Sentinels/Outliers & Dense RBF Degree Check
    # -------------------------------------------------------------------------
    print("\n[Check 2] Residual sentinels/outliers & dense RBF node degrees...")
    n_nan = int(np.sum(~np.isfinite(X_raw)) + np.sum(~np.isfinite(X_std)))
    alt_ft_approx = X_raw[:, 5] / 0.3048
    n_sentinel_777 = int(np.sum(np.abs(alt_ft_approx + 777.0) < 0.5))
    min_dist_to_777_m = float(np.min(np.abs(X_raw[:, 5] - (-777.0 * 0.3048))))
    v_max = float(np.max(X_raw[:, 2]))
    a_abs_max = float(np.max(np.abs(X_raw[:, 3])))
    z_min, z_max = float(np.min(X_raw[:, 5])), float(np.max(X_raw[:, 5]))

    assert n_nan == 0, f"Found {n_nan} NaN/Inf values!"
    assert n_sentinel_777 == 0, f"Found {n_sentinel_777} altitude sentinel -777 values!"
    assert v_max <= 45.0 + 1e-9, f"Unphysical speed {v_max} > 45 m/s!"
    assert a_abs_max <= 15.0 + 1e-9, f"Unphysical accel {a_abs_max} > 15 m/s^2!"

    X_bin = geolife_bin["X_std"]
    d_med_bin = compute_median_distance(X_bin, max_samples=2200, seed=42)
    deg_checks: dict[str, Any] = {}
    all_deg_positive = True
    for factor in (0.20, 0.35, 0.50):
        sig = factor * d_med_bin
        solver_tmp = HarmonicSolver(sigma=sig, k_neighbors=None)
        W_tmp = solver_tmp.build_weight_matrix(X_bin)
        degs = np.sum(W_tmp, axis=1)
        deg_min = float(np.min(degs))
        deg_med = float(np.median(degs))
        deg_max = float(np.max(degs))
        if deg_min <= 0.0:
            all_deg_positive = False
        deg_checks[f"{factor:.2f}"] = {
            "sigma": float(sig),
            "deg_min": deg_min,
            "deg_median": deg_med,
            "deg_max": deg_max,
        }
        print(f"    c={factor:.2f}*d_med (sigma={sig:.4f}): deg_min={deg_min:.4e}, deg_med={deg_med:.2f}, deg_max={deg_max:.2f}")

    c2_status = "PASS" if (n_nan == 0 and n_sentinel_777 == 0 and all_deg_positive) else "WARN"
    report["check2_sentinels_and_degrees"] = {
        "status": c2_status,
        "n_nan_inf": n_nan,
        "n_sentinel_777": n_sentinel_777,
        "min_dist_to_neg236_83m": min_dist_to_777_m,
        "v_max_ms": v_max,
        "a_abs_max_ms2": a_abs_max,
        "z_min_m": z_min,
        "z_max_m": z_max,
        "geolife_bin_d_med": float(d_med_bin),
        "dense_rbf_degrees": deg_checks,
    }
    summary_rows.append({
        "check_id": "Check_2_Sentinels_Degrees",
        "status": c2_status,
        "key_metric": f"NaN={n_nan}, -777={n_sentinel_777}, deg_min(0.50)={deg_checks['0.50']['deg_min']:.2e}",
        "detail": (
            f"v_max={v_max:.2f}m/s, |a|_max={a_abs_max:.2f}m/s^2, "
            f"deg_min(0.20)={deg_checks['0.20']['deg_min']:.3e}"
        ),
    })

    # -------------------------------------------------------------------------
    # CHECK 3: Stationary/Duplicate Points & k-NN Connectivity
    # -------------------------------------------------------------------------
    print("\n[Check 3] Stationary/duplicate points & k-NN graph connectivity...")
    stat_ds_master = float(np.mean(ds_m < 0.5))
    stat_v_master = float(np.mean(X_raw[:, 2] < 0.1))
    stat_by_class: dict[str, dict[str, float]] = {}
    for c, cname in enumerate(class_names):
        m = (y_4class == c)
        stat_by_class[cname] = {
            "frac_ds_lt_0_5m": float(np.mean(ds_m[m] < 0.5)),
            "frac_v_lt_0_1ms": float(np.mean(X_raw[m, 2] < 0.1)),
        }

    # Exact/near-duplicate pairs on Geolife_bin X_std
    dists_bin_vec = pdist(X_bin, metric="euclidean")
    n_pairs_bin = len(dists_bin_vec)
    n_exact_dup_pairs = int(np.sum(dists_bin_vec < 1e-6))
    frac_dup_pairs = float(n_exact_dup_pairs / max(n_pairs_bin, 1))

    # k-NN connectivity check on Geolife_bin
    knn_conn: dict[str, Any] = {}
    sigma_ref = 0.50 * d_med_bin
    L_ref, U_ref = sample_stratified_split(geolife_bin["y"], l=10, seed=42)
    for k_val in (5, 10):
        solver_k = HarmonicSolver(
            sigma=sigma_ref,
            k_neighbors=k_val,
            knn_symmetrization="average",
        )
        W_k = solver_k.build_weight_matrix(X_bin)
        info_k = solver_k.analyze_connectivity(W_k, L_ref, U_ref)
        _, comp_labels = connected_components(W_k > 0, directed=False)
        _, comp_counts = np.unique(comp_labels, return_counts=True)
        comp_sizes = sorted([int(s) for s in comp_counts], reverse=True)
        n_comp = int(info_k["n_components"])
        largest_sz = int(comp_sizes[0]) if comp_sizes else 0
        n_micro = int(n_comp - 1)
        n_isolated = int(np.sum(np.sum(W_k, axis=1) <= 0.0))
        knn_conn[str(k_val)] = {
            "n_components": n_comp,
            "largest_component": largest_sz,
            "largest_frac": float(largest_sz / len(X_bin)),
            "n_micro_components": n_micro,
            "micro_component_sizes": [int(s) for s in comp_sizes[1:]],
            "isolated_nodes": n_isolated,
            "n_seedless_components_l10": int(info_k["n_seedless_components"]),
            "n_isolated_unlabeled_l10": int(info_k["n_isolated_unlabeled"]),
        }
        print(
            f"    k={k_val:2d}: n_comp={n_comp}, giant={largest_sz}/{len(X_bin)} "
            f"({largest_sz/len(X_bin)*100:.2f}%), micro={n_micro}, isolated={n_isolated}"
        )

    c3_status = "PASS" if (knn_conn["10"]["largest_frac"] >= 0.99 and knn_conn["10"]["isolated_nodes"] == 0) else "WARN"
    report["check3_stationary_and_knn"] = {
        "status": c3_status,
        "master_frac_ds_lt_0_5m": stat_ds_master,
        "master_frac_v_lt_0_1ms": stat_v_master,
        "stationary_by_class": stat_by_class,
        "geolife_bin_near_dup_pairs_lt_1e_6": n_exact_dup_pairs,
        "geolife_bin_near_dup_pair_frac": frac_dup_pairs,
        "knn_connectivity_geolife_bin": knn_conn,
    }
    summary_rows.append({
        "check_id": "Check_3_Stationary_kNN",
        "status": c3_status,
        "key_metric": (
            f"ds<0.5m={stat_ds_master*100:.1f}%, v<0.1={stat_v_master*100:.1f}%, "
            f"k10_comp={knn_conn['10']['n_components']}"
        ),
        "detail": (
            f"near_dup_pairs={n_exact_dup_pairs}; "
            f"k5_comp={knn_conn['5']['n_components']} (giant={knn_conn['5']['largest_component']}), "
            f"k10_comp={knn_conn['10']['n_components']} (giant={knn_conn['10']['largest_component']})"
        ),
    })

    # -------------------------------------------------------------------------
    # CHECK 4: Pairwise Euclidean Distance Quantiles & d_1NN Window
    # -------------------------------------------------------------------------
    print("\n[Check 4] Pairwise distance quantiles & 1-NN distance window on X_std...")
    q_levels = [1, 5, 25, 50, 75, 95, 99]
    dist_summaries: dict[str, Any] = {}
    dist_vectors_for_plot: dict[str, np.ndarray] = {}

    for label, ds_dict in [
        ("Geolife_bin", geolife_bin),
        ("Geolife_4_Balanced", geolife_4_bal),
        ("Geolife_4_Natural_Imbalanced", geolife_4_nat),
    ]:
        Xs = ds_dict["X_std"]
        if len(Xs) > 2500:
            sub = rng.choice(len(Xs), size=2500, replace=False)
            p_vec = pdist(Xs[sub], metric="euclidean")
        else:
            p_vec = pdist(Xs, metric="euclidean")
        q_vals = np.percentile(p_vec, q_levels)
        nn = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(Xs)
        nn_dists, _ = nn.kneighbors(Xs)
        d1nn = nn_dists[:, 1]
        d1nn_q = np.percentile(d1nn, [0, 5, 50, 95, 100])
        dist_summaries[label] = {
            "n": int(len(Xs)),
            "pairwise_quantiles": {f"p{ql}": float(qv) for ql, qv in zip(q_levels, q_vals)},
            "d_med": float(q_vals[3]),
            "d_1nn": {
                "min": float(d1nn_q[0]),
                "p5": float(d1nn_q[1]),
                "median": float(d1nn_q[2]),
                "p95": float(d1nn_q[3]),
                "max": float(d1nn_q[4]),
            },
        }
        dist_vectors_for_plot[label] = p_vec
        print(
            f"    {label:<28} | d_med={q_vals[3]:.4f} | p5={q_vals[1]:.4f}, p95={q_vals[5]:.4f} | "
            f"d_1NN_med={d1nn_q[2]:.4f}"
        )

    c4_status = "PASS"
    report["check4_distance_distributions"] = {
        "status": c4_status,
        "datasets": dist_summaries,
    }
    summary_rows.append({
        "check_id": "Check_4_Distance_Window",
        "status": c4_status,
        "key_metric": (
            f"d_med(bin)={dist_summaries['Geolife_bin']['d_med']:.4f}, "
            f"d_med(4bal)={dist_summaries['Geolife_4_Balanced']['d_med']:.4f}"
        ),
        "detail": (
            f"bin[p5,p95]=[{dist_summaries['Geolife_bin']['pairwise_quantiles']['p5']:.2f}, "
            f"{dist_summaries['Geolife_bin']['pairwise_quantiles']['p95']:.2f}], "
            f"d_1NN_med={dist_summaries['Geolife_bin']['d_1nn']['median']:.3f}"
        ),
    })

    # -------------------------------------------------------------------------
    # CHECK 5: Class Balance, traj_id Counts & 2D Spatial Overlap
    # -------------------------------------------------------------------------
    print("\n[Check 5] Class balance, trajectory lengths & 2D 500m spatial overlap...")
    class_summary: dict[str, Any] = {}
    for c, cname in enumerate(class_names):
        m = (y_4class == c)
        tids_c = traj_id[m]
        _, cnts = np.unique(tids_c, return_counts=True)
        class_summary[cname] = {
            "master_points": int(np.sum(m)),
            "natural_prop": float(nat_props[c]),
            "n_trajectories": int(len(cnts)),
            "traj_len_min": int(np.min(cnts)),
            "traj_len_median": float(np.median(cnts)),
            "traj_len_max": int(np.max(cnts)),
            "n_trajectories_ge_5pts": int(np.sum(cnts >= 5)),
        }

    # Verify trajectory split feasibility explicitly
    L_bin_tr, U_bin_tr = sample_trajectory_split(geolife_bin["y"], geolife_bin["traj_id"], n_trajs_per_class=3, seed=42)
    L_4_tr, U_4_tr = sample_trajectory_split(geolife_4_nat["y"], geolife_4_nat["traj_id"], n_trajs_per_class=3, seed=42)
    split_feasibility = {
        "binary_l80_ok": bool(np.sum(geolife_bin["y"] == 0) >= 40 and np.sum(geolife_bin["y"] == 1) >= 40),
        "multiclass_l200_ok": bool(all(np.sum(geolife_4_nat["y"] == c) >= 50 for c in range(4))),
        "binary_traj_3perclass_L": int(len(L_bin_tr)),
        "binary_traj_3perclass_U": int(len(U_bin_tr)),
        "multiclass_traj_3perclass_L": int(len(L_4_tr)),
        "multiclass_traj_3perclass_U": int(len(U_4_tr)),
    }

    # 500m x 500m spatial grid overlap
    cell_x = np.floor(X_raw[:, 0] / 500.0).astype(np.int64)
    cell_y = np.floor(X_raw[:, 1] / 500.0).astype(np.int64)
    cell_classes: dict[tuple[int, int], set[int]] = {}
    for cx, cy, yc in zip(cell_x, cell_y, y_4class):
        key = (int(cx), int(cy))
        s = cell_classes.get(key)
        if s is None:
            cell_classes[key] = {int(yc)}
        else:
            s.add(int(yc))

    multi_class_cells = {k for k, v in cell_classes.items() if len(v) >= 2}
    frac_points_in_multiclass_cells_4 = float(
        np.mean([(int(cx), int(cy)) in multi_class_cells for cx, cy in zip(cell_x, cell_y)])
    )
    frac_cells_multiclass_4 = float(len(multi_class_cells) / max(len(cell_classes), 1))

    # Binary 500m overlap (walk vs car/bus on Geolife_bin)
    Xb_raw = geolife_bin["X_raw"]
    yb = geolife_bin["y"]
    cx_b = np.floor(Xb_raw[:, 0] / 500.0).astype(np.int64)
    cy_b = np.floor(Xb_raw[:, 1] / 500.0).astype(np.int64)
    bin_cells: dict[tuple[int, int], set[int]] = {}
    for cx, cy, yv in zip(cx_b, cy_b, yb):
        key = (int(cx), int(cy))
        s = bin_cells.get(key)
        if s is None:
            bin_cells[key] = {int(yv)}
        else:
            s.add(int(yv))
    bin_mixed_cells = {k for k, v in bin_cells.items() if len(v) == 2}
    frac_points_mixed_bin = float(
        np.mean([(int(cx), int(cy)) in bin_mixed_cells for cx, cy in zip(cx_b, cy_b)])
    )

    c5_status = "PASS" if (
        split_feasibility["binary_l80_ok"]
        and split_feasibility["multiclass_l200_ok"]
        and frac_points_in_multiclass_cells_4 >= 0.40
    ) else "WARN"
    report["check5_balance_trajs_overlap"] = {
        "status": c5_status,
        "class_summary": class_summary,
        "split_feasibility": split_feasibility,
        "spatial_overlap_500m": {
            "total_occupied_cells_4class": int(len(cell_classes)),
            "multiclass_cells_ge2_modes": int(len(multi_class_cells)),
            "frac_cells_multiclass_4class": frac_cells_multiclass_4,
            "frac_points_in_multiclass_cells_4class": frac_points_in_multiclass_cells_4,
            "geolife_bin_occupied_cells": int(len(bin_cells)),
            "geolife_bin_mixed_cells": int(len(bin_mixed_cells)),
            "geolife_bin_frac_points_in_mixed_cells": frac_points_mixed_bin,
        },
    }
    summary_rows.append({
        "check_id": "Check_5_Balance_Overlap",
        "status": c5_status,
        "key_metric": (
            f"pts_overlap_500m(4cls)={frac_points_in_multiclass_cells_4*100:.1f}%, "
            f"(bin)={frac_points_mixed_bin*100:.1f}%"
        ),
        "detail": (
            f"trajs={ {k: v['n_trajectories'] for k, v in class_summary.items()} }; "
            f"bin_3traj_L={split_feasibility['binary_traj_3perclass_L']}"
        ),
    })
    print(
        f"  [{c5_status}] 500m spatial overlap: 4-class pts in mixed cells = {frac_points_in_multiclass_cells_4*100:.1f}%, "
        f"binary pts in mixed cells = {frac_points_mixed_bin*100:.1f}%"
    )

    # Save report JSON & summary CSV
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    report["elapsed_sec"] = float(time.perf_counter() - t_start)
    report_path = metrics_dir / "appendix0b_geolife_eda_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    _save_csv(metrics_dir / "appendix0b_geolife_eda_summary.csv", summary_rows)
    print(f"\n  Saved {report_path} and appendix0b_geolife_eda_summary.csv")

    # -------------------------------------------------------------------------
    # Figure: appendix0b_geolife_eda_diagnostics.{png,pdf} (2x2)
    # -------------------------------------------------------------------------
    print("\nGenerating appendix0b_geolife_eda_diagnostics.{png,pdf}...")
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))

    # Panel (1): Raw feature std (log) vs X_std (=1)
    ax1 = axes[0, 0]
    x_pos = np.arange(len(feature_names))
    raw_stds = [scale_stats["raw"][fn]["std"] for fn in feature_names]
    std_stds = [scale_stats["std"][fn]["std"] for fn in feature_names]
    w_bar = 0.36
    ax1.bar(x_pos - w_bar / 2, raw_stds, width=w_bar, color="#d62728", alpha=0.82, label=r"$X_{\mathrm{raw}}$ (Physical Units)")
    ax1.bar(x_pos + w_bar / 2, std_stds, width=w_bar, color="#1f77b4", alpha=0.85, label=r"$X_{\mathrm{std}}$ (Z-Score = 1.0)")
    ax1.set_yscale("log")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([r"$x_m$", r"$y_m$", r"$v$", r"$a$", r"$|\Delta\theta|$", r"$z_m$"], fontsize=10.5)
    ax1.set_ylabel("Feature Standard Deviation (log scale)", fontsize=10)
    ax1.set_title(
        f"(1) Scale Anisotropy: $X_{{\\mathrm{{raw}}}}$ ($\\|\\Delta x\\|^2_{{xy}}={share_xy_raw*100:.2f}\\%$) vs $X_{{\\mathrm{{std}}}}$ ({share_xy_std*100:.1f}%)",
        fontsize=11, fontweight="bold",
    )
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, axis="y", alpha=0.3)

    # Panel (2): Pairwise distance histograms on X_std
    ax2 = axes[0, 1]
    bins_d = np.linspace(0.0, 10.5, 65)
    ax2.hist(dist_vectors_for_plot["Geolife_bin"], bins=bins_d, density=True, alpha=0.50,
             color="#1f77b4", label=r"$\mathrm{Geolife\_bin}$ ($n=2200$)")
    ax2.hist(dist_vectors_for_plot["Geolife_4_Balanced"], bins=bins_d, density=True, alpha=0.40,
             color="#ff7f0e", histtype="step", linewidth=2.0, label=r"$\mathrm{Geolife\_4\_Balanced}$")
    p5_b = dist_summaries["Geolife_bin"]["pairwise_quantiles"]["p5"]
    dmed_b = dist_summaries["Geolife_bin"]["d_med"]
    p95_b = dist_summaries["Geolife_bin"]["pairwise_quantiles"]["p95"]
    ax2.axvline(p5_b, color="darkgreen", linestyle=":", linewidth=1.8, label=f"5th pct = {p5_b:.2f}")
    ax2.axvline(dmed_b, color="crimson", linestyle="--", linewidth=2.0, label=f"$d_{{\\mathrm{{med}}}}$ = {dmed_b:.2f}")
    ax2.axvline(p95_b, color="purple", linestyle=":", linewidth=1.8, label=f"95th pct = {p95_b:.2f}")
    ax2.set_xlabel(r"Pairwise Euclidean Distance $\|x_i - x_j\|_2$ on $X_{\mathrm{std}}$", fontsize=10)
    ax2.set_ylabel("Density", fontsize=10)
    ax2.set_title("(2) Pairwise Distance Distribution & Scale Window", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    # Panel (3): Stationary fractions & 5th-NN 2D spatial density (m) per class
    ax3 = axes[1, 0]
    c_pos = np.arange(len(class_names))
    frac_v = [stat_by_class[cn]["frac_v_lt_0_1ms"] * 100.0 for cn in class_names]
    frac_ds = [stat_by_class[cn]["frac_ds_lt_0_5m"] * 100.0 for cn in class_names]
    # 5th-NN spatial distance in meters within each class
    d5_med_m = []
    for c in range(4):
        Xc_xy = X_raw[y_4class == c, :2]
        nn5 = NearestNeighbors(n_neighbors=6, metric="euclidean").fit(Xc_xy)
        dists5, _ = nn5.kneighbors(Xc_xy)
        d5_med_m.append(float(np.median(dists5[:, 5])))

    ax3.bar(c_pos - 0.18, frac_v, width=0.34, color="#2ca02c", alpha=0.80, label=r"$v < 0.1\,$m/s (%)")
    ax3.bar(c_pos + 0.18, frac_ds, width=0.34, color="#9467bd", alpha=0.75, label=r"$\Delta s < 0.5\,$m (%)")
    ax3.set_xticks(c_pos)
    ax3.set_xticklabels(["Walk", "Bike", "Bus", "Car/Taxi"], fontsize=10.5)
    ax3.set_ylabel("Stationary Points (%)", fontsize=10, color="#2ca02c")
    ax3.tick_params(axis="y", labelcolor="#2ca02c")
    ax3.grid(True, axis="y", alpha=0.28)

    ax3_r = ax3.twinx()
    ax3_r.plot(c_pos, d5_med_m, "o-", color="#d62728", linewidth=2.2, markersize=7, label="Median 5-NN 2D Dist [m]")
    ax3_r.set_ylabel("Median 5th-NN 2D Distance [m]", fontsize=10, color="#d62728")
    ax3_r.tick_params(axis="y", labelcolor="#d62728")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5)
    ax3.set_title("(3) Traffic Stops & Local 2D Density Contrast by Mode", fontsize=11, fontweight="bold")

    # Panel (4): Points & distinct traj_id counts per class
    ax4 = axes[1, 1]
    pts_c = [class_summary[cn]["master_points"] for cn in class_names]
    trj_c = [class_summary[cn]["n_trajectories"] for cn in class_names]
    colors_c = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    bars4 = ax4.bar(c_pos - 0.18, pts_c, width=0.35, color=colors_c, alpha=0.85, label="Points in Master Pool")
    for b, val in zip(bars4, pts_c):
        ax4.text(b.get_x() + b.get_width() / 2.0, val + 25, f"{val}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax4.set_xticks(c_pos)
    ax4.set_xticklabels(["Walk", "Bike", "Bus", "Car/Taxi"], fontsize=10.5)
    ax4.set_ylabel("Points Count", fontsize=10)
    ax4.set_ylim(0, max(pts_c) * 1.18)
    ax4.grid(True, axis="y", alpha=0.28)

    ax4_r = ax4.twinx()
    bars4r = ax4_r.bar(c_pos + 0.18, trj_c, width=0.35, color="slategray", alpha=0.72, hatch="//", label="Distinct traj_id")
    for b, val in zip(bars4r, trj_c):
        ax4_r.text(b.get_x() + b.get_width() / 2.0, val + 0.6, f"{val}", ha="center", va="bottom", fontsize=8.5)
    ax4_r.set_ylabel("Distinct Trajectories (traj_id)", fontsize=10, color="darkslategray")
    ax4_r.set_ylim(0, max(trj_c) * 1.25)
    h4a, l4a = ax4.get_legend_handles_labels()
    h4b, l4b = ax4_r.get_legend_handles_labels()
    ax4.legend(h4a + h4b, l4a + l4b, loc="upper right", fontsize=8.5)
    ax4.set_title("(4) Master Pool Size & Trajectory Diversity per Class", fontsize=11, fontweight="bold")

    plt.tight_layout()
    fig.savefig(figures_dir / "appendix0b_geolife_eda_diagnostics.png", dpi=300, bbox_inches="tight")
    fig.savefig(figures_dir / "appendix0b_geolife_eda_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {figures_dir / 'appendix0b_geolife_eda_diagnostics.png'} and .pdf")
    print(f"\n[OK] Appendix 0-bis completed in {report['elapsed_sec']:.2f}s.")
    return report


if __name__ == "__main__":
    run_appendix0b_geolife_eda()
