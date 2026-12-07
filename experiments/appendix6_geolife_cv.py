"""
Appendix 6: leakage-free nested cross-validation of the harmonic model on Geolife.

WHAT THIS SCRIPT DOES (introductory paragraph)
----------------------------------------------
This script sets up and runs the cross-validation protocol of the harmonic
energy-minimization model (Zhu, Ghahramani & Lafferty, ICML 2003) on the real GPS data
of Microsoft GeoLife, already cleaned and stored in `data/geolife_processed.npz`. Up to
Appendix 5, the hyperparameters of the model were fixed by hand (sigma = 0.50 x d_med)
or swept and then compared directly on the labels of the unlabeled points: the reported
scores were therefore *selection* scores, optimistic by construction, and obtained on
splits where points of the same GPS trajectory could end up both as a labeled seed and
as an evaluated point — two consecutive points of a trajectory being almost identical,
this amounts to evaluating the model on its own seeds. The present script fixes these
two biases. For the binary dataset Geolife_bin (walk versus car/bus, n = 2200) and for
the multiclass dataset Geolife_4 (walk / bike / bus / car, n = 4000), it runs a nested
cross-validation with disjoint-trajectory folds: an outer loop of 5 folds provides the
performance estimate, and inside each training fold an inner loop of 3 folds chooses the
hyperparameters (scale sigma of the RBF kernel expressed in multiples of the median
distance d_med, degree k of the sparse k-NN graph or dense graph, and decision rule
'thresh' versus Class Mass Normalization). The protocol is repeated for several
labeling budgets (few labels, intermediate budget, then the whole training fold
labeled) and for several draws of the labeled subset. On top of the nested estimate,
the script produces three control elements: the complete inner score surface over the
(sigma, k) grid, which shows where the optimum lies and how flat it is; an "oracle"
bound obtained by choosing the hyperparameter directly on the test fold, whose gap to
the nested estimate quantifies the optimism of the selection; and a comparison of three
splitting protocols with a fixed model (disjoint trajectories, disjoint users, naive
point-wise split) that directly quantifies the information leak due to the temporal
correlation of the GPS points. The supervised 1-NN reference, trained on exactly the
same labeled sets, is computed everywhere to measure the net benefit of
semi-supervision. All outputs are deterministic for a fixed seed and written to
`results/metrics/appendix6_*` and `results/figures/appendix6_*`.

OUTPUTS
-------
results/metrics/appendix6_geolife_cv_inner_grid.csv  : inner score of each (config, fold, budget, draw).
results/metrics/appendix6_geolife_cv_outer_grid.csv  : outer score of each config (used for the oracle).
results/metrics/appendix6_geolife_cv_selection.csv   : selected config and outer score, fold by fold.
results/metrics/appendix6_geolife_cv_summary.csv     : aggregation per budget (main result).
results/metrics/appendix6_geolife_cv_protocols.csv   : comparison of the 3 splitting protocols.
results/metrics/appendix6_geolife_cv_report.json     : metadata, grid, audit of the fold composition.
results/figures/appendix6_geolife_cv_diagnostics.png/.pdf : 2 x 3 summary figure.

Usage
-----
    uv run python experiments/appendix6_geolife_cv.py            # default grid (~20 min)
    uv run python experiments/appendix6_geolife_cv.py --quick    # quick check (~1 min)
    uv run python experiments/appendix6_geolife_cv.py --full-grid
    uv run python experiments/appendix6_geolife_cv.py --replot   # figure only, from the CSV files
    uv run python main.py --phase cv
"""

from __future__ import annotations

import os

# Cap BLAS parallelism: the matrices are medium-sized (n <= 4000) and thread
# oversubscription slows things down here more than it speeds them up.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # non-interactive backend: the script runs without a display
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiment_utils import cached_step
from src.cross_validation import (
    DECISION_RULES,
    GraphConfig,
    build_graph_grid,
    cross_validate_fixed,
    nested_cross_validate,
)
from src.datasets import compute_median_distance, load_geolife

# =============================================================================
# HYPERPARAMETER GRIDS
# =============================================================================
# Factors c such that sigma = c * d_med. The lower bound (0.20) gives a very local
# graph (low median degree, risk of disconnection); the upper bound (0.70) a very
# smooth graph where all classes mix. The optimum of Appendices 1 and 4 was at 0.50:
# the grid brackets it on both sides.
SIGMA_FACTORS_DEFAULT = [0.20, 0.35, 0.50, 0.70]
# None = dense RBF graph; k = sparse symmetrized k-NN graph ('average').
K_VALUES_DEFAULT: list[int | None] = [None, 3, 5, 10, 15]

SIGMA_FACTORS_FULL = [0.15, 0.20, 0.25, 0.35, 0.50, 0.70, 1.00]
K_VALUES_FULL: list[int | None] = [None, 3, 5, 8, 10, 15, 25]

SIGMA_FACTORS_QUICK = [0.35, 0.50]
K_VALUES_QUICK: list[int | None] = [None, 10]

CRITERION = "bal_acc"  # selection criterion: insensitive to class imbalance


def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dicts to CSV, using the ordered union of the keys as header."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def _json_default(o: Any) -> Any:
    """Make the numpy types found in the metadata serializable."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


@cached_step("Appendix 6 (Geolife Nested CV)")
def run_appendix6_geolife_cv(
    quick: bool = False,
    full_grid: bool = False,
    seed: int = 42,
    datasets: tuple[str, ...] = ("binary", "multiclass"),
) -> dict[str, Any]:
    """
    Run the nested cross-validation on Geolife and write all the artifacts.

    Parameters
    ----------
    quick : bool
        Reduced grid and number of folds: used to check that the whole pipeline runs
        (~1 min) without claiming a publishable result.
    full_grid : bool
        Extended 7 x 7 grid (49 configurations): about 2.5 times slower.
    seed : int
        Single seed from which all draws derive (folds, labeled sets).
    datasets : tuple[str, ...]
        Subset of {'binary', 'multiclass'} to process.
    """
    t_start = time.perf_counter()
    print("=" * 92)
    print("APPENDIX 6: Leakage-free nested cross-validation (Geolife, harmonic model)")
    print("=" * 92)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # --- Choice of the grid and of the number of folds -----------------------
    if quick:
        sigma_factors, k_values = SIGMA_FACTORS_QUICK, K_VALUES_QUICK
        n_outer, n_inner, n_draws = 3, 2, 1
    elif full_grid:
        sigma_factors, k_values = SIGMA_FACTORS_FULL, K_VALUES_FULL
        n_outer, n_inner, n_draws = 5, 3, 2
    else:
        sigma_factors, k_values = SIGMA_FACTORS_DEFAULT, K_VALUES_DEFAULT
        n_outer, n_inner, n_draws = 5, 3, 2

    grid = build_graph_grid(sigma_factors, k_values, knn_symmetrization="average")
    print(
        f"[Config] grid = {len(grid)} configurations "
        f"({len(sigma_factors)} sigma x {len(k_values)} graphs) x 2 decision rules"
    )
    print(f"[Config] outer folds = {n_outer}, inner folds = {n_inner}, draws = {n_draws}")
    print(f"[Config] selection criterion = {CRITERION}, seed = {seed}")

    # --- Definition of the two datasets --------------------------------------
    # The labeling budgets are adapted to the number of classes: at least one seed
    # per class is needed, and semi-supervision is interesting in the l << n regime.
    specs = [
        {
            "key": "binary",
            "name": "Geolife_bin",
            "loader": dict(task="binary", scenario="balanced", n_samples=2200),
            "budgets": [10, 50, None] if not quick else [10, None],
        },
        {
            "key": "multiclass",
            "name": "Geolife_4_Balanced",
            "loader": dict(task="multiclass", scenario="balanced", n_samples=4000),
            "budgets": [16, 64, None] if not quick else [16, None],
        },
    ]
    specs = [s for s in specs if s["key"] in datasets]

    all_inner: list[dict[str, Any]] = []
    all_outer: list[dict[str, Any]] = []
    all_selection: list[dict[str, Any]] = []
    all_summary: list[dict[str, Any]] = []
    all_protocols: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "criterion": CRITERION,
        "seed": seed,
        "mode": "quick" if quick else ("full_grid" if full_grid else "default"),
        "grid": {"sigma_factors": sigma_factors, "k_values": ["dense" if k is None else k for k in k_values]},
        "n_outer": n_outer,
        "n_inner": n_inner,
        "n_label_draws": n_draws,
        "datasets": {},
    }

    for spec in specs:
        name = str(spec["name"])
        print("\n" + "-" * 92)
        print(f"[{name}] loading the cleaned data (data/geolife_processed.npz)")
        data = load_geolife(standardize=True, seed=seed, **spec["loader"])  # type: ignore[arg-type]
        X = data["X_std"]          # z-scored features: [x_m, y_m, v, a, dtheta, z]
        y = data["y"]
        traj_id = data["traj_id"]  # "trajectory" group: the anti-leakage key
        user_id = data["user_id"]  # "user" group: the strictest protocol
        n = len(y)

        # d_med depends only on X: computed once and shared by the whole grid.
        d_med = compute_median_distance(X, max_samples=n, seed=seed)
        print(
            f"[{name}] n={n}, m={X.shape[1]}, classes={np.unique(y).tolist()}, "
            f"trajectories={len(np.unique(traj_id))}, users={len(np.unique(user_id))}, "
            f"d_med={d_med:.4f}"
        )

        # ------------------------------------------------------------------
        # (1) Main result: nested CV with disjoint trajectories
        # ------------------------------------------------------------------
        print(f"[{name}] nested cross-validation (disjoint-trajectory folds)...")
        out = nested_cross_validate(
            X=X,
            y=y,
            graph_grid=grid,
            groups=traj_id,
            budgets=spec["budgets"],       # type: ignore[arg-type]
            n_label_draws=n_draws,
            n_outer=n_outer,
            n_inner=n_inner,
            criterion=CRITERION,
            label_sampling="points",
            d_med=d_med,
            seed=seed,
            dataset_name=name,
            group_name="trajectory",
            verbose=True,
        )
        all_inner.extend(out["inner_records"])
        all_outer.extend(out["outer_records"])
        all_selection.extend(out["selection_records"])
        all_summary.extend(out["summary_records"])

        print(f"[{name}] {out['meta']['n_harmonic_solves']} harmonic solves "
              f"in {out['meta']['elapsed_sec']:.1f}s")
        print(f"[{name}] main result ({CRITERION}):")
        for r in out["summary_records"]:
            b_lab = "all" if r["budget"] == -1 else str(r["budget"])
            print(
                f"    l={b_lab:>5s} | nested = {r[f'nested_{CRITERION}_mean']:.4f} "
                f"+/- {r[f'nested_{CRITERION}_std']:.4f} | "
                f"oracle = {r[f'oracle_{CRITERION}_mean']:.4f} "
                f"(gap {r[f'selection_gap_{CRITERION}_mean']:+.4f}) | "
                f"1-NN = {r.get(f'onenn_{CRITERION}_mean', float('nan')):.4f} | "
                f"modal config = {r['modal_config']} / {r['modal_rule']} "
                f"({100 * r['modal_config_freq']:.0f}%)"
            )

        # ------------------------------------------------------------------
        # (2) Comparison of the splitting protocols, WITH A FIXED MODEL
        #     The reference configuration is the one the nested CV selects most
        #     often: it is frozen, then only the split varies. The score gap then
        #     measures the information leak alone.
        # ------------------------------------------------------------------
        sel_cfgs = [r["selected_config"] for r in out["selection_records"]]
        sel_rules = [r["selected_rule"] for r in out["selection_records"]]
        ref_label = max(set(sel_cfgs), key=sel_cfgs.count)
        ref_rule = max(set(sel_rules), key=sel_rules.count)
        ref_cfg = next(c for c in grid if c.label == ref_label)
        print(f"[{name}] protocols compared with a fixed model: {ref_label} / {ref_rule}")

        protocol_defs = [
            ("trajectory", traj_id, "Disjoint trajectories"),
            ("user", user_id, "Disjoint users"),
            ("pointwise", None, "Point-wise (naive)"),
        ]
        for p_key, p_groups, p_desc in protocol_defs:
            rows = cross_validate_fixed(
                X=X,
                y=y,
                config=ref_cfg,
                rule=ref_rule,
                groups=p_groups,
                budgets=spec["budgets"],   # type: ignore[arg-type]
                n_label_draws=n_draws,
                n_splits=n_outer,
                d_med=d_med,
                seed=seed,
                dataset_name=name,
                group_name=p_key,
                with_1nn=True,
            )
            all_protocols.extend(rows)
            for b in sorted({r["budget"] for r in rows}):
                sub = [r for r in rows if r["budget"] == b]
                mean_v = float(np.mean([r[CRITERION] for r in sub]))
                std_v = float(np.std([r[CRITERION] for r in sub]))
                b_lab = "all" if b == -1 else str(b)
                print(
                    f"    {p_desc:<26s} l={b_lab:>5s} : {CRITERION} = {mean_v:.4f} +/- {std_v:.4f} "
                    f"| 1-NN = {float(np.mean([r['onenn_' + CRITERION] for r in sub])):.4f}"
                )

        report["datasets"][name] = {
            "meta": out["meta"],
            "fold_audit": out["fold_audit"],
            "reference_config": ref_label,
            "reference_rule": ref_rule,
            "summary": out["summary_records"],
        }

    # ------------------------------------------------------------------
    # (3) Writing the artifacts
    # ------------------------------------------------------------------
    print("\n" + "-" * 92)
    _save_csv(metrics_dir / "appendix6_geolife_cv_inner_grid.csv", all_inner)
    _save_csv(metrics_dir / "appendix6_geolife_cv_outer_grid.csv", all_outer)
    _save_csv(metrics_dir / "appendix6_geolife_cv_selection.csv", all_selection)
    _save_csv(metrics_dir / "appendix6_geolife_cv_summary.csv", all_summary)
    _save_csv(metrics_dir / "appendix6_geolife_cv_protocols.csv", all_protocols)
    report["elapsed_sec"] = float(time.perf_counter() - t_start)
    with open(metrics_dir / "appendix6_geolife_cv_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=_json_default)
    for fname in (
        "appendix6_geolife_cv_inner_grid.csv",
        "appendix6_geolife_cv_outer_grid.csv",
        "appendix6_geolife_cv_selection.csv",
        "appendix6_geolife_cv_summary.csv",
        "appendix6_geolife_cv_protocols.csv",
        "appendix6_geolife_cv_report.json",
    ):
        print(f"  [OK] {metrics_dir / fname}")

    # ------------------------------------------------------------------
    # (4) Summary figure
    # ------------------------------------------------------------------
    _plot_diagnostics(
        inner_records=all_inner,
        summary_records=all_summary,
        protocol_records=all_protocols,
        sigma_factors=sigma_factors,
        k_values=k_values,
        figures_dir=figures_dir,
    )

    print(f"\n[OK] Appendix 6 finished in {time.perf_counter() - t_start:.1f}s.")
    return {
        "inner": all_inner,
        "outer": all_outer,
        "selection": all_selection,
        "summary": all_summary,
        "protocols": all_protocols,
        "report": report,
    }


def _read_csv_numeric(path: Path) -> list[dict[str, Any]]:
    """Read a CSV written by `_save_csv`, converting numeric fields back to int/float."""
    rows: list[dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row: dict[str, Any] = {}
            for k, v in raw.items():
                try:
                    row[k] = int(v)
                except (TypeError, ValueError):
                    try:
                        row[k] = float(v)
                    except (TypeError, ValueError):
                        row[k] = v
            rows.append(row)
    return rows


def replot_from_csv() -> None:
    """Redraw the summary figure from the CSV/JSON artifacts, without recomputing anything."""
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    with open(metrics_dir / "appendix6_geolife_cv_report.json", encoding="utf-8") as f:
        grid = json.load(f)["grid"]
    k_values = [None if k == "dense" else int(k) for k in grid["k_values"]]
    _plot_diagnostics(
        inner_records=_read_csv_numeric(metrics_dir / "appendix6_geolife_cv_inner_grid.csv"),
        summary_records=_read_csv_numeric(metrics_dir / "appendix6_geolife_cv_summary.csv"),
        protocol_records=_read_csv_numeric(metrics_dir / "appendix6_geolife_cv_protocols.csv"),
        sigma_factors=[float(c) for c in grid["sigma_factors"]],
        k_values=k_values,
        figures_dir=figures_dir,
    )


def _plot_diagnostics(
    inner_records: list[dict[str, Any]],
    summary_records: list[dict[str, Any]],
    protocol_records: list[dict[str, Any]],
    sigma_factors: list[float],
    k_values: list[int | None],
    figures_dir: Path,
) -> None:
    """
    Draw a 2 x 3 figure (one row per dataset):

    column 1: heat map of the mean INNER score over the (sigma, graph) grid, CMN rule,
              at the smallest labeling budget. Shows the position and the flatness of
              the optimum: a flat optimum means that tuning sigma is not critical, a
              sharp optimum means that it must be validated.
    column 2: nested score as a function of the labeling budget, with the oracle bound
              (selection on the test set) and the supervised 1-NN reference.
    column 3: comparison of the three splitting protocols with a fixed model. The gap
              between "point-wise" and "disjoint trajectories" is the direct measure of
              the information leak.
    """
    datasets = []
    for r in summary_records:
        if r["dataset"] not in datasets:
            datasets.append(r["dataset"])
    if not datasets:
        return

    def b_lab(b: Any) -> str:
        """Label of a budget: integer, or "all" for the code -1."""
        bi = int(float(b))
        return "all" if bi < 0 else str(bi)

    n_rows = len(datasets)
    fig, axes = plt.subplots(n_rows, 3, figsize=(17.0, 5.1 * n_rows), squeeze=False)
    graph_labels = ["dense" if k is None else f"knn{k}" for k in k_values]

    for row_i, ds in enumerate(datasets):
        # ---------------- column 1: heat map of the selection ----------------
        ax = axes[row_i][0]
        ds_inner = [r for r in inner_records if r["dataset"] == ds]
        finite_budgets = sorted({r["budget"] for r in ds_inner if r["budget"] > 0})
        b_focus = finite_budgets[0] if finite_budgets else -1
        M = np.full((len(sigma_factors), len(graph_labels)), np.nan)
        for i, c in enumerate(sigma_factors):
            for j, g in enumerate(graph_labels):
                vals = [
                    float(r[f"cmn_{CRITERION}"])
                    for r in ds_inner
                    if r["budget"] == b_focus
                    and abs(float(r["sigma_factor"]) - c) < 1e-12
                    and r["graph"] == g
                ]
                if vals:
                    M[i, j] = float(np.mean(vals))
        im = ax.imshow(M, cmap="viridis", aspect="auto", origin="lower")
        ax.set_xticks(range(len(graph_labels)))
        ax.set_xticklabels(graph_labels, fontsize=9)
        ax.set_yticks(range(len(sigma_factors)))
        ax.set_yticklabels([f"{c:.2f}" for c in sigma_factors], fontsize=9)
        ax.set_xlabel("Graph type", fontsize=10)
        ax.set_ylabel(r"Factor $c$ ($\sigma = c \cdot d_{med}$)", fontsize=10)
        ax.set_title(
            f"{ds}\nInner score (CMN, $l={b_lab(b_focus)}$)", fontsize=10.5, fontweight="bold"
        )
        # Annotate each cell + mark the optimum.
        if np.any(np.isfinite(M)):
            i_b, j_b = np.unravel_index(np.nanargmax(M), M.shape)
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if np.isfinite(M[i, j]):
                        ax.text(
                            j, i, f"{M[i, j]:.3f}",
                            ha="center", va="center", fontsize=7.5,
                            color="white" if M[i, j] < np.nanmean(M) else "black",
                        )
            ax.add_patch(
                plt.Rectangle((j_b - 0.5, i_b - 0.5), 1, 1, fill=False, edgecolor="red", lw=2.2)
            )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

        # ---------------- column 2: nested score vs budget -------------------
        ax = axes[row_i][1]
        sub = sorted(
            [r for r in summary_records if r["dataset"] == ds],
            key=lambda r: (r["budget"] if r["budget"] > 0 else 10**9),
        )
        xs = np.arange(len(sub))
        x_labels = [b_lab(r["budget"]) for r in sub]
        nested = [r[f"nested_{CRITERION}_mean"] for r in sub]
        nested_sd = [r[f"nested_{CRITERION}_std"] for r in sub]
        oracle = [r.get(f"oracle_{CRITERION}_mean", np.nan) for r in sub]
        onenn = [r.get(f"onenn_{CRITERION}_mean", np.nan) for r in sub]
        ax.errorbar(xs, nested, yerr=nested_sd, marker="o", lw=2.0, capsize=4,
                    color="#1f77b4", label="Nested CV (unbiased)")
        ax.plot(xs, oracle, marker="^", ls="--", lw=1.6, color="#d62728",
                label="Oracle (selection on the test set)")
        ax.plot(xs, onenn, marker="s", ls=":", lw=1.6, color="#2ca02c",
                label="Supervised 1-NN (same $L$)")
        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Labeling budget $l$", fontsize=10)
        ax.set_ylabel("Balanced accuracy", fontsize=10)
        ax.set_title(f"{ds}\nNested estimate vs oracle vs 1-NN", fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower right")

        # ---------------- column 3: comparison of the protocols --------------
        ax = axes[row_i][2]
        p_rows = [r for r in protocol_records if r["dataset"] == ds]
        protos = [("trajectory", "Disjoint\ntrajectories", "#1f77b4"),
                  ("user", "Disjoint\nusers", "#9467bd"),
                  ("pointwise", "Point-wise\n(naive)", "#ff7f0e")]
        budgets_p = sorted({r["budget"] for r in p_rows}, key=lambda b: b if b > 0 else 10**9)
        width = 0.26
        base_x = np.arange(len(budgets_p))
        all_means: list[float] = []
        all_sds: list[float] = []
        for p_i, (p_key, p_lab, p_col) in enumerate(protos):
            means, sds = [], []
            for b in budgets_p:
                vals = [r[CRITERION] for r in p_rows if r["protocol"] == p_key and r["budget"] == b]
                means.append(float(np.mean(vals)) if vals else np.nan)
                sds.append(float(np.std(vals)) if vals else np.nan)
            ax.bar(base_x + (p_i - 1) * width, means, width=width, yerr=sds, capsize=3,
                   color=p_col, alpha=0.85, label=p_lab, edgecolor="black", lw=0.5)
            all_means.extend(means)
            all_sds.extend(sds)
        ax.set_xticks(base_x)
        ax.set_xticklabels([b_lab(b) for b in budgets_p])
        ax.set_xlabel("Labeling budget $l$", fontsize=10)
        ax.set_ylabel("Balanced accuracy", fontsize=10)
        ax.set_title(f"{ds}\nEffect of the splitting protocol (fixed model)",
                     fontsize=10.5, fontweight="bold")
        ax.axhline(0.5 if "bin" in ds else 0.25, color="gray", ls="--", lw=1.0,
                   label="Chance")
        ax.grid(True, axis="y", alpha=0.3)
        # Reserve room above the bars so that the legend does not cover them:
        # otherwise it overlaps the highest group.
        y_top = np.nanmax([m + (s_ or 0.0) for m, s_ in zip(all_means, all_sds)]) if all_means else 1.0
        ax.set_ylim(0.0, min(1.25, float(y_top) * 1.42))
        ax.legend(fontsize=8.0, loc="upper center", ncol=2, framealpha=0.92)

    plt.tight_layout()
    png = figures_dir / "appendix6_geolife_cv_diagnostics.png"
    pdf = figures_dir / "appendix6_geolife_cv_diagnostics.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {png}")
    print(f"  [OK] {pdf}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Appendix 6: leakage-free nested cross-validation on Geolife."
    )
    parser.add_argument("--quick", action="store_true",
                        help="Reduced grid and folds (quick check of the pipeline).")
    parser.add_argument("--full-grid", action="store_true",
                        help="Extended 7x7 grid (49 configurations).")
    parser.add_argument("--seed", type=int, default=42, help="Global seed.")
    parser.add_argument("--datasets", type=str, default="binary,multiclass",
                        help="Datasets to process, comma-separated: binary,multiclass.")
    parser.add_argument("--replot", action="store_true",
                        help="Only redraw the figure from the existing CSV/JSON files.")
    args = parser.parse_args()
    if args.replot:
        replot_from_csv()
        sys.exit(0)
    run_appendix6_geolife_cv(
        quick=args.quick,
        full_grid=args.full_grid,
        seed=args.seed,
        datasets=tuple(s.strip() for s in args.datasets.split(",") if s.strip()),
    )
