# Harmonic Energy Minimization — Semi-Supervised Learning (ICML 2003)

Modular, reproducible implementation and full experimental benchmark of the **Gaussian Fields and Harmonic Functions** approach (Xiaojin Zhu, Zoubin Ghahramani, John Lafferty — *ICML 2003*, [`docs/PAPER.pdf`](docs/PAPER.pdf)), extended from the **5 benchmark Phases on synthetic manifolds and MNIST** to an **Appendix on real urban mobility data (Microsoft GeoLife GPS Trajectories v1.3)**.

---

## Main Structure

```text
.
├── main.py                      # Unified CLI entry point (--phase {1,2,3,4,5,appendix,cv,overfit,cvcircles,all})
├── pyproject.toml / uv.lock     # Dependencies and Python toolchain (>= 3.14) managed with uv
├── .python-version              # Reference Python version
├── .gitignore                   # Excludes raw data (~1.6 GB), .venv, caches and local IDE files
│
├── src/                         # Reusable core library
│   ├── harmonic_solver.py       # HarmonicSolver: RBF/k-NN graph, Cholesky/LU, CMN, PageRank reg., Adjoint & Direct GD
│   ├── datasets.py              # Generators/loaders: Toy 2D, MNIST_bin, MNIST_10, Geolife_bin, Geolife_4 + splits
│   ├── cross_validation.py      # Leakage-free nested cross-validation (disjoint groups per trajectory/user)
│   ├── overfitting.py           # Overfitting diagnostics (effective capacity, calibration, stability) and preventions
│   └── label_propagation/       # Entry-point package compatible with pyproject/notebook
│
├── experiments/                 # Reproducible experiment scripts (Phases 1–5 + Appendices 0–8)
│   ├── phase1_binary_benchmark.py
│   ├── phase2_lu_sensitivity.py
│   ├── phase3_sigma_study.py
│   ├── phase4_knn_toy2d.py
│   ├── phase5_multiclass_mnist.py
│   ├── appendix0_geolife_prep.py
│   ├── appendix0b_geolife_eda.py
│   ├── appendix1_geolife_binary.py
│   ├── appendix2_geolife_lu.py
│   ├── appendix3_geolife_sigma.py
│   ├── appendix4_geolife_knn.py
│   ├── appendix5_geolife_multiclass.py
│   ├── appendix6_geolife_cv.py
│   ├── appendix7_geolife_overfitting.py
│   └── appendix8_circles_cv.py
│
├── data/
│   ├── geolife_processed.npz    # Preprocessed Geolife master pool (5,455 points, 6 kinematic features, ~745 KB)
│   └── raw/                     # [NOT TRACKED IN GIT] Optional raw folder 'Geolife Trajectories 1.3/' (~1.6 GB)
│
├── results/
│   ├── metrics/                 # CSV tables, JSON audits, learned scales as NPZ (phase1..5 & appendix0..8)
│   └── figures/                 # Publication-ready plots (.png 300 dpi + vector .pdf)
│
├── notebooks/                   # Exploratory notebooks (notebooks/main.ipynb)
└── docs/                        # Technical documentation and reference paper
    ├── PAPER.pdf
    ├── REPOSITORY_STRUCTURE.md  # Complete guide to the organization and the Git workflow
    ├── report_cv.tex            # LaTeX source of the report (inventory, data cleaning, cross-validation)
    ├── report_overfitting.tex   # LaTeX source of the overfitting report
    ├── report_cv_circles.tex    # LaTeX source of the concentric circles cross-validation report
    ├── build_report.py          # Generates the tables from the CSV files and compiles the PDFs (--report {cv,overfitting,circles,all})
    ├── REPORT_CV_GEOLIFE.pdf    # Compiled report: inventory, data cleaning, cross-validation
    ├── REPORT_OVERFITTING_GEOLIFE.pdf  # Compiled report: quantifying and preventing overfitting
    └── REPORT_CV_CIRCLES.pdf    # Compiled report: nested cross-validation on the concentric circles
```

---

## Setup & Installation

The project uses [`uv`](https://docs.astral.sh/uv/) with Python `>= 3.14` (`.python-version`).

```bash
# 1. Sync the .venv virtual environment
uv sync
```

---

## Running the Experiments

All experiments can be launched from the [`main.py`](main.py) entry point:

```bash
# Runs every phase (1..5 + Geolife Appendix + App. 6 CV + App. 7 overfitting + App. 8 circles CV).
# Warning: includes the nested cross-validations, so about 1 h in total.
uv run python main.py --phase all

# Runs a single phase
uv run python main.py --phase 1
uv run python main.py --phase 2
uv run python main.py --phase 3
uv run python main.py --phase 4
uv run python main.py --phase 5

# Runs the whole Geolife Appendix (App. 0-bis .. App. 5 using data/geolife_processed.npz;
# if the raw data is present in data/raw/, App. 0 is regenerated first)
uv run python main.py --phase appendix

# Runs the leakage-free nested cross-validation (App. 6, ~20-40 min)
uv run python main.py --phase cv
uv run python experiments/appendix6_geolife_cv.py --quick    # quick check (~1 min)
uv run python experiments/appendix6_geolife_cv.py --replot   # redraws the figure from the CSV files

# Runs the study on quantifying and preventing overfitting (App. 7, ~5 min)
uv run python main.py --phase overfit
uv run python experiments/appendix7_geolife_overfitting.py --quick    # quick check
uv run python experiments/appendix7_geolife_overfitting.py --replot   # redraws the figure from the CSV files

# Runs the nested cross-validation on the concentric circles (App. 8, ~25 min)
uv run python main.py --phase cvcircles
uv run python experiments/appendix8_circles_cv.py --quick    # quick check (~10 s)
uv run python experiments/appendix8_circles_cv.py --replot   # redraws the figures from the CSV files
```

The three PDF reports are rebuilt from the CSV files already present in `results/metrics/`:

```bash
uv run python docs/build_report.py --report all    # or --report {cv,overfitting,circles}
```

To manually regenerate the preprocessed dataset from the raw GeoLife v1.3 `.plt` files:

```bash
uv run python experiments/appendix0_geolife_prep.py --raw-dir "data/raw/Geolife Trajectories 1.3/Data"
```

---

## Overview of the Phases

- **Phase 1 (`phase1_binary_benchmark.py`):** Thresholding vs **Class Mass Normalization (CMN)** on `Two Spirals`, `Two Moons`, `Concentric Circles` and `MNIST_bin` (`1` vs `2`) with a dense RBF kernel.
- **Phase 2 (`phase2_lu_sensitivity.py`):** Joint $(l, u)$ analysis on a nested grid and comparison with the supervised `1-NN` baseline.
- **Phase 3 (`phase3_sigma_study.py`):** Selection and learning of the scale $\sigma$ / $\boldsymbol{\sigma}$ on `MNIST_bin` (`l=92` and `l=10`): manual search, entropy minimization on the regularized $\tilde{P}$ (PageRank), direct gradient with a shared LU factorization and anisotropic **Adjoint** method.
- **Phase 4 (`phase4_knn_toy2d.py`):** Sparse symmetrized $k$-NN graphs (`average` vs `union`) vs dense RBF on the 2D manifolds.
- **Phase 5 (`phase5_multiclass_mnist.py`):** 10-digit multiclass MNIST classification (`Balanced` vs `Imbalanced`), unit mass conservation (Proposition 2) and per-class recall analysis.
- **Appendix 6 (`appendix6_geolife_cv.py`):** **Leakage-free nested cross-validation.** Disjoint-trajectory folds (`StratifiedGroupKFold`), inner loop selecting $(\sigma, k, \text{rule})$, *oracle* bound to quantify the selection bias, and comparison of the three splitting protocols (trajectories / users / point-wise) with a fixed model to measure the leakage directly. Report: [`docs/REPORT_CV_GEOLIFE.pdf`](docs/REPORT_CV_GEOLIFE.pdf).
- **Appendix 7 (`appendix7_geolife_overfitting.py`):** **Quantifying and preventing overfitting.** Since the harmonic solution interpolates the imposed labels exactly, the training error is identically zero and useless as a diagnostic: the module replaces it with five instruments (effective capacity via the participation ratio of the influence matrix $S = \Delta_{UU}^{-1}W_{UL}$, normalized Dirichlet energy, calibration/ECE, stability across seed draws, sensitivity to label noise), plus the selection optimism of the *procedure*. Three preventions are compared: 1-SE rule, choice of $\sigma$ on held-out seed trajectories, PageRank regularization. Report: [`docs/REPORT_OVERFITTING_GEOLIFE.pdf`](docs/REPORT_OVERFITTING_GEOLIFE.pdf).
- **Appendix 8 (`appendix8_circles_cv.py`):** **Nested cross-validation on the concentric circles.** Same protocol as Appendix 6 with point-wise folds (independently generated points, no groups), a grid of 48 $(\sigma, \text{graph})$ configurations and three noise levels (0.06 of the benchmarks, 0.10, 0.14). Compares the nested estimate with the oracle, the hand-fixed settings of Phases 1–4, a random configuration and 1-NN, and measures the cost of a selection that only uses the $l$ available labels (*leave-one-per-class-out* on $L$). Report: [`docs/REPORT_CV_CIRCLES.pdf`](docs/REPORT_CV_CIRCLES.pdf).
- **Geolife Appendix (`appendix0` – `appendix5`):** End-to-end replication on real GPS trajectories from Beijing (`walk`, `bike`, `bus`, `car/taxi`), with physical kinematic features $[x_m, y_m, v, a, \Delta\theta, z]$, anti-leakage EDA, *trajectory-disjoint* splits and ARD interpretation of the learned scales.

For full details on the folder organization, the artifacts produced and Git handling before pushing, see [`docs/REPOSITORY_STRUCTURE.md`](docs/REPOSITORY_STRUCTURE.md).
