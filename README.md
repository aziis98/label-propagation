# Label Propagation via Diffusion on a Graph

Modular, reproducible implementation and experimental benchmark of **Semi-Supervised Learning Using Gaussian Fields and Harmonic Functions** (Xiaojin Zhu, Zoubin Ghahramani, John Lafferty — *ICML 2003*, [`docs/zgl.pdf`](docs/zgl.pdf)), covering **5 benchmark phases on synthetic manifolds and MNIST** plus a **real-world urban mobility appendix (Microsoft GeoLife GPS Trajectories v1.3)**.

> **Generated Figures & Metrics:** Browse all plots and CSV/JSON outputs on the dedicated [`results` branch](https://github.com/aziis98/label-propagation/tree/results).

---

## Repository Structure

```text
.
├── main.py                      # Unified CLI entry point (--phase {1..7,appendix,cv,overfit,all} [--force] [--publish])
├── pyproject.toml / uv.lock     # Python (>= 3.14) dependencies managed via uv
├── .python-version              # Pinned Python version
├── .gitignore                   # Excludes raw data (~1.6 GB), generated results/, .venv, and local caches
├── .gitattributes               # Enforces LF line endings across Linux and Windows
│
├── src/                         # Core reusable library
│   ├── harmonic_solver.py       # HarmonicSolver: RBF/k-NN graphs, Cholesky/LU, CMN, PageRank reg., Adjoint & Direct GD
│   ├── datasets.py              # Generators/loaders: Toy 2D, MNIST_bin, MNIST_10, Geolife_bin, Geolife_4 + splits
│   ├── cross_validation.py      # Leakage-free nested CV (trajectory/user-disjoint folds, oracle gap, 1-NN)
│   ├── overfitting.py           # Effective capacity, Dirichlet energy, calibration/ECE, stability, 1-SE/PageRank
│   ├── local_averaging.py       # Classical local averaging baselines (Nadaraya-Watson & k-NN)
│   ├── experiment_utils.py      # Decorator-based caching (@cached_step) and cross-platform CSV writer
│   └── label_propagation/       # Package entry point for `uv run label-propagation`
│
├── experiments/                 # Reproducible experiment scripts (Phases 1–5 + Appendix 0–5)
│   ├── phase1_binary_benchmark.py
│   ├── phase2_lu_sensitivity.py
│   ├── phase3_sigma_study.py
│   ├── phase4_knn_toy2d.py
│   ├── phase5_multiclass_mnist.py
│   ├── phase6_local_averaging.py
│   ├── phase7_mnist_multiclass_sigma.py
│   ├── appendix0_geolife_prep.py
│   ├── appendix0b_geolife_eda.py
│   ├── appendix1_geolife_binary.py
│   ├── appendix2_geolife_lu.py
│   ├── appendix3_geolife_sigma.py
│   ├── appendix4_geolife_knn.py
│   ├── appendix5_geolife_multiclass.py
│   ├── appendix6_geolife_cv.py
│   └── appendix7_geolife_overfitting.py
│
├── data/
│   ├── geolife_processed.npz    # Preprocessed Geolife master pool (5,455 points, 6 kinematic features, ~745 KB)
│   └── raw/                     # [GITIGNORED] Optional raw 'Geolife Trajectories 1.3/' (~1.6 GB)
│
├── results/                     # [GITIGNORED] Generated locally on run (metrics/ CSV/JSON/NPZ + figures/ PNG/PDF)
├── notebooks/                   # Exploratory notebooks (notebooks/main.ipynb)
├── presentation/                # Overleaf Beamer slides (git submodule)
└── docs/                        # Reference paper and technical documentation
    ├── zgl.pdf                  # Zhu, Ghahramani, Lafferty (ICML 2003)
    ├── REPOSITORY_STRUCTURE.md  # Detailed layout and Git workflow guide
    └── louis/                   # French LaTeX/PDF reports for Appendix 6 (CV) & Appendix 7 (Overfitting)
```

---

## Setup & Installation

This project uses [`uv`](https://docs.astral.sh/uv/) with Python `>= 3.14` (`.python-version`).

```bash
# Sync the virtual environment (.venv)
uv sync
```

---

## Running Experiments

All experiments can be launched from [`main.py`](main.py). Completed phases are cached automatically when their output files already exist in `results/`; pass `--force` to recompute.

```bash
# Run all phases (1..5 + Geolife Appendix)
uv run python main.py --phase all

# Run a single phase (add --force to bypass cache)
uv run python main.py --phase 1
uv run python main.py --phase 2
uv run python main.py --phase 3
uv run python main.py --phase 4
uv run python main.py --phase 5
uv run python main.py --phase 6
uv run python main.py --phase 7

# Run the Geolife Appendix (App. 0-bis .. App. 5 using data/geolife_processed.npz;
# if raw data is present in data/raw/, App. 0 regenerates the master pool first)
uv run python main.py --phase appendix

# Run Appendix 6 (nested CV) or Appendix 7 (overfitting diagnostics & prevention)
uv run python main.py --phase cv
uv run python main.py --phase overfit
```

To regenerate the preprocessed dataset manually from raw GeoLife v1.3 `.plt` files:

```bash
uv run python experiments/appendix0_geolife_prep.py --raw-dir "data/raw/Geolife Trajectories 1.3/Data"
```

---

## Experiment Overview

- **Phase 1 (`phase1_binary_benchmark.py`):** Thresholding vs **Class Mass Normalization (CMN)** on `Two Spirals`, `Two Moons`, `Concentric Circles`, and `MNIST_bin` (`1` vs `2`) with dense RBF kernels.
- **Phase 2 (`phase2_lu_sensitivity.py`):** Joint $(l, u)$ sensitivity analysis on a nested grid compared against a supervised `1-NN` baseline.
- **Phase 3 (`phase3_sigma_study.py`):** Scale selection and learning ($\sigma$ / $\boldsymbol{\sigma}$) on `MNIST_bin` (`l=92` and `l=10`): manual search, entropy minimization on PageRank-regularized $\tilde{P}$, direct gradient with shared LU factorization, and anisotropic **Adjoint** gradient descent.
- **Phase 4 (`phase4_knn_toy2d.py`):** Sparse symmetrized $k$-NN graphs (`average` vs `union`) vs dense RBF on 2D manifolds.
- **Phase 5 (`phase5_multiclass_mnist.py`):** 10-class MNIST classification (`Balanced` vs `Imbalanced`), row-wise harmonic probability conservation, and per-class recall analysis.
- **Phase 6 (`phase6_local_averaging.py`):** Comparison of Harmonic Diffusion (`Thresh` & `CMN`) against classical local averaging baselines (**Nadaraya–Watson** `Thresh`/`CMN`, **1-NN**, and **5-NN** uniform/distance) across Toy 2D, `MNIST_bin`, and `MNIST_10`.
- **Phase 7 (`phase7_mnist_multiclass_sigma.py`):** 10-class MNIST 784D anisotropic Adjoint $\sigma$-optimization, learned 28×28 $\sigma_d$ relevance map, and ZGL Fig. 1-style digit graph on the 2 smallest-$\sigma_d$ pixels.
- **Geolife Appendix (`appendix0` – `appendix5`):** End-to-end replication on real Beijing GPS trajectories (`walk`, `bike`, `bus`, `car/taxi`) with physical kinematic features $[x_m, y_m, v, a, \Delta\theta, z]$, anti-leakage EDA, *trajectory-disjoint* splits, and ARD interpretation of learned scales.
- **Appendix 6 — Nested Cross-Validation (`appendix6_geolife_cv.py`, `--phase cv`):** Leakage-free nested CV with trajectory/user-disjoint folds, inner grid search over $(\sigma, k, \text{decision rule})$, oracle selection-bias gap, and `1-NN` baseline.
- **Appendix 7 — Overfitting Study (`appendix7_geolife_overfitting.py`, `--phase overfit`):** Effective capacity via the influence matrix, normalized Dirichlet energy, calibration/ECE, seed-draw stability, label-noise sensitivity, and prevention strategies (1-SE rule, held-out seed-trajectory $\sigma$, PageRank regularization).

See [`docs/REPOSITORY_STRUCTURE.md`](docs/REPOSITORY_STRUCTURE.md) for full details on directory organization and Git workflow.
