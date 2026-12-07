# Repository Structure & Git Workflow Guide

This document describes the layout of the **Label Propagation via Diffusion on a Graph** project (*Semi-Supervised Learning Using Gaussian Fields and Harmonic Functions*, Zhu, Ghahramani, Lafferty — ICML 2003), the separation between core library code, experiments, data, and generated outputs, and the Git versioning policy.

---

## 1. Repository Tree

```text
label-propagation/
├── .gitignore                        # Excludes raw data (~1.6 GB), results/, caches, .venv
├── .gitattributes                    # Enforces LF line endings across Linux/Windows
├── .python-version                   # Pinned Python version (3.14)
├── pyproject.toml                    # Project metadata and dependencies
├── uv.lock                           # Deterministic dependency lockfile
├── README.md                         # Overview, setup, and CLI usage
├── main.py                           # Unified CLI orchestrator (--phase {1..5,appendix,all} [--force])
│
├── docs/                             # Reference paper and technical documentation
│   ├── zgl.pdf                       # Zhu, Ghahramani, Lafferty (ICML 2003)
│   ├── REPOSITORY_STRUCTURE.md       # This document
│   └── louis/                        # French LaTeX/PDF reports for Appendix 6 & 7
│
├── src/                              # Core library (imported by experiments)
│   ├── __init__.py                   # Public exports (HarmonicSolver, loaders, CV, overfitting)
│   ├── harmonic_solver.py            # Numerical engine: RBF/k-NN graphs, Cholesky/LU, CMN, PageRank, Adjoint GD
│   ├── datasets.py                   # Synthetic, MNIST, and Geolife loaders + stratified/trajectory-disjoint splits
│   ├── cross_validation.py           # Leakage-free nested CV on trajectory/user-disjoint folds
│   ├── overfitting.py                # Effective capacity, Dirichlet energy, ECE, stability, and preventions
│   ├── local_averaging.py            # Classical local averaging baselines (Nadaraya-Watson & k-NN)
│   ├── experiment_utils.py           # @cached_step decorator and cross-platform CSV writer
│   └── label_propagation/
│       └── __init__.py               # Package CLI entry point
│
├── experiments/                      # Standalone reproducible scripts (1 per phase/appendix)
│   ├── __init__.py
│   ├── phase1_binary_benchmark.py    # Phase 1: Thresh vs CMN (Toy 2D + MNIST_bin)
│   ├── phase2_lu_sensitivity.py      # Phase 2: Joint (l, u) sensitivity vs 1-NN
│   ├── phase3_sigma_study.py         # Phase 3: Scale selection & learning (Manual, Entropy+PR, Direct, Adjoint)
│   ├── phase4_knn_toy2d.py           # Phase 4: Sparse k-NN vs dense RBF (Toy 2D)
│   ├── phase5_multiclass_mnist.py    # Phase 5: 10-class MNIST (Balanced vs Imbalanced)
│   ├── phase6_local_averaging.py     # Phase 6: Harmonic Diffusion vs Local Averaging (NW & k-NN)
│   ├── phase7_mnist_multiclass_sigma.py # Phase 7: 10-class MNIST sigma optimization & digit graph
│   ├── appendix0_geolife_prep.py     # App. 0: Raw GeoLife v1.3 parsing, kinematic features, master pool
│   ├── appendix0b_geolife_eda.py     # App. 0-bis: 5 anti-leakage diagnostic EDA checks
│   ├── appendix1_geolife_binary.py   # App. 1: Binary benchmark Geolife_bin (walk vs car_bus)
│   ├── appendix2_geolife_lu.py       # App. 2: Joint (l, u) sensitivity on Geolife_bin vs 1-NN
│   ├── appendix3_geolife_sigma.py    # App. 3: 1D scale selection & 6D anisotropic learning (Adjoint ARD)
│   ├── appendix4_geolife_knn.py      # App. 4: Sparse k-NN graph on Geolife_bin
│   ├── appendix5_geolife_multiclass.py # App. 5: 4-mode Geolife_4 classification (Natural Imbalanced vs Balanced)
│   ├── appendix6_geolife_cv.py       # App. 6: Leakage-free nested cross-validation on Geolife
│   └── appendix7_geolife_overfitting.py # App. 7: Overfitting quantification & prevention on Geolife
│
├── data/                             # Local data for the Geolife case study
│   ├── geolife_processed.npz         # [TRACKED, ~745 KB] Preprocessed master pool (5,455 points, 6 features)
│   └── raw/                          # [GITIGNORED] Raw Microsoft GeoLife v1.3 (~1.59 GB)
│       └── Geolife Trajectories 1.3/
│
├── notebooks/                        # Exploratory Jupyter notebooks
│   └── main.ipynb
│
├── presentation/                     # Overleaf Beamer presentation (git submodule)
│
└── results/                          # [GITIGNORED] Generated locally on experiment runs
    ├── metrics/                      # Numeric tables and audits (.csv, .json, .npz)
    └── figures/                      # Publication-ready figures (.png 300 dpi + .pdf vector)
```

---

## 2. Design Principles

1. **Separation of `src/`, `experiments/`, and `results/`:**
   - All shared numerical routines (RBF/k-NN graph construction, graph Laplacian, Cholesky/LU solvers, CMN, PageRank operator $\tilde{P}$, Direct/Adjoint gradients) live in `src/harmonic_solver.py`.
   - Data loading, standardization, and splitting (*point-wise* stratified, proportional, and *trajectory-disjoint*) live in `src/datasets.py`.
   - Scripts in `experiments/` are reproducible orchestrations with fixed seeds (`seed=42`), runnable individually or via `main.py --phase ...`.
   - Output files use a consistent phase prefix (`phase{1..5}_*` and `appendix{0,0b,1..5}_*`).

2. **Data Management (`data/geolife_processed.npz` vs `data/raw/`):**
   - Raw **GeoLife Trajectories 1.3** (~1.59 GB across thousands of `.plt` files) is excluded via `.gitignore` (`data/raw/`, `Geolife Trajectories 1.3/`, `*.plt`).
   - The preprocessed master pool `data/geolife_processed.npz` (~745 KB) is tracked so anyone cloning the repo can immediately run `uv run python main.py --phase appendix`.

3. **Generated Results (`results/`):**
   - `results/` is excluded from Git to keep the repository lightweight and avoid noisy binary/timing diffs.
   - Experiments use `@cached_step` to skip already-computed outputs; pass `--force` to recompute.
   - To publish commit-matched plots and metrics online, attach a `results.tar.gz` archive to a tagged GitHub Release.
