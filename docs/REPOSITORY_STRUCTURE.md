# Repository Organization & Versioning Guide (Git)

This document describes the structure of the **Harmonic Energy Minimization (ICML 2003)** project, the logic separating core code, experiments, data and outputs, and the safe procedure to commit and `git push` to the remote repository without including large raw datasets.

---

## 1. Repository Tree

```text
PROJECT/
├── .gitignore                        # Git exclusion rules (raw data ~1.6 GB, caches, .venv)
├── .python-version                   # Python version pin (3.14)
├── pyproject.toml                    # Project metadata and dependencies
├── uv.lock                           # Deterministic dependency lockfile
├── README.md                         # Quick overview, setup and CLI usage
├── main.py                           # CLI orchestrator (--phase {1,2,3,4,5,appendix,cv,overfit,cvcircles,all})
│
├── docs/                             # Technical documentation and theoretical references
│   ├── PAPER.pdf                     # Zhu, Ghahramani, Lafferty (ICML 2003)
│   ├── REPOSITORY_STRUCTURE.md       # This document
│   ├── report_cv.tex                 # LaTeX source of the CV report (fixed text)
│   ├── report_cv_tables.tex          # [GENERATED] Result tables read from the CSV files
│   ├── report_overfitting.tex        # LaTeX source of the overfitting report (fixed text)
│   ├── report_overfitting_tables.tex # [GENERATED] Appendix 7 tables read from the CSV files
│   ├── report_cv_circles.tex         # LaTeX source of the concentric circles CV report (fixed text)
│   ├── report_cv_circles_tables.tex  # [GENERATED] Appendix 8 tables read from the CSV files
│   ├── report_cv_circles_values.tex  # [GENERATED] \val macros quoted in the Appendix 8 report text
│   ├── build_report.py               # Generates the tables and compiles the PDFs (--report {cv,overfitting,circles,all})
│   ├── REPORT_CV_GEOLIFE.pdf         # Compiled report: inventory, data cleaning, cross-validation
│   ├── REPORT_OVERFITTING_GEOLIFE.pdf # Compiled report: quantifying and preventing overfitting
│   └── REPORT_CV_CIRCLES.pdf         # Compiled report: nested cross-validation on the concentric circles
│
├── src/                              # Library code (imported by the experiments)
│   ├── __init__.py                   # Public exports (HarmonicSolver + loaders/splitters)
│   ├── harmonic_solver.py            # Numerical engine: RBF/k-NN graphs, Cholesky/LU, CMN, PageRank, Adjoint GD
│   ├── datasets.py                   # Synthetic, MNIST and Geolife generators/loaders + stratified/trajectory-disjoint splits
│   ├── cross_validation.py           # Nested cross-validation: disjoint-group folds, inner grid search, 1-NN baseline
│   ├── overfitting.py                # Effective capacity (influence matrix), Dirichlet energy, ECE, stability, 1-SE
│   └── label_propagation/
│       └── __init__.py               # Wrapper package compatible with the uv build-system and notebooks/main.ipynb
│
├── experiments/                      # Standalone experiment scripts (1 file per phase/appendix)
│   ├── __init__.py
│   ├── phase1_binary_benchmark.py    # Phase 1: Thresh vs CMN (Toy 2D + MNIST_bin)
│   ├── phase2_lu_sensitivity.py      # Phase 2: Joint (l, u) sensitivity vs 1-NN
│   ├── phase3_sigma_study.py         # Phase 3: Selection & learning of the scale sigma (Manual, Entropy+PR, Direct, Adjoint)
│   ├── phase4_knn_toy2d.py           # Phase 4: Sparse k-NN graph vs dense RBF (Toy 2D)
│   ├── phase5_multiclass_mnist.py    # Phase 5: MNIST 10 classes (Balanced vs Imbalanced)
│   ├── appendix0_geolife_prep.py     # App. 0: Raw GeoLife v1.3 parsing, temporal join, kinematic features, master pool
│   ├── appendix0b_geolife_eda.py     # App. 0-bis: 5 anti-leakage EDA diagnostic checks
│   ├── appendix1_geolife_binary.py   # App. 1: Binary benchmark Geolife_bin (walk vs car_bus)
│   ├── appendix2_geolife_lu.py       # App. 2: (l, u) sensitivity on Geolife_bin vs 1-NN
│   ├── appendix3_geolife_sigma.py    # App. 3: 1D scale selection & 6D anisotropic learning (Adjoint ARD)
│   ├── appendix4_geolife_knn.py      # App. 4: Sparse k-NN graph on Geolife_bin
│   ├── appendix5_geolife_multiclass.py # App. 5: 4-mode classification Geolife_4 (Natural Imbalanced vs Balanced)
│   ├── appendix6_geolife_cv.py       # App. 6: Leakage-free nested cross-validation + comparison of splitting protocols
│   ├── appendix7_geolife_overfitting.py # App. 7: Overfitting diagnostics (5 instruments + optimism) and 3 preventions
│   └── appendix8_circles_cv.py       # App. 8: Nested cross-validation on the concentric circles (3 noise levels)
│
├── data/                             # Local data of the Geolife case study
│   ├── geolife_processed.npz         # [TRACKED, ~745 KB] Ready-to-use master pool (5,455 points, 6 features)
│   └── raw/                          # [IGNORED BY GIT] Raw Microsoft GeoLife v1.3 dataset (~1.59 GB)
│       └── Geolife Trajectories 1.3/
│
├── notebooks/                        # Exploratory Jupyter notebooks
│   └── main.ipynb
│
└── results/                          # Reproducible experiment artifacts (~27 MB in total)
    ├── metrics/                      # Numerical metrics (.csv, .json, .npz)
    │   ├── fixed_sigmas.json         # Reference scales of Phases 1–5
    │   ├── phase1_summary.csv ... phase5_multiclass_curves.csv
    │   ├── appendix_geolife_audit.json
    │   ├── appendix_geolife_fixed_sigmas.json
    │   ├── appendix0b_geolife_eda_report.json ... appendix5_confusion_matrices.json
    │   ├── appendix6_geolife_cv_*.csv / _report.json   # App. 6: inner/outer grids, selection, protocols
    │   ├── appendix7_*.csv / appendix7_report.json     # App. 7: capacity, calibration, noise, stability, preventions
    │   └── appendix8_circles_*.csv / appendix8_circles_cv_report.json # App. 8: selection, summary, surface, graph cut
    └── figures/                      # Figures ready for reports/slides (.png 300 dpi + vector .pdf)
        ├── phase1_*.{png,pdf} ... phase5_*.{png,pdf}
        ├── appendix0_*.{png,pdf} ... appendix5_*.{png,pdf}
        ├── appendix6_geolife_cv_diagnostics.{png,pdf}
        ├── appendix7_geolife_overfitting.{png,pdf}
        └── appendix8_circles_cv_{diagnostics,problems}.{png,pdf}
```

---

## 2. Design Principles and Separation of Roles

1. **Separation of `src/` vs `experiments/` vs `results/`:**
   - All the shared numerical computation (RBF/k-NN weight construction, graph Laplacian, Cholesky/LU solver, CMN normalization, PageRank operator $\tilde{P}$, Direct/Adjoint gradients) lives in `src/harmonic_solver.py`.
   - All data loading, standardization and splits (stratified *point-wise*, proportional and *trajectory-disjoint*) live in `src/datasets.py`.
   - The scripts in `experiments/` are **pure, reproducible orchestrations** with a fixed seed (`seed=42`), each runnable either on its own or through `main.py --phase ...`.
   - All results follow a uniform naming scheme based on the phase prefix (`phase{1..5}_*` and `appendix{0,0b,1..8}_*`), making the mapping between scripts, CSV/JSON tables and PNG/PDF figures immediate.

2. **Data handling (`data/geolife_processed.npz` vs `data/raw/`):**
   - The raw **GeoLife Trajectories 1.3** dataset takes about **1.59 GB** spread over thousands of `.plt` files: it was moved to `data/raw/Geolife Trajectories 1.3/` and is **explicitly excluded from Git** via `.gitignore` (`data/raw/`, `Geolife Trajectories 1.3/`, `*.plt`).
   - The extracted master pool `data/geolife_processed.npz` takes only **745 KB** (`~0.73 MB`): keeping it tracked lets anyone who clones the repository run `python main.py --phase appendix` (App. 0-bis .. App. 5) immediately, without downloading 1.6 GB of raw archive.
   - In `main.py`, if the raw files are missing but `data/geolife_processed.npz` already exists, `App. 0` is skipped with an informative message and the pipeline automatically continues with `App. 0-bis .. 5`. If the raw data is available (in `data/raw/Geolife Trajectories 1.3/Data` or passed via `--raw-dir`), `App. 0` regenerates the master pool and the audit JSON.

3. **Centralized documentation in `docs/`:**
   - The repository root stays minimal (only configuration files, `README.md` and `main.py`).
   - `PAPER.pdf`, this guide (`REPOSITORY_STRUCTURE.md`) and the technical reports are gathered in `docs/`; the obsolete preliminary notes (`TASKS.md`) were removed because they are fully covered by the implementation and the `README.md`.

4. **Guaranteed non-regression:**
   - The API and the default behaviour of `HarmonicSolver` and of Phases 1–5 remain 100% unchanged.
   - The artifacts already generated in `results/metrics/` and `results/figures/` (~27 MB in total, all below the GitHub limit of 100 MB per file, largest single file ~2.4 MB) are ready to be versioned and browsed directly on GitHub.

---

## 3. `.gitignore` Policy

The `.gitignore` file protects the repository against accidental pushes of:
- **Heavy raw data:** `Geolife Trajectories 1.3/`, `data/raw/`, `data/Geolife Trajectories 1.3/`, `*.plt`
- **Python environments and caches:** `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.ruff_cache/`, `.mypy_cache/`, `build/`, `dist/`, `*.egg-info/`
- **Temporary files, OS files and local IDE state:** `.ipynb_checkpoints/`, `.idea/workspace.xml`, `.idea/shelf/`, `.idea/dataSources/`, `.vscode/`, `.DS_Store`, `Thumbs.db`, `*.tmp`, `*.log`

---

## 4. Checks & Commands for Pushing to GitHub

Before running `git push`, check the state of the working tree and make sure that no file larger than a few MB is staged:

```bash
# 1. Check that data/raw/ and __pycache__/ do NOT appear among the modified/untracked files
git status

# 2. Add all the reorganized files and the experiment results
git add .

# 3. (Optional) Further check of the size of the staged files
git diff --cached --stat

# 4. Create the commit (example)
git commit -m "Complete Phases 4-5, Geolife Appendix (0..5), and repository organization"

# 5. Push to origin/main
git push origin main
```
