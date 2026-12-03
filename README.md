# Harmonic Energy Minimization — Semi-Supervised Learning (ICML 2003)

Implementazione modulare, riproducibile e benchmark sperimentale completo dell'approccio **Gaussian Fields and Harmonic Functions** (Xiaojin Zhu, Zoubin Ghahramani, John Lafferty — *ICML 2003*, [`docs/PAPER.pdf`](docs/PAPER.pdf)), esteso dalle **5 Fasi di benchmark su manifold sintetici e MNIST** a un'**Appendice su dati reali di mobilità urbana (Microsoft GeoLife GPS Trajectories v1.3)**.

---

## Struttura Principale

```text
.
├── main.py                      # Entry point CLI unificato (--phase {1,2,3,4,5,appendix,all})
├── pyproject.toml / uv.lock     # Dipendenze e toolchain Python (>= 3.14) gestite via uv
├── .python-version              # Versione Python di riferimento
├── .gitignore                   # Esclude dati grezzi (~1.6 GB), .venv, cache e file IDE locali
│
├── src/                         # Libreria core riusabile
│   ├── harmonic_solver.py       # HarmonicSolver: grafo RBF/k-NN, Cholesky/LU, CMN, PageRank reg., Adjoint & Direct GD
│   ├── datasets.py              # Generator/loader: Toy 2D, MNIST_bin, MNIST_10, Geolife_bin, Geolife_4 + split
│   └── label_propagation/       # Entry-point package compatibile con pyproject/notebook
│
├── experiments/                 # Script sperimentali riproducibili (Fasi 1–5 + Appendice 0–5)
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
│   └── appendix5_geolife_multiclass.py
│
├── data/
│   ├── geolife_processed.npz    # Master pool Geolife preprocessato (5.455 punti, 6 feature cinematiche, ~745 KB)
│   └── raw/                     # [NON TRACCIATA IN GIT] Eventuale cartella grezza 'Geolife Trajectories 1.3/' (~1.6 GB)
│
├── results/
│   ├── metrics/                 # Tabelle CSV, audit JSON, scale apprese NPZ (phase1..5 & appendix0..5)
│   └── figures/                 # Grafici publication-ready (.png 300 dpi + .pdf vettoriale)
│
├── notebooks/                   # Notebook esplorativi (notebooks/main.ipynb)
└── docs/                        # Documentazione tecnica e paper di riferimento
    ├── PAPER.pdf
    └── REPOSITORY_STRUCTURE.md  # Guida completa all'organizzazione e al workflow Git
```

---

## Setup & Installazione

Il progetto utilizza [`uv`](https://docs.astral.sh/uv/) con Python `>= 3.14` (`.python-version`).

```bash
# 1. Sincronizza l'ambiente virtuale .venv
uv sync
```

---

## Esecuzione degli Esperimenti

Tutti gli esperimenti possono essere lanciati dall'entry point [`main.py`](main.py):

```bash
# Esegue tutte le fasi (1..5 + Appendice Geolife)
uv run python main.py --phase all

# Esegue una singola fase
uv run python main.py --phase 1
uv run python main.py --phase 2
uv run python main.py --phase 3
uv run python main.py --phase 4
uv run python main.py --phase 5

# Esegue l'intera Appendice Geolife (App. 0-bis .. App. 5 usando data/geolife_processed.npz;
# se i dati grezzi sono presenti in data/raw/, rigenera prima App. 0)
uv run python main.py --phase appendix
```

Per rigenerare manualmente il dataset preprocessato dai file `.plt` grezzi di GeoLife v1.3:

```bash
uv run python experiments/appendix0_geolife_prep.py --raw-dir "data/raw/Geolife Trajectories 1.3/Data"
```

---

## Panoramica delle Fasi

- **Fase 1 (`phase1_binary_benchmark.py`):** Thresholding vs **Class Mass Normalization (CMN)** su `Two Spirals`, `Two Moons`, `Concentric Circles` e `MNIST_bin` (`1` vs `2`) con kernel RBF denso.
- **Fase 2 (`phase2_lu_sensitivity.py`):** Analisi congiunta $(l, u)$ su griglia annidata e confronto con baseline supervisa `1-NN`.
- **Fase 3 (`phase3_sigma_study.py`):** Selezione e apprendimento della scala $\sigma$ / $\boldsymbol{\sigma}$ su `MNIST_bin` (`l=92` e `l=10`): ricerca manuale, minimizzazione dell'entropia su $\tilde{P}$ regolarizzato (PageRank), gradiente diretto con fattorizzazione LU condivisa e metodo **Adjoint** anisotropo.
- **Fase 4 (`phase4_knn_toy2d.py`):** Grafi sparsi $k$-NN simmetrizzati (`average` vs `union`) vs RBF denso sui manifold 2D.
- **Fase 5 (`phase5_multiclass_mnist.py`):** Classificazione multiclasse MNIST a 10 cifre (`Balanced` vs `Imbalanced`), conservazione unitaria della massa (Proposizione 2) e analisi di recall per classe.
- **Appendice Geolife (`appendix0` – `appendix5`):** Replica end-to-end su traiettorie GPS reali di Pechino (`walk`, `bike`, `bus`, `car/taxi`), con feature cinematiche fisiche $[x_m, y_m, v, a, \Delta\theta, z]$, EDA anti-leakage, split *trajectory-disjoint* e interpretazione ARD delle scale apprese.

Per i dettagli completi su organizzazione delle cartelle, artefatti prodotti e gestione Git prima del push, consulta [`docs/REPOSITORY_STRUCTURE.md`](docs/REPOSITORY_STRUCTURE.md).
