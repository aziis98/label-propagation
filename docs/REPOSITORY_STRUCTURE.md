# Organizzazione della Repository & Guida al Versioning (Git)

Questo documento descrive la struttura ordinata del progetto **Harmonic Energy Minimization (ICML 2003)**, la logica di separazione tra codice core, esperimenti, dati e output, e la procedura sicura per effettuare commit e `git push` verso il repository remoto senza includere dataset grezzi di grandi dimensioni.

---

## 1. Albero della Repository

```text
PROGETTO/
├── .gitignore                        # Regole di esclusione Git (dati grezzi ~1.6 GB, cache, .venv)
├── .python-version                   # Pin della versione Python (3.14)
├── pyproject.toml                    # Metadati del progetto e dipendenze
├── uv.lock                           # Lockfile deterministico delle dipendenze
├── README.md                         # Panoramica rapida, setup ed esecuzione CLI
├── main.py                           # Orchestratore CLI (--phase {1,2,3,4,5,appendix,cv,overfit,all})
│
├── docs/                             # Documentazione tecnica e riferimenti teorici
│   ├── PAPER.pdf                     # Zhu, Ghahramani, Lafferty (ICML 2003)
│   ├── REPOSITORY_STRUCTURE.md       # Questo documento
│   ├── rapport_cv.tex                # Sorgente LaTeX del rapporto CV (testo fisso)
│   ├── rapport_cv_tables.tex         # [GENERATO] Tabelle dei risultati lette dai CSV
│   ├── rapport_overfitting.tex       # Sorgente LaTeX del rapporto sul sovradattamento (testo fisso)
│   ├── rapport_overfitting_tables.tex # [GENERATO] Tabelle dell'Appendice 7 lette dai CSV
│   ├── build_report.py               # Genera le tabelle e compila i PDF (--report {cv,overfitting,all})
│   ├── RAPPORT_CV_GEOLIFE.pdf        # Rapporto compilato: inventario, pulizia dati, cross-validation
│   └── RAPPORT_OVERFITTING_GEOLIFE.pdf # Rapporto compilato: quantificazione e prevenzione del sovradattamento
│
├── src/                              # Codice di libreria (importato dagli esperimenti)
│   ├── __init__.py                   # Esportazioni pubbliche (HarmonicSolver + loader/splitter)
│   ├── harmonic_solver.py            # Motore numerico: grafi RBF/k-NN, Cholesky/LU, CMN, PageRank, Adjoint GD
│   ├── datasets.py                   # Generatori/loader sintetici, MNIST e Geolife + split stratificati/trajectory-disjoint
│   ├── cross_validation.py           # Cross-validation annidata: fold a gruppi disgiunti, grid search interna, baseline 1-NN
│   ├── overfitting.py                # Capacita effettiva (matrice d'influenza), energia di Dirichlet, ECE, stabilita, 1-SE
│   └── label_propagation/
│       └── __init__.py               # Package wrapper compatibile con build-system uv e notebooks/main.ipynb
│
├── experiments/                      # Script sperimentali autonomi (1 file per fase/appendice)
│   ├── __init__.py
│   ├── phase1_binary_benchmark.py    # Fase 1: Thresh vs CMN (Toy 2D + MNIST_bin)
│   ├── phase2_lu_sensitivity.py      # Fase 2: Sensibilità congiunta (l, u) vs 1-NN
│   ├── phase3_sigma_study.py         # Fase 3: Selezione & apprendimento scala sigma (Manual, Entropy+PR, Direct, Adjoint)
│   ├── phase4_knn_toy2d.py           # Fase 4: Grafo sparso k-NN vs RBF denso (Toy 2D)
│   ├── phase5_multiclass_mnist.py    # Fase 5: MNIST 10 classi (Balanced vs Imbalanced)
│   ├── appendix0_geolife_prep.py     # App. 0: Parsing grezzo GeoLife v1.3, join temporale, feature cinematiche, master pool
│   ├── appendix0b_geolife_eda.py     # App. 0-bis: 5 controlli diagnostici EDA anti-leakage
│   ├── appendix1_geolife_binary.py   # App. 1: Benchmark binario Geolife_bin (walk vs car_bus)
│   ├── appendix2_geolife_lu.py       # App. 2: Sensibilità (l, u) su Geolife_bin vs 1-NN
│   ├── appendix3_geolife_sigma.py    # App. 3: Selezione scala 1D & apprendimento anisotropo 6D (Adjoint ARD)
│   ├── appendix4_geolife_knn.py      # App. 4: Grafo k-NN sparso su Geolife_bin
│   ├── appendix5_geolife_multiclass.py # App. 5: Classificazione 4-mode Geolife_4 (Natural Imbalanced vs Balanced)
│   ├── appendix6_geolife_cv.py       # App. 6: Cross-validation annidata anti-leakage + confronto protocolli di split
│   └── appendix7_geolife_overfitting.py # App. 7: Diagnostica del sovradattamento (5 strumenti + ottimismo) e 3 prevenzioni
│
├── data/                             # Dati locali del caso di studio Geolife
│   ├── geolife_processed.npz         # [TRACCIATO, ~745 KB] Master pool pronto (5.455 punti, 6 feature)
│   └── raw/                          # [IGNORATO DA GIT] Dataset grezzo Microsoft GeoLife v1.3 (~1.59 GB)
│       └── Geolife Trajectories 1.3/
│
├── notebooks/                        # Notebook esplorativi Jupyter
│   └── main.ipynb
│
└── results/                          # Artefatti riproducibili degli esperimenti (~27 MB totali)
    ├── metrics/                      # Metriche numeriche (.csv, .json, .npz)
    │   ├── fixed_sigmas.json         # Scale di riferimento Fasi 1–5
    │   ├── phase1_summary.csv ... phase5_multiclass_curves.csv
    │   ├── appendix_geolife_audit.json
    │   ├── appendix_geolife_fixed_sigmas.json
    │   ├── appendix0b_geolife_eda_report.json ... appendix5_confusion_matrices.json
    │   ├── appendix6_geolife_cv_*.csv / _report.json   # App. 6: griglie interne/esterne, selezione, protocolli
    │   └── appendix7_*.csv / appendix7_report.json     # App. 7: capacita, calibrazione, rumore, stabilita, prevenzioni
    └── figures/                      # Figure pronte per report/slide (.png 300 dpi + .pdf vettoriale)
        ├── phase1_*.{png,pdf} ... phase5_*.{png,pdf}
        ├── appendix0_*.{png,pdf} ... appendix5_*.{png,pdf}
        ├── appendix6_geolife_cv_diagnostics.{png,pdf}
        └── appendix7_geolife_overfitting.{png,pdf}
```

---

## 2. Principi di Progettazione e Separazione dei Ruoli

1. **Separazione `src/` vs `experiments/` vs `results/`:**
   - Tutto il calcolo numerico condiviso (costruzione pesi RBF/k-NN, Laplaciano del grafo, risolutore Cholesky/LU, normalizzazione CMN, operatore di PageRank $\tilde{P}$, gradienti Direct/Adjoint) risiede in `src/harmonic_solver.py`.
   - Tutti i caricamenti dati, la standardizzazione e gli split (*point-wise* stratificati, proporzionali e *trajectory-disjoint*) risiedono in `src/datasets.py`.
   - Gli script in `experiments/` sono **orchestrazioni pure e riproducibili** con seed fissato (`seed=42`), ciascuno eseguibile sia singolarmente sia tramite `main.py --phase ...`.
   - Tutti i risultati mantengono una nomenclatura uniforme basata sul prefisso della fase (`phase{1..5}_*` e `appendix{0,0b,1..7}_*`), rendendo immediata la corrispondenza tra script, tabelle CSV/JSON e figure PNG/PDF.

2. **Gestione dei Dati (`data/geolife_processed.npz` vs `data/raw/`):**
   - Il dataset grezzo **GeoLife Trajectories 1.3** occupa circa **1.59 GB** distribuiti su migliaia di file `.plt`: è stato spostato in `data/raw/Geolife Trajectories 1.3/` ed è **escluso esplicitamente da Git** tramite `.gitignore` (`data/raw/`, `Geolife Trajectories 1.3/`, `*.plt`).
   - Il master pool estratto `data/geolife_processed.npz` occupa invece solo **745 KB** (`~0.73 MB`): mantenerlo tracciato consente a chiunque cloni la repository di eseguire immediatamente `python main.py --phase appendix` (App. 0-bis .. App. 5) senza dover scaricare 1.6 GB di archivio grezzo.
   - In `main.py`, se i file grezzi non sono presenti ma `data/geolife_processed.npz` esiste già, `App. 0` viene saltato con un messaggio informativo e la pipeline prosegue automaticamente con `App. 0-bis .. 5`. Se invece si dispone dei dati grezzi (in `data/raw/Geolife Trajectories 1.3/Data` o passati via `--raw-dir`), `App. 0` rigenera il master pool e il JSON di audit.

3. **Documentazione centralizzata in `docs/`:**
   - La root del repository resta essenziale (solo file di configurazione, `README.md` e `main.py`).
   - `PAPER.pdf` e questa guida (`REPOSITORY_STRUCTURE.md`) sono raccolti in `docs/`; gli appunti preliminari obsoleti (`TASKS.md`) sono stati rimossi perché integralmente coperti dall'implementazione e dal `README.md`.

4. **Non-regressione garantita:**
   - L'API e il comportamento di default di `HarmonicSolver` e delle Fasi 1–5 restano invariati al 100%.
   - Gli artefatti già generati in `results/metrics/` e `results/figures/` (~27 MB complessivi, tutti sotto il limite GitHub di 100 MB/file, massimo singolo file ~2.4 MB) sono pronti per essere versionati e consultati direttamente su GitHub.

---

## 3. Politica `.gitignore`

Il file `.gitignore` protegge il repository da push accidentali di:
- **Dati grezzi pesanti:** `Geolife Trajectories 1.3/`, `data/raw/`, `data/Geolife Trajectories 1.3/`, `*.plt`
- **Ambienti e cache Python:** `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.ruff_cache/`, `.mypy_cache/`, `build/`, `dist/`, `*.egg-info/`
- **File temporanei, OS e stato locale IDE:** `.ipynb_checkpoints/`, `.idea/workspace.xml`, `.idea/shelf/`, `.idea/dataSources/`, `.vscode/`, `.DS_Store`, `Thumbs.db`, `*.tmp`, `*.log`

---

## 4. Verifica & Comandi per il Push su GitHub

Prima di eseguire `git push`, verificare lo stato dell'albero di lavoro e controllare che nessun file superiore a qualche MB sia in staging:

```bash
# 1. Controlla che data/raw/ e __pycache__/ NON compaiano tra i file modificati/untracked
git status

# 2. Aggiungi tutti i file riordinati e i risultati degli esperimenti
git add .

# 3. (Opzionale) Verifica ulteriore sulla dimensione dei file in staging
git diff --cached --stat

# 4. Crea il commit (esempio)
git commit -m "Complete Phases 4-5, Geolife Appendix (0..5), and repository organization"

# 5. Esegui il push su origin/main
git push origin main
```
