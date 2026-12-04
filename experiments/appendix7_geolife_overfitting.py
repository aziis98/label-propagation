"""
Appendice 7 : quantification et prevention du surapprentissage du modele harmonique.

CE QUE FAIT CE SCRIPT (paragraphe introductif)
----------------------------------------------
Ce script mesure le surapprentissage du modele de minimisation d'energie harmonique
(Zhu, Ghahramani & Lafferty, ICML 2003) sur les donnees GPS nettoyees de GeoLife
(`data/geolife_processed.npz`), puis evalue trois moyens de le prevenir. Le point de
depart est une particularite du modele qui rend le diagnostic habituel inoperant : la
solution harmonique impose F(x_i) = one_hot(y_i) sur tout point annote, donc l'erreur
d'apprentissage est **exactement nulle quels que soient les hyperparametres** ; la courbe
« erreur d'apprentissage contre erreur de test » est plate et ne revele rien. Le script
commence par le verifier numeriquement (diagnostic 1), puis installe cinq instruments de
remplacement, tous evalues sur des plis de trajectoires disjointes pour que les scores de
generalisation soient honnetes. Le diagnostic 2 trace la **courbe de capacite** : quand
sigma diminue, le nombre effectif de graines qui influencent un point donne s'effondre de
l vers 1, le modele degenere en plus proche voisin, sa confiance explose et sa precision
hors echantillon chute — c'est la signature du surapprentissage, invisible cote
apprentissage. Le diagnostic 3 quantifie le surapprentissage de la **procedure de
selection** : en rejouant les scores externes de l'Appendice 6, il montre comment
l'optimisme croit avec le nombre de configurations essayees, selon l'esperance du maximum
de m estimateurs bruites. Le diagnostic 4 mesure la **sensibilite au bruit d'etiquettes**,
qui separe nettement les modeles a forte et a faible capacite, et le diagnostic 5 la
**stabilite** des predictions entre tirages de graines — un diagnostic qui ne consomme
aucune etiquette de test et reste donc utilisable en situation reelle. Du cote de la
prevention, le script evalue : la regle du **1-ecart-type** appliquee a la grille interne
de l'Appendice 6, qui remplace l'argmax bruite par le modele le plus lisse statistiquement
indiscernable du meilleur ; le choix de sigma par **validation sur des trajectoires de
graines tenues a l'ecart**, compare au sigma fixe a la main et au sigma appris par
minimisation d'entropie, dont on montre qu'il derive vers des valeurs trop petites ; et la
**regularisation PageRank** (parametre eps du papier), dont on mesure l'effet sur l'ecart
de generalisation. Toutes les sorties sont deterministes a graine fixee et ecrites dans
`results/metrics/appendix7_*` et `results/figures/appendix7_*`.

DEPENDANCE
----------
Les diagnostics 3 et la prevention 1 relisent `results/metrics/appendix6_geolife_cv_*.csv`.
S'ils sont absents, ces deux blocs sont ignores avec un message ; lancer au prealable
`python main.py --phase cv`.

SORTIES PRODUITES
-----------------
results/metrics/appendix7_interpolation.csv       : D1, erreur d'apprentissage nulle par construction.
results/metrics/appendix7_capacity_curve.csv      : D2, capacite, calibration et generalisation vs sigma.
results/metrics/appendix7_selection_optimism.csv  : D3, optimisme vs taille de grille.
results/metrics/appendix7_label_noise.csv         : D4, sensibilite au bruit d'etiquettes.
results/metrics/appendix7_stability.csv           : D5, desaccord entre tirages de graines.
results/metrics/appendix7_prevention_1se.csv      : P1, regle du 1-ecart-type.
results/metrics/appendix7_sigma_selection.csv     : P2, trois facons de choisir sigma.
results/metrics/appendix7_pagerank_eps.csv        : P3, regularisation PageRank.
results/metrics/appendix7_report.json             : metadonnees et synthese.
results/figures/appendix7_geolife_overfitting.png/.pdf : figure 2 x 3 de synthese.

Usage
-----
    uv run python experiments/appendix7_geolife_overfitting.py
    uv run python experiments/appendix7_geolife_overfitting.py --quick
    uv run python main.py --phase overfit
"""

from __future__ import annotations

import os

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

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import balanced_accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cross_validation import make_cv_folds, select_labeled_indices
from src.datasets import compute_median_distance, load_geolife
from src.harmonic_solver import HarmonicSolver
from src.overfitting import (
    confidence_metrics,
    corrupt_seed_labels,
    dirichlet_energy,
    influence_statistics,
    interpolation_residual,
    one_standard_error_rule,
    prediction_disagreement,
    selection_optimism_curve,
    split_seeds_by_group,
)

METRICS = PROJECT_ROOT / "results" / "metrics"
FIGURES = PROJECT_ROOT / "results" / "figures"

# Grille de sigma (en multiples de d_med) balayee par les diagnostics. Elle descend
# volontairement bien en dessous de la valeur 0.50 utilisee dans les Appendices 1 et 4,
# car c'est du cote des petites echelles que le surapprentissage se manifeste.
# La borne basse descend jusqu'a 0.02 : un balayage preliminaire a montre que l'optimum
# de generalisation se situe vers c = 0.05 sur Geolife_bin, donc EN DEHORS de la grille
# [0.20, 0.70] utilisee par la validation croisee de l'Appendice 6. Il faut couvrir les
# deux regimes pour que la courbe de capacite montre ses deux branches.
SIGMA_FACTORS = [0.02, 0.03, 0.05, 0.08, 0.12, 0.20, 0.30, 0.50, 0.70, 1.00, 1.50]
SIGMA_FACTORS_QUICK = [0.03, 0.12, 0.50, 1.00]

# Taux de bruit injectes dans les etiquettes de graines (diagnostic 4).
NOISE_RATES = [0.0, 0.10, 0.20, 0.30]
# Valeurs du parametre de regularisation PageRank (prevention 3).
EPS_VALUES = [0.0, 0.001, 0.01, 0.05, 0.15]


# =============================================================================
# Utilitaires d'ecriture
# =============================================================================
def _pick_factors(available: list[float], wanted: list[float]) -> list[float]:
    """
    Choisit, parmi les echelles disponibles, celles les plus proches des valeurs voulues,
    sans doublon et en conservant l'ordre croissant. Evite qu'une grille reduite (mode
    rapide) ne produise deux fois la meme echelle.
    """
    picked: list[float] = []
    for w in wanted:
        nearest = min(available, key=lambda a: abs(a - w))
        if nearest not in picked:
            picked.append(nearest)
    return sorted(picked)


def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Ecrit une liste de dicts en CSV (union ordonnee des cles en entete)."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    """Relit un CSV de l'Appendice 6 en convertissant les nombres."""
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row: dict[str, Any] = {}
            for k, v in raw.items():
                if v is None or v == "":
                    row[k] = None
                    continue
                try:
                    row[k] = float(v)
                except ValueError:
                    row[k] = v
            out.append(row)
    return out


# =============================================================================
# Brique commune : un solve harmonique + tous les diagnostics d'un coup
# =============================================================================
def _solve_and_diagnose(
    X: np.ndarray,
    y: np.ndarray,
    W: np.ndarray,
    L_idx: np.ndarray,
    score_idx: np.ndarray,
    classes: np.ndarray,
    solver: HarmonicSolver,
    y_L_override: np.ndarray | None = None,
    with_influence: bool = True,
    with_energy: bool = True,
) -> dict[str, Any]:
    """
    Resout le systeme harmonique et renvoie, en une passe, la generalisation et les
    diagnostics de capacite.

    `y_L_override` permet d'imposer des etiquettes de graines differentes des vraies
    (diagnostic 4 : bruitage controle) ; le scoring reste fait contre les vraies
    etiquettes de `score_idx`.
    """
    n = len(y)
    is_lab = np.zeros(n, dtype=bool)
    is_lab[L_idx] = True
    U_idx = np.flatnonzero(~is_lab)
    y_L = y[L_idx] if y_L_override is None else np.asarray(y_L_override)

    F_L = np.zeros((len(L_idx), len(classes)), dtype=np.float64)
    for c_i, c in enumerate(classes):
        F_L[y_L == c, c_i] = 1.0

    F_U = solver.solve_harmonic(W, L_idx, U_idx, F_L)
    pos = np.searchsorted(U_idx, score_idx)
    if not np.array_equal(U_idx[pos], score_idx):
        raise RuntimeError("score_idx n'est pas inclus dans U_idx.")

    y_true = y[score_idx]
    pred_thresh = solver.predict_thresh(F_U[pos], classes=classes)
    pred_cmn = solver.predict_cmn(F_U, y_L, classes=classes)[pos]

    out: dict[str, Any] = {
        "n_labeled": int(len(L_idx)),
        "n_scored": int(len(score_idx)),
        "bal_acc_thresh": float(balanced_accuracy_score(y_true, pred_thresh)),
        "bal_acc_cmn": float(balanced_accuracy_score(y_true, pred_cmn)),
        "n_seedless_components": int(solver.n_seedless_components_ or 0),
    }
    # Calibration : mesuree sur les probabilites harmoniques brutes des points scores.
    out.update({f"calib_{k}": v for k, v in confidence_metrics(F_U[pos], y_true, classes).items()})
    if with_influence:
        out.update(influence_statistics(W, L_idx, U_idx))
    if with_energy:
        F_full = np.zeros((n, len(classes)), dtype=np.float64)
        F_full[L_idx] = F_L
        F_full[U_idx] = F_U
        out.update(dirichlet_energy(W, F_full))
    out["_pred_cmn"] = pred_cmn  # usage interne (diagnostic 5), retire avant l'ecriture CSV
    return out


# =============================================================================
# SCRIPT PRINCIPAL
# =============================================================================
def run_appendix7_geolife_overfitting(
    quick: bool = False,
    seed: int = 42,
    datasets: tuple[str, ...] = ("binary", "multiclass"),
) -> dict[str, Any]:
    """
    Execute les cinq diagnostics de surapprentissage et les trois preventions.

    Les blocs lourds (bruit d'etiquettes, stabilite, apprentissage de sigma,
    regularisation PageRank) ne portent que sur le jeu binaire Geolife_bin, pour lequel
    le solveur expose l'entropie, le gradient et l'operateur PageRank. La courbe de
    capacite (diagnostic 2) est en revanche calculee sur les deux jeux, afin de verifier
    que le phenomene ne depend pas du nombre de classes.
    """
    t0 = time.perf_counter()
    print("=" * 92)
    print("APPENDICE 7 : Quantification et prevention du surapprentissage (Geolife)")
    print("=" * 92)

    METRICS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    sigma_factors = SIGMA_FACTORS_QUICK if quick else SIGMA_FACTORS
    n_folds = 3 if quick else 5
    budgets = [50] if quick else [10, 50]
    n_draws_stab = 4 if quick else 8

    # Le mode rapide ecrit dans les MEMES fichiers que le mode complet : c'est voulu
    # (le pipeline reste unique), mais cela ecrase les CSV de reference, et le rapport
    # PDF serait alors compile sur une grille tronquee. On previent explicitement.
    if quick:
        print("\n" + "!" * 92)
        print("  MODE RAPIDE : grille et plis reduits. Les CSV et la figure de reference")
        print("  seront ECRASES par des resultats tronques. Relancer sans --quick avant")
        print("  de regenerer le rapport avec docs/build_report.py.")
        print("!" * 92 + "\n")

    report: dict[str, Any] = {
        "seed": seed,
        "mode": "quick" if quick else "default",
        "sigma_factors": sigma_factors,
        "n_folds": n_folds,
        "budgets": budgets,
    }

    rows_interp: list[dict[str, Any]] = []
    rows_capacity: list[dict[str, Any]] = []
    rows_noise: list[dict[str, Any]] = []
    rows_stab: list[dict[str, Any]] = []
    rows_sigma_sel: list[dict[str, Any]] = []
    rows_eps: list[dict[str, Any]] = []

    specs = [
        {"key": "binary", "name": "Geolife_bin",
         "loader": dict(task="binary", scenario="balanced", n_samples=2200)},
        {"key": "multiclass", "name": "Geolife_4_Balanced",
         "loader": dict(task="multiclass", scenario="balanced", n_samples=4000)},
    ]
    specs = [s for s in specs if s["key"] in datasets]

    # =====================================================================
    # D1 + D2 : erreur d'apprentissage nulle, puis courbe de capacite
    # =====================================================================
    for spec in specs:
        name = str(spec["name"])
        print("\n" + "-" * 92)
        data = load_geolife(standardize=True, seed=seed, **spec["loader"])  # type: ignore[arg-type]
        X, y = data["X_std"], data["y"]
        traj = data["traj_id"]
        classes = np.unique(y)
        d_med = compute_median_distance(X, max_samples=len(y), seed=seed)
        folds = make_cv_folds(y, groups=traj, n_splits=n_folds, seed=seed)
        all_idx = np.arange(len(y))
        print(f"[{name}] n={len(y)} classes={classes.tolist()} d_med={d_med:.4f} "
              f"plis={n_folds} (trajectoires disjointes)")

        print(f"[{name}] D2 : courbe de capacite sur {len(sigma_factors)} echelles...")
        for c in sigma_factors:
            solver = HarmonicSolver(sigma=c * d_med, solver_type="cholesky")
            W = solver.build_weight_matrix(X)  # une construction par echelle
            # Un degre minimal nul signale un point numeriquement isole : aux tres
            # petites echelles, exp(-d^2/sigma^2) sous-deborde et le graphe se fragmente.
            deg_min_c = float(W.sum(axis=1).min())
            for budget in budgets:
                acc_cells: list[dict[str, Any]] = []
                for k, test_idx in enumerate(folds):
                    train_idx = np.setdiff1d(all_idx, test_idx)
                    L = select_labeled_indices(y, train_idx, budget=budget,
                                               seed=seed + 31 * k + budget)
                    res = _solve_and_diagnose(X, y, W, L, test_idx, classes, solver)
                    res.pop("_pred_cmn", None)
                    acc_cells.append(res)

                    # D1 : verification de l'interpolation exacte (une fois par pli,
                    # au budget le plus grand, pour trois echelles representatives).
                    if budget == budgets[-1] and c in (sigma_factors[0], sigma_factors[len(sigma_factors) // 2], sigma_factors[-1]):
                        is_lab = np.zeros(len(y), dtype=bool); is_lab[L] = True
                        U = np.flatnonzero(~is_lab)
                        F_L = np.zeros((len(L), len(classes)))
                        for c_i, cl in enumerate(classes):
                            F_L[y[L] == cl, c_i] = 1.0
                        F_U = solver.solve_harmonic(W, L, U, F_L)
                        F_full = np.zeros((len(y), len(classes)))
                        F_full[L] = F_L; F_full[U] = F_U
                        rows_interp.append({
                            "dataset": name, "sigma_factor": c, "fold": k, "budget": budget,
                            **interpolation_residual(F_full, L, y[L], classes),
                            "test_bal_acc_cmn": res["bal_acc_cmn"],
                        })

                # Agregation sur les plis : c'est la courbe que l'on trace.
                agg: dict[str, Any] = {
                    "dataset": name, "sigma_factor": c, "sigma": float(c * d_med),
                    "budget": budget, "n_folds": len(acc_cells), "deg_min": deg_min_c,
                }
                for key in acc_cells[0]:
                    vals = [float(a[key]) for a in acc_cells
                            if isinstance(a[key], (int, float)) and np.isfinite(float(a[key]))]
                    if vals:
                        agg[f"{key}_mean"] = float(np.mean(vals))
                        agg[f"{key}_std"] = float(np.std(vals))
                rows_capacity.append(agg)

            b_last = budgets[-1]
            last = [r for r in rows_capacity if r["dataset"] == name
                    and r["sigma_factor"] == c and r["budget"] == b_last][0]
            print(f"    c={c:4.2f} | graines eff. = {last.get('effective_seeds_median_mean', float('nan')):6.2f} "
                  f"({100 * last.get('effective_seeds_frac_mean', float('nan')):4.1f}% de l) | "
                  f"conf = {last.get('calib_mean_confidence_mean', float('nan')):.3f} | "
                  f"exces conf = {last.get('calib_overconfidence_mean', float('nan')):+.3f} | "
                  f"ECE = {last.get('calib_ece_mean', float('nan')):.3f} | "
                  f"bal_acc = {last.get('bal_acc_cmn_mean', float('nan')):.3f}")

    # =====================================================================
    # Blocs suivants : jeu binaire uniquement
    # =====================================================================
    data = load_geolife(task="binary", scenario="balanced", n_samples=2200,
                        standardize=True, seed=seed)
    X, y, traj = data["X_std"], data["y"], data["traj_id"]
    classes = np.unique(y)
    d_med = compute_median_distance(X, max_samples=len(y), seed=seed)
    folds = make_cv_folds(y, groups=traj, n_splits=n_folds, seed=seed)
    all_idx = np.arange(len(y))
    budget_main = budgets[-1]

    # ---------------------------------------------------------------------
    # D4 : sensibilite au bruit d'etiquettes
    # ---------------------------------------------------------------------
    print("\n[Geolife_bin] D4 : sensibilite au bruit d'etiquettes de graines...")
    # Trois regimes contrastes : capacite maximale, optimum empirique, graphe tres lisse.
    noise_sigmas = _pick_factors(sigma_factors, [0.03, 0.12, 0.50])
    for c in noise_sigmas:
        solver = HarmonicSolver(sigma=c * d_med, solver_type="cholesky")
        W = solver.build_weight_matrix(X)
        for rate in (NOISE_RATES if not quick else NOISE_RATES[::2]):
            accs: list[float] = []
            for k, test_idx in enumerate(folds):
                train_idx = np.setdiff1d(all_idx, test_idx)
                L = select_labeled_indices(y, train_idx, budget=budget_main,
                                           seed=seed + 31 * k + budget_main)
                rng = np.random.default_rng(seed + 977 * k + int(1000 * rate))
                y_L_noisy, _ = corrupt_seed_labels(y[L], rate, classes, rng)
                res = _solve_and_diagnose(X, y, W, L, test_idx, classes, solver,
                                          y_L_override=y_L_noisy,
                                          with_influence=False, with_energy=False)
                accs.append(res["bal_acc_cmn"])
            rows_noise.append({
                "dataset": "Geolife_bin", "sigma_factor": c, "noise_rate": rate,
                "budget": budget_main, "bal_acc_cmn_mean": float(np.mean(accs)),
                "bal_acc_cmn_std": float(np.std(accs)), "n_folds": len(accs),
            })
        base = [r for r in rows_noise if r["sigma_factor"] == c and r["noise_rate"] == 0.0][0]
        worst = [r for r in rows_noise if r["sigma_factor"] == c][-1]
        print(f"    c={c:4.2f} : {base['bal_acc_cmn_mean']:.3f} (0% bruit) -> "
              f"{worst['bal_acc_cmn_mean']:.3f} ({100 * worst['noise_rate']:.0f}% bruit) "
              f"| variation = {worst['bal_acc_cmn_mean'] - base['bal_acc_cmn_mean']:+.3f}")

    # ---------------------------------------------------------------------
    # D5 : stabilite des predictions entre tirages de graines
    # ---------------------------------------------------------------------
    print("\n[Geolife_bin] D5 : stabilite des predictions entre tirages de graines...")
    for c in sigma_factors:
        solver = HarmonicSolver(sigma=c * d_med, solver_type="cholesky")
        W = solver.build_weight_matrix(X)
        dis, uns, acc_sd = [], [], []
        for k, test_idx in enumerate(folds):
            train_idx = np.setdiff1d(all_idx, test_idx)
            preds, accs = [], []
            for draw in range(n_draws_stab):
                L = select_labeled_indices(y, train_idx, budget=budget_main,
                                           seed=seed + 101 * k + 7 * draw)
                res = _solve_and_diagnose(X, y, W, L, test_idx, classes, solver,
                                          with_influence=False, with_energy=False)
                preds.append(res.pop("_pred_cmn"))
                accs.append(res["bal_acc_cmn"])
            st = prediction_disagreement(preds)
            dis.append(st["mean_pairwise_disagreement"])
            uns.append(st["unstable_point_frac"])
            acc_sd.append(float(np.std(accs)))
        rows_stab.append({
            "dataset": "Geolife_bin", "sigma_factor": c, "budget": budget_main,
            "n_draws": n_draws_stab,
            "disagreement_mean": float(np.mean(dis)),
            "unstable_point_frac_mean": float(np.mean(uns)),
            "acc_std_across_draws_mean": float(np.mean(acc_sd)),
        })
        print(f"    c={c:4.2f} : desaccord moyen = {np.mean(dis):.3f} | "
              f"points instables = {100 * np.mean(uns):5.1f}% | "
              f"ecart-type de la precision = {np.mean(acc_sd):.3f}")

    # ---------------------------------------------------------------------
    # P2 : trois facons de choisir sigma
    # ---------------------------------------------------------------------
    print("\n[Geolife_bin] P2 : sigma fixe vs entropie minimale vs validation sur graines...")
    for k, test_idx in enumerate(folds):
        train_idx = np.setdiff1d(all_idx, test_idx)
        L = select_labeled_indices(y, train_idx, budget=budget_main,
                                   seed=seed + 31 * k + budget_main)

        def _test_score(sig: float) -> float:
            """Score de test d'une echelle donnee, modele ajuste sur TOUT L."""
            sv = HarmonicSolver(sigma=sig, solver_type="cholesky")
            Wl = sv.build_weight_matrix(X)
            return _solve_and_diagnose(X, y, Wl, L, test_idx, classes, sv,
                                       with_influence=False, with_energy=False)["bal_acc_cmn"]

        # (a) sigma fixe a 0.50 * d_med, comme dans l'Appendice 1.
        sig_fixed = 0.50 * d_med
        acc_fixed = _test_score(sig_fixed)

        # (b) sigma appris par minimisation de l'entropie PageRank-lissee (Appendice 3).
        #     L'objectif n'utilise aucune etiquette de test, mais rien ne garantit que son
        #     minimum corresponde a la meilleure generalisation : c'est ce que l'on teste.
        y_lab = np.full(len(y), -1, dtype=np.int64)
        y_lab[L] = y[L]
        sv_opt = HarmonicSolver(sigma=sig_fixed, solver_type="lu")
        opt = sv_opt.optimize_sigma_entropy(
            X, y_lab, sigma_init=sig_fixed, eps=0.01, method="direct",
            anisotropic=False, max_iter=30,
        )
        sig_entropy = float(np.asarray(opt["sigma_opt"]).ravel()[0])
        acc_entropy = _test_score(sig_entropy)

        # (c) sigma choisi sur des TRAJECTOIRES de graines tenues a l'ecart.
        #     Les graines de validation sortent de L : elles deviennent non annotees pour
        #     le modele, mais on connait leurs etiquettes et on peut donc les scorer.
        L_fit, L_val = split_seeds_by_group(y, L, traj, classes, val_fraction=0.34,
                                            seed=seed + k)
        sig_val, best_val = sig_fixed, -np.inf
        if len(L_val) > 0 and len(np.unique(y[L_val])) == len(classes):
            for c in sigma_factors:
                sv = HarmonicSolver(sigma=c * d_med, solver_type="cholesky")
                Wl = sv.build_weight_matrix(X)
                v = _solve_and_diagnose(X, y, Wl, L_fit, L_val, classes, sv,
                                        with_influence=False, with_energy=False)["bal_acc_cmn"]
                if v > best_val:
                    best_val, sig_val = v, c * d_med
        acc_val = _test_score(sig_val)

        rows_sigma_sel.append({
            "dataset": "Geolife_bin", "fold": k, "budget": budget_main, "d_med": float(d_med),
            "n_val_seeds": int(len(L_val)), "n_fit_seeds": int(len(L_fit)),
            "sigma_fixed": float(sig_fixed), "factor_fixed": 0.50, "bal_acc_fixed": acc_fixed,
            "sigma_entropy": sig_entropy, "factor_entropy": sig_entropy / d_med,
            "bal_acc_entropy": acc_entropy,
            "entropy_init_bits": float(opt["entropy_init_bits"]),
            "entropy_final_bits": float(opt["entropy_final_bits"]),
            "n_iter_entropy": int(opt["n_iter"]),
            "sigma_heldout": float(sig_val), "factor_heldout": float(sig_val / d_med),
            "bal_acc_heldout": acc_val, "val_score_heldout": float(best_val),
        })
        print(f"    pli {k} : fixe c=0.50 -> {acc_fixed:.3f} | "
              f"entropie c={sig_entropy / d_med:.3f} -> {acc_entropy:.3f} | "
              f"graines tenues a l'ecart c={sig_val / d_med:.3f} -> {acc_val:.3f}")

    # ---------------------------------------------------------------------
    # P3 : regularisation PageRank (parametre eps du papier)
    # ---------------------------------------------------------------------
    print("\n[Geolife_bin] P3 : regularisation PageRank (eps)...")
    eps_sigmas = _pick_factors(sigma_factors, [0.03, 0.12, 0.50])
    for c in eps_sigmas:
        solver = HarmonicSolver(sigma=c * d_med, solver_type="lu")
        W = solver.build_weight_matrix(X)
        for eps in (EPS_VALUES if not quick else EPS_VALUES[::2]):
            accs, confs = [], []
            for k, test_idx in enumerate(folds):
                train_idx = np.setdiff1d(all_idx, test_idx)
                L = select_labeled_indices(y, train_idx, budget=budget_main,
                                           seed=seed + 31 * k + budget_main)
                is_lab = np.zeros(len(y), dtype=bool); is_lab[L] = True
                U = np.flatnonzero(~is_lab)
                f_l = (y[L] == classes[1]).astype(np.float64)
                f_u, *_ = solver.solve_pagerank_harmonic(W, L, U, f_l, eps=eps)
                # Decision CMN binaire, calibree par les priors estimes sur L.
                q = (float(np.sum(f_l)) + 1.0) / (float(len(L)) + 2.0)
                f_tilde = solver.cmn_probabilities_binary(f_u, q)
                pos = np.searchsorted(U, test_idx)
                pred = classes[(f_tilde[pos] >= 0.5).astype(int)]
                accs.append(float(balanced_accuracy_score(y[test_idx], pred)))
                confs.append(float(np.mean(np.maximum(f_tilde[pos], 1.0 - f_tilde[pos]))))
            rows_eps.append({
                "dataset": "Geolife_bin", "sigma_factor": c, "eps": eps,
                "budget": budget_main, "bal_acc_mean": float(np.mean(accs)),
                "bal_acc_std": float(np.std(accs)), "mean_confidence": float(np.mean(confs)),
            })
        best = max([r for r in rows_eps if r["sigma_factor"] == c], key=lambda r: r["bal_acc_mean"])
        base = [r for r in rows_eps if r["sigma_factor"] == c and r["eps"] == 0.0][0]
        print(f"    c={c:4.2f} : eps=0 -> {base['bal_acc_mean']:.3f} | "
              f"meilleur eps={best['eps']:g} -> {best['bal_acc_mean']:.3f} "
              f"(gain {best['bal_acc_mean'] - base['bal_acc_mean']:+.3f})")

    # =====================================================================
    # D3 et P1 : relecture des resultats de l'Appendice 6
    # =====================================================================
    rows_optimism, rows_1se = _appendix6_blocks(seed=seed)

    # =====================================================================
    # Ecriture des artefacts
    # =====================================================================
    print("\n" + "-" * 92)
    outputs = {
        "appendix7_interpolation.csv": rows_interp,
        "appendix7_capacity_curve.csv": rows_capacity,
        "appendix7_selection_optimism.csv": rows_optimism,
        "appendix7_label_noise.csv": rows_noise,
        "appendix7_stability.csv": rows_stab,
        "appendix7_prevention_1se.csv": rows_1se,
        "appendix7_sigma_selection.csv": rows_sigma_sel,
        "appendix7_pagerank_eps.csv": rows_eps,
    }
    for fname, rows in outputs.items():
        if rows:
            _save_csv(METRICS / fname, rows)
            print(f"  [OK] {METRICS / fname} ({len(rows)} lignes)")
        else:
            print(f"  [--] {fname} : aucun resultat (bloc ignore)")

    report["elapsed_sec"] = float(time.perf_counter() - t0)
    report["n_rows"] = {k: len(v) for k, v in outputs.items()}
    with open(METRICS / "appendix7_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=_json_default)
    print(f"  [OK] {METRICS / 'appendix7_report.json'}")

    _plot_overfitting(rows_capacity, rows_optimism, rows_noise, rows_stab,
                      rows_sigma_sel, rows_eps, FIGURES)

    print(f"\n[OK] Appendice 7 termine en {time.perf_counter() - t0:.1f}s.")
    return {**outputs, "report": report}


def _appendix6_blocks(seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    D3 (optimisme de selection) et P1 (regle du 1-ecart-type), a partir des CSV de
    l'Appendice 6 : ces deux blocs sont de la comptabilite pure sur des scores deja
    calcules, ils ne relancent aucun solve.
    """
    outer = _read_csv(METRICS / "appendix6_geolife_cv_outer_grid.csv")
    inner = _read_csv(METRICS / "appendix6_geolife_cv_inner_grid.csv")
    if not outer or not inner:
        print("\n[INFO] CSV de l'Appendice 6 absents : D3 et P1 ignores "
              "(lancer d'abord 'python main.py --phase cv').")
        return [], []

    rows_opt: list[dict[str, Any]] = []
    rows_1se: list[dict[str, Any]] = []

    datasets = sorted({str(r["dataset"]) for r in outer})
    for ds in datasets:
        o_ds = [r for r in outer if r["dataset"] == ds]
        budgets = sorted({r["budget"] for r in o_ds}, key=lambda b: b if b > 0 else 1e9)

        # ---- D3 : optimisme en fonction du nombre de configurations essayees -----
        for b in budgets:
            # Score externe moyen de chaque configuration (moyenne sur plis et tirages),
            # pour la meilleure des deux regles de decision : c'est ce que l'on
            # rapporterait en balayant la grille et en gardant le maximum.
            per_cfg: dict[str, list[float]] = {}
            for r in o_ds:
                if r["budget"] != b:
                    continue
                best_rule = max(float(r["thresh_bal_acc"]), float(r["cmn_bal_acc"]))
                per_cfg.setdefault(str(r["config"]), []).append(best_rule)
            scores = np.array([np.mean(v) for v in per_cfg.values()])
            n_cfg = len(scores)
            sizes = sorted({1, 2, 3, 5, 8, 12, 16, 20, n_cfg})
            for row in selection_optimism_curve(scores, [s for s in sizes if s <= n_cfg], seed=seed):
                rows_opt.append({"dataset": ds, "budget": b, "n_configs_available": n_cfg, **row})

        # ---- P1 : regle du 1-ecart-type contre argmax ---------------------------
        i_ds = [r for r in inner if r["dataset"] == ds]
        o_index = {(str(r["config"]), r["outer_fold"], r["budget"], r["draw"]): r for r in o_ds}
        for b in budgets:
            keys = sorted({(r["outer_fold"], r["draw"]) for r in i_ds if r["budget"] == b})
            for (k_out, draw) in keys:
                # Score interne moyen et ecart-type de chaque (config, regle).
                cands: list[dict[str, Any]] = []
                buckets: dict[tuple[str, str], list[float]] = {}
                meta: dict[str, dict[str, Any]] = {}
                for r in i_ds:
                    if r["budget"] != b or r["outer_fold"] != k_out or r["draw"] != draw:
                        continue
                    cfg = str(r["config"])
                    meta[cfg] = {"sigma_factor": float(r["sigma_factor"]),
                                 "k_neighbors": None if float(r["k_neighbors"]) < 0 else int(r["k_neighbors"])}
                    for rule in ("thresh", "cmn"):
                        buckets.setdefault((cfg, rule), []).append(float(r[f"{rule}_bal_acc"]))
                for (cfg, rule), vals in buckets.items():
                    cands.append({"config": cfg, "rule": rule,
                                  "score_mean": float(np.mean(vals)),
                                  "score_std": float(np.std(vals)),
                                  "n_folds": len(vals), **meta[cfg]})
                if not cands:
                    continue

                argmax = max(cands, key=lambda c: (c["score_mean"], c["config"], c["rule"]))
                chosen = one_standard_error_rule(cands)

                def _outer(cfg: str, rule: str) -> float:
                    r = o_index.get((cfg, k_out, b, draw))
                    return float(r[f"{rule}_bal_acc"]) if r is not None else float("nan")

                rows_1se.append({
                    "dataset": ds, "budget": b, "outer_fold": k_out, "draw": draw,
                    "argmax_config": argmax["config"], "argmax_rule": argmax["rule"],
                    "argmax_inner": argmax["score_mean"],
                    "argmax_outer": _outer(argmax["config"], argmax["rule"]),
                    "onese_config": chosen["config"], "onese_rule": chosen["rule"],
                    "onese_inner": chosen["score_mean"],
                    "onese_outer": _outer(chosen["config"], chosen["rule"]),
                    "inner_sacrificed": float(chosen["score_sacrificed"]),
                    "n_within_one_se": int(chosen["n_within_one_se"]),
                    "same_choice": bool(argmax["config"] == chosen["config"]
                                        and argmax["rule"] == chosen["rule"]),
                })

    if rows_1se:
        for ds in sorted({str(r["dataset"]) for r in rows_1se}):
            sub = [r for r in rows_1se if r["dataset"] == ds]
            a = float(np.nanmean([r["argmax_outer"] for r in sub]))
            s = float(np.nanmean([r["onese_outer"] for r in sub]))
            sd_a = float(np.nanstd([r["argmax_outer"] for r in sub]))
            sd_s = float(np.nanstd([r["onese_outer"] for r in sub]))
            same = 100.0 * float(np.mean([r["same_choice"] for r in sub]))
            print(f"\n[{ds}] P1 regle du 1-ecart-type : argmax = {a:.4f} (ecart-type {sd_a:.4f}) | "
                  f"1-SE = {s:.4f} (ecart-type {sd_s:.4f}) | choix identique dans {same:.0f}% des cas")
    return rows_opt, rows_1se


def _plot_overfitting(
    capacity: list[dict[str, Any]],
    optimism: list[dict[str, Any]],
    noise: list[dict[str, Any]],
    stability: list[dict[str, Any]],
    sigma_sel: list[dict[str, Any]],
    eps_rows: list[dict[str, Any]],
    figures_dir: Path,
) -> None:
    """
    Figure 2 x 3 de synthese.

    (1) Capacite contre generalisation : nombre effectif de graines et precision de test
        en fonction de sigma. (2) Calibration : confiance moyenne contre precision.
        (3) Optimisme de selection en fonction de la taille de la grille.
        (4) Sensibilite au bruit d'etiquettes. (5) Stabilite entre tirages de graines.
        (6) Effet des trois preventions.
    """
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.6))

    # ---- (1) capacite vs generalisation ---------------------------------
    ax = axes[0][0]
    ds_main = "Geolife_bin"
    sub = sorted([r for r in capacity if r["dataset"] == ds_main
                  and r["budget"] == max(x["budget"] for x in capacity)],
                 key=lambda r: r["sigma_factor"])
    if sub:
        xs = [r["sigma_factor"] for r in sub]
        ax.plot(xs, [r.get("effective_seeds_frac_mean", np.nan) for r in sub],
                marker="o", color="#d62728", lw=2.0,
                label="Graines effectives / $l$ (capacite)")
        ax.set_xscale("log")
        ax.set_xlabel(r"Facteur $c$ ($\sigma = c \cdot d_{med}$), echelle log", fontsize=10)
        ax.set_ylabel("Fraction des graines reellement influentes", color="#d62728", fontsize=10)
        ax.tick_params(axis="y", labelcolor="#d62728")
        ax.set_ylim(0, 1.05)
        ax2 = ax.twinx()
        ax2.errorbar(xs, [r["bal_acc_cmn_mean"] for r in sub],
                     yerr=[r["bal_acc_cmn_std"] for r in sub],
                     marker="s", color="#1f77b4", lw=2.0, capsize=3,
                     label="Balanced accuracy (test)")
        ax2.set_ylabel("Balanced accuracy hors echantillon", color="#1f77b4", fontsize=10)
        ax2.tick_params(axis="y", labelcolor="#1f77b4")
        # A tres petite echelle le graphe se fragmente : une part importante des points
        # ne recoit aucune influence et c'est CMN, non le modele, qui tranche. On grise
        # cette zone pour qu'on ne lise pas son score comme une performance du modele.
        frag = [r for r in sub if (r.get("calib_degenerate_frac_mean") or 0.0) > 0.05]
        if frag:
            x_frag = max(r["sigma_factor"] for r in frag)
            ax.axvspan(min(xs) / 1.15, x_frag * 1.12, color="gray", alpha=0.13, zorder=0)
            ax.annotate("graphe fragmente\n(points sans graine)",
                        xy=(min(xs) * 1.05, 0.52), fontsize=7.5, color="#555555",
                        style="italic")
        clean = [r for r in sub if (r.get("calib_degenerate_frac_mean") or 0.0) <= 0.05]
        best = max(clean or sub, key=lambda r: r["bal_acc_cmn_mean"])
        ax2.axvline(best["sigma_factor"], color="gray", ls="--", lw=1.2)
        ax2.annotate(f"optimum exploitable\n$c={best['sigma_factor']:.2f}$",
                     xy=(best["sigma_factor"], best["bal_acc_cmn_mean"]),
                     xytext=(6, -30), textcoords="offset points", fontsize=8.5, color="gray")
        ax.set_title(f"{ds_main}\nSURAPPRENTISSAGE a gauche, SOUS-APPRENTISSAGE a droite",
                     fontsize=10.5, fontweight="bold")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="upper center")
    ax.grid(True, alpha=0.3)

    # ---- (2) calibration -------------------------------------------------
    ax = axes[0][1]
    if sub:
        xs = [r["sigma_factor"] for r in sub]
        ax.plot(xs, [r["calib_mean_confidence_mean"] for r in sub], marker="o",
                color="#ff7f0e", lw=2.0, label="Confiance moyenne annoncee")
        ax.plot(xs, [r["calib_accuracy_mean"] for r in sub], marker="s",
                color="#2ca02c", lw=2.0, label="Precision reelle")
        ax.fill_between(xs, [r["calib_accuracy_mean"] for r in sub],
                        [r["calib_mean_confidence_mean"] for r in sub],
                        color="#ff7f0e", alpha=0.18, label="Exces de confiance")
        ax.plot(xs, [r["calib_ece_mean"] for r in sub], marker="^", ls=":",
                color="#8c564b", lw=1.6, label="ECE (erreur de calibration)")
        ax.set_xscale("log")
        ax.set_xlabel(r"Facteur $c$, echelle log", fontsize=10)
        ax.set_ylabel("Probabilite", fontsize=10)
        ax.set_title(f"{ds_main}\nLe modele qui surapprend est sur-confiant",
                     fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(True, alpha=0.3)

    # ---- (3) optimisme de selection --------------------------------------
    ax = axes[0][2]
    if optimism:
        for ds in sorted({str(r["dataset"]) for r in optimism}):
            for b in sorted({r["budget"] for r in optimism if r["dataset"] == ds},
                            key=lambda x: x if x > 0 else 1e9):
                s = sorted([r for r in optimism if r["dataset"] == ds and r["budget"] == b],
                           key=lambda r: r["grid_size"])
                lab = f"{ds}, $l$={'tous' if b < 0 else int(b)}"
                ax.plot([r["grid_size"] for r in s], [r["optimism"] for r in s],
                        marker="o", lw=1.5, ms=4, label=lab)
        ax.set_xlabel("Nombre de configurations essayees", fontsize=10)
        ax.set_ylabel("Optimisme de selection (balanced accuracy)", fontsize=10)
        ax.set_title("Surapprentissage de la PROCEDURE\n"
                     "$\\mathbb{E}[\\max_m]$ croit avec la taille de la grille",
                     fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=7.0, loc="lower right", ncol=1)
    else:
        ax.text(0.5, 0.5, "Appendice 6 requis", ha="center", va="center", fontsize=11)
    ax.grid(True, alpha=0.3)

    # ---- (4) bruit d'etiquettes ------------------------------------------
    ax = axes[1][0]
    for c in sorted({r["sigma_factor"] for r in noise}):
        s = sorted([r for r in noise if r["sigma_factor"] == c], key=lambda r: r["noise_rate"])
        ax.errorbar([100 * r["noise_rate"] for r in s], [r["bal_acc_cmn_mean"] for r in s],
                    yerr=[r["bal_acc_cmn_std"] for r in s], marker="o", capsize=3,
                    lw=1.8, label=f"$c={c:.2f}$")
    ax.set_xlabel("Etiquettes de graines corrompues (%)", fontsize=10)
    ax.set_ylabel("Balanced accuracy (test)", fontsize=10)
    ax.set_title("Sensibilite au bruit d'etiquettes\n(la pente mesure la portee d'une graine fausse)",
                 fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(True, alpha=0.3)

    # ---- (5) stabilite ----------------------------------------------------
    ax = axes[1][1]
    s = sorted(stability, key=lambda r: r["sigma_factor"])
    if s:
        ax.plot([r["sigma_factor"] for r in s], [r["disagreement_mean"] for r in s],
                marker="o", color="#9467bd", lw=2.0, label="Desaccord entre tirages")
        ax.plot([r["sigma_factor"] for r in s], [r["unstable_point_frac_mean"] for r in s],
                marker="s", ls="--", color="#e377c2", lw=1.8, label="Points jamais stables")
        ax.plot([r["sigma_factor"] for r in s], [r["acc_std_across_draws_mean"] for r in s],
                marker="^", ls=":", color="#7f7f7f", lw=1.6, label="Ecart-type de la precision")
        ax.set_xscale("log")
        ax.set_xlabel(r"Facteur $c$, echelle log", fontsize=10)
        ax.set_ylabel("Proportion", fontsize=10)
        ax.set_title("Variance du modele : stabilite entre tirages de graines\n"
                     "(diagnostic sans aucune etiquette de test)",
                     fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8.0)
    ax.grid(True, alpha=0.3)

    # ---- (6) preventions --------------------------------------------------
    ax = axes[1][2]
    labels, values, errs, colors = [], [], [], []
    c_small = None  # echelle utilisee pour le volet PageRank, si ce volet existe
    if sigma_sel:
        for key, lab, col in (("fixed", "$\\sigma$ fixe\n$c=0.50$", "#7f7f7f"),
                              ("entropy", "$\\sigma$ par\nentropie", "#d62728"),
                              ("heldout", "$\\sigma$ valide\nsur graines", "#2ca02c")):
            v = [r[f"bal_acc_{key}"] for r in sigma_sel]
            labels.append(lab); values.append(float(np.mean(v))); errs.append(float(np.std(v)))
            colors.append(col)
    if eps_rows:
        c_small = min(r["sigma_factor"] for r in eps_rows)
        e0 = [r for r in eps_rows if r["sigma_factor"] == c_small and r["eps"] == 0.0]
        eb = max([r for r in eps_rows if r["sigma_factor"] == c_small],
                 key=lambda r: r["bal_acc_mean"])
        if e0:
            labels.append(f"PageRank\n$\\epsilon=0$")
            values.append(e0[0]["bal_acc_mean"]); errs.append(e0[0]["bal_acc_std"])
            colors.append("#bcbd22")
            labels.append(f"PageRank\n$\\epsilon={eb['eps']:g}$")
            values.append(eb["bal_acc_mean"]); errs.append(eb["bal_acc_std"])
            colors.append("#17becf")
    if labels:
        xs = np.arange(len(labels))
        ax.bar(xs, values, yerr=errs, capsize=4, color=colors, alpha=0.88,
               edgecolor="black", lw=0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8.0)
        ax.set_ylabel("Balanced accuracy (test)", fontsize=10)
        ax.set_ylim(0.0, min(1.05, (max(values) + max(errs)) * 1.32))
        ax.axhline(0.5, color="gray", ls="--", lw=1.0)
        titre = ("Effet des preventions" if c_small is None
                 else f"Effet des preventions (PageRank a $c={c_small:.2f}$)")
        ax.set_title(titre + "\n(plis de trajectoires disjointes)",
                     fontsize=10.5, fontweight="bold")
        # L'etiquette se place au-dessus de la moustache, sinon elle la chevauche.
        for x, v, e in zip(xs, values, errs):
            ax.text(x, v + e + 0.018, f"{v:.3f}", ha="center", fontsize=8.0)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    png = figures_dir / "appendix7_geolife_overfitting.png"
    pdf = figures_dir / "appendix7_geolife_overfitting.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {png}")
    print(f"  [OK] {pdf}")


def _replot_from_csv() -> None:
    """
    Redessine la figure de synthese a partir des CSV deja ecrits, sans relancer le
    moindre solve. Utile quand seul l'habillage d'un panneau change : l'experience
    complete coute environ cinq minutes, la figure quelques dixiemes de seconde.

    Les CSV ne contiennent que du texte : on reconvertit en flottant tout champ qui
    s'y prete, car les routines de trace indexent certaines colonnes sans passer par
    float(). Les colonnes reellement textuelles (nom de jeu, nom de regle) sont
    laissees telles quelles.
    """
    import csv as _csv

    def _load(name: str) -> list[dict[str, Any]]:
        path = METRICS / name
        if not path.exists():
            print(f"  [!] absent, ignore : {path.name}")
            return []
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(_csv.DictReader(fh))
        for row in rows:
            for key, val in row.items():
                if val is None or val == "":
                    continue
                try:
                    row[key] = float(val)
                except ValueError:
                    pass  # colonne textuelle : on la garde telle quelle
        return rows

    _plot_overfitting(
        _load("appendix7_capacity_curve.csv"),
        _load("appendix7_selection_optimism.csv"),
        _load("appendix7_label_noise.csv"),
        _load("appendix7_stability.csv"),
        _load("appendix7_sigma_selection.csv"),
        _load("appendix7_pagerank_eps.csv"),
        FIGURES,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Appendice 7 : quantification et prevention du surapprentissage."
    )
    parser.add_argument("--quick", action="store_true", help="Grille et plis reduits.")
    parser.add_argument("--seed", type=int, default=42, help="Graine globale.")
    parser.add_argument("--datasets", type=str, default="binary,multiclass",
                        help="Jeux pour la courbe de capacite : binary,multiclass.")
    parser.add_argument("--replot", action="store_true",
                        help="Redessine la figure depuis les CSV existants, sans recalcul.")
    args = parser.parse_args()
    if args.replot:
        _replot_from_csv()
        raise SystemExit(0)
    run_appendix7_geolife_overfitting(
        quick=args.quick,
        seed=args.seed,
        datasets=tuple(s.strip() for s in args.datasets.split(",") if s.strip()),
    )
