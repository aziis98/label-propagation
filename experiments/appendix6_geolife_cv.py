"""
Appendice 6 : validation croisee imbriquee anti-fuite du modele harmonique sur Geolife.

CE QUE FAIT CE SCRIPT (paragraphe introductif)
----------------------------------------------
Ce script met en place et execute le protocole de validation croisee du modele de
minimisation d'energie harmonique (Zhu, Ghahramani & Lafferty, ICML 2003) sur les
donnees GPS reelles de Microsoft GeoLife deja nettoyees et stockees dans
`data/geolife_processed.npz`. Jusqu'a l'Appendice 5, les hyperparametres du modele
etaient fixes a la main (sigma = 0.50 x d_med) ou balayes puis compares directement sur
les labels des points non annotes : les scores publies etaient donc des scores de
*selection*, optimistes par construction, et obtenus sur des decoupages ou des points
d'une meme trajectoire GPS pouvaient se retrouver a la fois comme graine annotee et comme
point evalue — deux points consecutifs d'une trajectoire etant quasi identiques, cela
revient a evaluer le modele sur ses propres graines. Le present script corrige ces deux
biais. Il execute, pour le jeu binaire Geolife_bin (walk contre car/bus, n = 2200) et
pour le jeu multiclasse Geolife_4 (walk / bike / bus / car, n = 4000), une validation
croisee imbriquee a plis de trajectoires disjointes : une boucle externe de 5 plis fournit
l'estimation de performance, et a l'interieur de chaque pli d'apprentissage une boucle
interne de 3 plis choisit les hyperparametres (echelle sigma du noyau RBF exprimee en
multiples de la distance mediane d_med, degre k du graphe k-NN creux ou graphe dense, et
regle de decision 'thresh' contre Class Mass Normalization). Le protocole est repete pour
plusieurs budgets d'annotation (peu de labels, budget intermediaire, puis tout le pli
d'apprentissage annote) et pour plusieurs tirages du sous-ensemble annote. En plus de
l'estimation imbriquee, le script produit trois elements de controle : la surface de score
interne complete sur la grille (sigma, k), qui montre ou se situe l'optimum et a quel point
il est plat ; une borne « oracle » obtenue en choisissant l'hyperparametre directement sur
le pli de test, dont l'ecart avec l'estimation imbriquee chiffre l'optimisme de la
selection ; et une comparaison de trois protocoles de decoupage a modele fixe
(trajectoires disjointes, utilisateurs disjoints, decoupage naif point par point) qui
chiffre directement la fuite d'information due a la correlation temporelle des points GPS.
La reference supervisee 1-NN, entrainee sur exactement les memes ensembles annotes, est
calculee partout afin de mesurer l'apport net de la semi-supervision. Toutes les sorties
sont deterministes a graine fixee et ecrites dans `results/metrics/appendix6_*` et
`results/figures/appendix6_*`.

SORTIES PRODUITES
-----------------
results/metrics/appendix6_geolife_cv_inner_grid.csv  : score interne de chaque (config, pli, budget, tirage).
results/metrics/appendix6_geolife_cv_outer_grid.csv  : score externe de chaque config (sert a l'oracle).
results/metrics/appendix6_geolife_cv_selection.csv   : config retenue et score externe, pli par pli.
results/metrics/appendix6_geolife_cv_summary.csv     : agregation par budget (resultat principal).
results/metrics/appendix6_geolife_cv_protocols.csv   : comparaison des 3 protocoles de decoupage.
results/metrics/appendix6_geolife_cv_report.json     : metadonnees, grille, audit de composition des plis.
results/figures/appendix6_geolife_cv_diagnostics.png/.pdf : figure 2 x 3 de synthese.

Usage
-----
    uv run python experiments/appendix6_geolife_cv.py            # grille par defaut (~20 min)
    uv run python experiments/appendix6_geolife_cv.py --quick    # verification rapide (~1 min)
    uv run python experiments/appendix6_geolife_cv.py --full-grid
    uv run python main.py --phase cv
"""

from __future__ import annotations

import os

# Bride le parallelisme BLAS : les matrices sont de taille moyenne (n <= 4000) et
# l'oversubscription des threads ralentit ici plus qu'elle n'accelere.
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

matplotlib.use("Agg")  # backend non interactif : le script tourne sans affichage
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
# GRILLES D'HYPERPARAMETRES
# =============================================================================
# Facteurs c tels que sigma = c * d_med. La borne basse (0.20) donne un graphe tres
# local (degre median faible, risque de deconnexion) ; la borne haute (0.70) un graphe
# tres lisse ou toutes les classes se melangent. L'optimum des Appendices 1 et 4 se
# situait a 0.50 : la grille l'encadre des deux cotes.
SIGMA_FACTORS_DEFAULT = [0.20, 0.35, 0.50, 0.70]
# None = graphe RBF dense ; k = graphe k-NN creux symetrise ('average').
K_VALUES_DEFAULT: list[int | None] = [None, 3, 5, 10, 15]

SIGMA_FACTORS_FULL = [0.15, 0.20, 0.25, 0.35, 0.50, 0.70, 1.00]
K_VALUES_FULL: list[int | None] = [None, 3, 5, 8, 10, 15, 25]

SIGMA_FACTORS_QUICK = [0.35, 0.50]
K_VALUES_QUICK: list[int | None] = [None, 10]

CRITERION = "bal_acc"  # critere de selection : insensible au desequilibre de classes


def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Ecrit une liste de dicts en CSV, en prenant l'union ordonnee des cles comme entete."""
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
    """Rend serialisables les types numpy rencontres dans les metadonnees."""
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
    Execute la validation croisee imbriquee sur Geolife et ecrit tous les artefacts.

    Parameters
    ----------
    quick : bool
        Grille et nombre de plis reduits : sert a verifier que la chaine complete
        tourne (~1 min) sans pretendre a un resultat publiable.
    full_grid : bool
        Grille etendue 7 x 7 (49 configurations) : environ 2.5 fois plus lent.
    seed : int
        Graine unique d'ou derivent tous les tirages (plis, ensembles annotes).
    datasets : tuple[str, ...]
        Sous-ensemble de {'binary', 'multiclass'} a traiter.
    """
    t_start = time.perf_counter()
    print("=" * 92)
    print("APPENDICE 6 : Validation croisee imbriquee anti-fuite (Geolife, modele harmonique)")
    print("=" * 92)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # --- Choix de la grille et du nombre de plis -----------------------------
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
        f"[Config] grille = {len(grid)} configurations "
        f"({len(sigma_factors)} sigma x {len(k_values)} graphes) x 2 regles de decision"
    )
    print(f"[Config] plis externes = {n_outer}, plis internes = {n_inner}, tirages = {n_draws}")
    print(f"[Config] critere de selection = {CRITERION}, graine = {seed}")

    # --- Definition des deux jeux de donnees ---------------------------------
    # Les budgets d'annotation sont adaptes au nombre de classes : il faut au moins
    # une graine par classe, et l'interet du semi-supervise est le regime l << n.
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
        print(f"[{name}] chargement des donnees nettoyees (data/geolife_processed.npz)")
        data = load_geolife(standardize=True, seed=seed, **spec["loader"])  # type: ignore[arg-type]
        X = data["X_std"]          # features z-scorees : [x_m, y_m, v, a, dtheta, z]
        y = data["y"]
        traj_id = data["traj_id"]  # groupe « trajectoire » : la cle anti-fuite
        user_id = data["user_id"]  # groupe « utilisateur » : protocole le plus severe
        n = len(y)

        # d_med ne depend que de X : calcule une seule fois et partage par toute la grille.
        d_med = compute_median_distance(X, max_samples=n, seed=seed)
        print(
            f"[{name}] n={n}, m={X.shape[1]}, classes={np.unique(y).tolist()}, "
            f"trajectoires={len(np.unique(traj_id))}, utilisateurs={len(np.unique(user_id))}, "
            f"d_med={d_med:.4f}"
        )

        # ------------------------------------------------------------------
        # (1) Resultat principal : CV imbriquee a trajectoires disjointes
        # ------------------------------------------------------------------
        print(f"[{name}] validation croisee imbriquee (plis de trajectoires disjointes)...")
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

        print(f"[{name}] {out['meta']['n_harmonic_solves']} solves harmoniques "
              f"en {out['meta']['elapsed_sec']:.1f}s")
        print(f"[{name}] resultat principal ({CRITERION}) :")
        for r in out["summary_records"]:
            b_lab = "tous" if r["budget"] == -1 else str(r["budget"])
            print(
                f"    l={b_lab:>5s} | imbriquee = {r[f'nested_{CRITERION}_mean']:.4f} "
                f"+/- {r[f'nested_{CRITERION}_std']:.4f} | "
                f"oracle = {r[f'oracle_{CRITERION}_mean']:.4f} "
                f"(ecart {r[f'selection_gap_{CRITERION}_mean']:+.4f}) | "
                f"1-NN = {r.get(f'onenn_{CRITERION}_mean', float('nan')):.4f} | "
                f"config modale = {r['modal_config']} / {r['modal_rule']} "
                f"({100 * r['modal_config_freq']:.0f}%)"
            )

        # ------------------------------------------------------------------
        # (2) Comparaison des protocoles de decoupage, A MODELE FIXE
        #     La configuration de reference est celle que la CV imbriquee retient le
        #     plus souvent : on la fige, puis on ne fait varier que le decoupage.
        #     L'ecart de score mesure alors uniquement la fuite d'information.
        # ------------------------------------------------------------------
        sel_cfgs = [r["selected_config"] for r in out["selection_records"]]
        sel_rules = [r["selected_rule"] for r in out["selection_records"]]
        ref_label = max(set(sel_cfgs), key=sel_cfgs.count)
        ref_rule = max(set(sel_rules), key=sel_rules.count)
        ref_cfg = next(c for c in grid if c.label == ref_label)
        print(f"[{name}] protocoles compares a modele fixe : {ref_label} / {ref_rule}")

        protocol_defs = [
            ("trajectory", traj_id, "Trajectoires disjointes"),
            ("user", user_id, "Utilisateurs disjoints"),
            ("pointwise", None, "Point par point (naif)"),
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
                b_lab = "tous" if b == -1 else str(b)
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
    # (3) Ecriture des artefacts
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
    # (4) Figure de synthese
    # ------------------------------------------------------------------
    _plot_diagnostics(
        inner_records=all_inner,
        summary_records=all_summary,
        protocol_records=all_protocols,
        sigma_factors=sigma_factors,
        k_values=k_values,
        figures_dir=figures_dir,
    )

    print(f"\n[OK] Appendice 6 termine en {time.perf_counter() - t_start:.1f}s.")
    return {
        "inner": all_inner,
        "outer": all_outer,
        "selection": all_selection,
        "summary": all_summary,
        "protocols": all_protocols,
        "report": report,
    }


def _plot_diagnostics(
    inner_records: list[dict[str, Any]],
    summary_records: list[dict[str, Any]],
    protocol_records: list[dict[str, Any]],
    sigma_factors: list[float],
    k_values: list[int | None],
    figures_dir: Path,
) -> None:
    """
    Trace une figure 2 x 3 (une ligne par jeu de donnees) :

    colonne 1 : carte de chaleur du score INTERNE moyen sur la grille (sigma, graphe),
                regle CMN, au plus petit budget d'annotation. Montre la position et la
                platitude de l'optimum : un optimum plat signifie que le reglage de sigma
                est peu critique, un optimum pique signifie qu'il faut le valider.
    colonne 2 : score imbriquee en fonction du budget d'annotation, avec la borne oracle
                (selection sur le test) et la reference supervisee 1-NN.
    colonne 3 : comparaison des trois protocoles de decoupage a modele fixe. L'ecart
                entre « point par point » et « trajectoires disjointes » est la mesure
                directe de la fuite d'information.
    """
    datasets = []
    for r in summary_records:
        if r["dataset"] not in datasets:
            datasets.append(r["dataset"])
    if not datasets:
        return

    def b_lab(b: Any) -> str:
        """Etiquette d'un budget : entier, ou « tous » pour le code -1."""
        bi = int(float(b))
        return "tous" if bi < 0 else str(bi)

    n_rows = len(datasets)
    fig, axes = plt.subplots(n_rows, 3, figsize=(17.0, 5.1 * n_rows), squeeze=False)
    graph_labels = ["dense" if k is None else f"knn{k}" for k in k_values]

    for row_i, ds in enumerate(datasets):
        # ---------------- colonne 1 : carte de chaleur de la selection -------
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
        ax.set_xlabel("Type de graphe", fontsize=10)
        ax.set_ylabel(r"Facteur $c$ ($\sigma = c \cdot d_{med}$)", fontsize=10)
        ax.set_title(
            f"{ds}\nScore interne (CMN, $l={b_lab(b_focus)}$)", fontsize=10.5, fontweight="bold"
        )
        # Annotation de chaque cellule + marquage de l'optimum.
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

        # ---------------- colonne 2 : score imbrique vs budget ---------------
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
                    color="#1f77b4", label="CV imbriquee (non biaisee)")
        ax.plot(xs, oracle, marker="^", ls="--", lw=1.6, color="#d62728",
                label="Oracle (selection sur le test)")
        ax.plot(xs, onenn, marker="s", ls=":", lw=1.6, color="#2ca02c",
                label="1-NN supervise (meme $L$)")
        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Budget d'annotation $l$", fontsize=10)
        ax.set_ylabel("Balanced accuracy", fontsize=10)
        ax.set_title(f"{ds}\nEstimation imbriquee vs oracle vs 1-NN", fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower right")

        # ---------------- colonne 3 : comparaison des protocoles -------------
        ax = axes[row_i][2]
        p_rows = [r for r in protocol_records if r["dataset"] == ds]
        protos = [("trajectory", "Trajectoires\ndisjointes", "#1f77b4"),
                  ("user", "Utilisateurs\ndisjoints", "#9467bd"),
                  ("pointwise", "Point par point\n(naif)", "#ff7f0e")]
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
        ax.set_xlabel("Budget d'annotation $l$", fontsize=10)
        ax.set_ylabel("Balanced accuracy", fontsize=10)
        ax.set_title(f"{ds}\nEffet du protocole de decoupage (modele fixe)",
                     fontsize=10.5, fontweight="bold")
        ax.axhline(0.5 if "bin" in ds else 0.25, color="gray", ls="--", lw=1.0,
                   label="Hasard")
        ax.grid(True, axis="y", alpha=0.3)
        # On reserve de la place au-dessus des barres pour que la legende ne les
        # recouvre pas : sans cela elle se superpose au groupe le plus haut.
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
        description="Appendice 6 : validation croisee imbriquee anti-fuite sur Geolife."
    )
    parser.add_argument("--quick", action="store_true",
                        help="Grille et plis reduits (verification rapide de la chaine).")
    parser.add_argument("--full-grid", action="store_true",
                        help="Grille etendue 7x7 (49 configurations).")
    parser.add_argument("--seed", type=int, default=42, help="Graine globale.")
    parser.add_argument("--datasets", type=str, default="binary,multiclass",
                        help="Jeux a traiter, separes par des virgules : binary,multiclass.")
    args = parser.parse_args()
    run_appendix6_geolife_cv(
        quick=args.quick,
        full_grid=args.full_grid,
        seed=args.seed,
        datasets=tuple(s.strip() for s in args.datasets.split(",") if s.strip()),
    )
