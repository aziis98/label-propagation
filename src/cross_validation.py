"""
Validation croisee (cross-validation) anti-fuite pour l'apprentissage semi-supervise harmonique.

CE QUE FAIT CE MODULE (paragraphe introductif)
----------------------------------------------
Ce module implemente un protocole complet de validation croisee *imbriquee* (nested
cross-validation) pour le modele de minimisation d'energie harmonique de Zhu,
Ghahramani & Lafferty (ICML 2003) tel qu'il est implemente dans `src/harmonic_solver.py`.
Le probleme a resoudre est le suivant : le modele harmonique est **transductif** (il
resout un systeme lineaire sur TOUT le graphe des n points, labellises L et non
labellises U a la fois) et il possede des hyperparametres sensibles — l'echelle sigma du
noyau RBF, le degre k du graphe k-NN, et la regle de decision (seuil brut 'thresh' contre
Class Mass Normalization 'cmn'). Jusqu'ici, dans ce depot, ces hyperparametres etaient
fixes *a priori* (sigma = c * d_med avec c choisi a la main) ou balayes puis compares
directement sur les labels de test, ce qui surestime la performance reelle. Ce module
corrige ce point en trois temps. (1) Il construit des plis (folds) qui respectent la
structure de dependance des donnees GPS : deux points consecutifs d'une meme trajectoire
sont quasi identiques, donc un decoupage point-par-point melangerait la meme trajectoire
entre apprentissage et test et produirait une precision artificiellement elevee ; on
decoupe donc par **groupes disjoints** (trajectoire, ou meme utilisateur) via
`StratifiedGroupKFold`, le decoupage point-par-point n'etant conserve que comme temoin
pour *mesurer* cette fuite. (2) Pour chaque pli externe, les hyperparametres sont choisis
par une validation croisee **interne** qui n'utilise que les labels du sous-ensemble
d'apprentissage ; le pli externe, jamais vu pendant la selection, sert uniquement a
estimer la performance. Les labels des points de test ne sont utilises qu'au moment du
calcul de la metrique finale : les points de test restent dans le graphe comme points non
labellises (c'est exactement le cadre transductif), et d_med comme les poids W ne
dependent que de X, donc aucune information de label ne fuit par la construction du
graphe. (3) Comme le regime d'interet de la methode est celui ou l'on dispose de tres peu
de labels, le protocole est repete pour plusieurs budgets d'annotation l (par exemple
l = 10, l = 50, puis « tous les points d'apprentissage »), avec plusieurs tirages
aleatoires du sous-ensemble annote pour mesurer la variance due a ce tirage. Le module
renvoie, en plus de l'estimation imbriquee non biaisee, (a) la surface de score interne
complete (utile pour voir ou se situe l'optimum en sigma et en k), (b) une borne
« oracle » obtenue en selectionnant l'hyperparametre directement sur le pli de test, qui
quantifie l'optimisme de la selection, et (c) une reference supervisee 1-NN entrainee sur
les memes ensembles annotes. Toutes les fonctions sont deterministes a graine fixee et
sans effet de bord : l'orchestration, les fichiers CSV/JSON et les figures sont produits
par `experiments/appendix6_geolife_cv.py`.

ORGANISATION DU FICHIER
-----------------------
1. `GraphConfig`            : un point de la grille d'hyperparametres (sigma_factor, k, rule implicite).
2. `make_cv_folds`          : plis de validation croisee, par groupes disjoints ou point-par-point.
3. `describe_folds`         : audit de composition des plis (classes, groupes, tailles).
4. `select_labeled_indices` : tirage de l'ensemble annote L a l'interieur d'un pli d'apprentissage.
5. `fold_metrics`           : metriques d'un pli (accuracy, balanced accuracy, macro-F1, rappels).
6. `evaluate_harmonic_fold` : un solve harmonique + evaluation des deux regles de decision.
7. `one_nn_fold`            : reference supervisee 1-NN sur le meme pli.
8. `nested_cross_validate`  : la boucle imbriquee complete (coeur du module).
9. `cross_validate_fixed`   : CV simple (non imbriquee) a hyperparametres fixes, pour comparer les protocoles.

Reference : X. Zhu, Z. Ghahramani, J. Lafferty, "Semi-Supervised Learning Using Gaussian
Fields and Harmonic Functions", ICML 2003 (voir `docs/PAPER.pdf`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from src.harmonic_solver import HarmonicSolver

# Metriques disponibles comme critere de selection dans la boucle interne.
METRIC_KEYS = ("acc", "bal_acc", "macro_f1")

# Les deux regles de decision du papier : seuil brut (argmax de F_U) et
# Class Mass Normalization (re-ponderation par les priors estimes sur L).
DECISION_RULES = ("thresh", "cmn")


# =============================================================================
# 1. GRILLE D'HYPERPARAMETRES
# =============================================================================
@dataclass(frozen=True)
class GraphConfig:
    """
    Un point de la grille d'hyperparametres du graphe.

    Parameters
    ----------
    sigma_factor : float
        Facteur c tel que sigma = c * d_med, ou d_med est la distance euclidienne
        mediane entre paires de points de X. On parametre en multiples de d_med (et
        non en valeur absolue) pour que la grille reste comparable d'un jeu de
        donnees a l'autre ; d_med ne depend que de X, jamais des labels.
    k_neighbors : int | None
        None  -> graphe RBF dense (toutes les paires ont un poids non nul).
        k >= 1 -> graphe k-NN creux symetrise (beaucoup moins d'aretes, Laplacien
        mieux conditionne, mais risque de composantes connexes sans graine).
    knn_symmetrization : {'average', 'union'}
        Mode de symetrisation du graphe k-NN (ignore si k_neighbors is None).
    """

    sigma_factor: float
    k_neighbors: int | None = None
    knn_symmetrization: Literal["average", "union"] = "average"

    @property
    def graph_label(self) -> str:
        """Etiquette courte et lisible du type de graphe, pour les CSV et les figures."""
        if self.k_neighbors is None:
            return "dense"
        return f"knn{self.k_neighbors}"

    @property
    def label(self) -> str:
        """Etiquette complete de la configuration, unique dans la grille."""
        return f"c={self.sigma_factor:.2f}|{self.graph_label}"


def build_graph_grid(
    sigma_factors: Sequence[float],
    k_values: Sequence[int | None],
    knn_symmetrization: Literal["average", "union"] = "average",
) -> list[GraphConfig]:
    """
    Produit le produit cartesien (sigma_factor x k) de la grille d'hyperparametres.

    La regle de decision ('thresh' / 'cmn') n'entre PAS dans ce produit : les deux
    regles se deduisent du meme vecteur harmonique F_U sans recalcul, elles sont donc
    evaluees gratuitement pour chaque configuration et selectionnees en meme temps.
    """
    return [
        GraphConfig(sigma_factor=float(c), k_neighbors=k, knn_symmetrization=knn_symmetrization)
        for c in sigma_factors
        for k in k_values
    ]


# =============================================================================
# 2. CONSTRUCTION DES PLIS (le point critique anti-fuite)
# =============================================================================
def make_cv_folds(
    y: np.ndarray,
    groups: np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> list[np.ndarray]:
    """
    Construit `n_splits` plis de validation croisee et renvoie les indices de TEST.

    Deux regimes :
    - `groups` fourni (p. ex. `traj_id` ou `user_id`) : on utilise
      `StratifiedGroupKFold`, qui place chaque groupe entierement dans un seul pli
      tout en equilibrant au mieux les proportions de classes. C'est le protocole
      correct pour des series temporelles GPS : aucun point d'une trajectoire de test
      ne peut servir de graine d'apprentissage.
    - `groups=None` : `StratifiedKFold` point-par-point. Ce protocole est
      *volontairement optimiste* et n'est conserve que comme temoin, afin de chiffrer
      la fuite introduite par l'ignorance de la structure en trajectoires.

    Returns
    -------
    folds : list[np.ndarray]
        `folds[k]` contient les indices (tries) des points de test du pli k.
        Les plis sont disjoints et leur union vaut {0, ..., n-1}.
    """
    y = np.asarray(y)
    n = len(y)
    X_dummy = np.zeros((n, 1))  # les splitters sklearn exigent un X, non utilise ici

    if groups is None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = [np.sort(test_idx) for _, test_idx in splitter.split(X_dummy, y)]
    else:
        groups = np.asarray(groups)
        n_groups = len(np.unique(groups))
        if n_groups < n_splits:
            raise ValueError(
                f"n_splits={n_splits} > nombre de groupes disponibles ({n_groups}). "
                "Reduire n_splits ou utiliser un groupement plus fin."
            )
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = [np.sort(test_idx) for _, test_idx in splitter.split(X_dummy, y, groups=groups)]

    # Verification explicite : partition exacte de l'ensemble des points.
    concat = np.sort(np.concatenate(folds))
    if not np.array_equal(concat, np.arange(n)):
        raise RuntimeError("Les plis generes ne forment pas une partition de {0,...,n-1}.")

    # Verification anti-fuite : aucun groupe ne doit apparaitre dans deux plis.
    if groups is not None:
        for k, test_idx in enumerate(folds):
            g_test = set(np.unique(groups[test_idx]).tolist())
            train_idx = np.setdiff1d(np.arange(n), test_idx, assume_unique=False)
            g_train = set(np.unique(groups[train_idx]).tolist())
            if g_test & g_train:
                raise RuntimeError(f"Fuite de groupe detectee dans le pli {k}: {g_test & g_train}")

    return folds


def describe_folds(
    y: np.ndarray,
    folds: Sequence[np.ndarray],
    groups: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """
    Audite la composition de chaque pli : taille, nombre de groupes, effectifs par classe.

    Sert a verifier a posteriori (et a archiver dans le JSON de resultats) que chaque
    pli de test contient bien toutes les classes, condition necessaire pour que la
    balanced accuracy et le macro-F1 soient interpretables.
    """
    y = np.asarray(y)
    classes = np.unique(y)
    n = len(y)
    rows: list[dict[str, Any]] = []
    for k, test_idx in enumerate(folds):
        train_idx = np.setdiff1d(np.arange(n), test_idx)
        row: dict[str, Any] = {
            "fold": k,
            "n_test": int(len(test_idx)),
            "n_train": int(len(train_idx)),
            "n_classes_in_test": int(len(np.unique(y[test_idx]))),
            "all_classes_in_test": bool(len(np.unique(y[test_idx])) == len(classes)),
            "all_classes_in_train": bool(len(np.unique(y[train_idx])) == len(classes)),
        }
        if groups is not None:
            groups = np.asarray(groups)
            row["n_groups_test"] = int(len(np.unique(groups[test_idx])))
            row["n_groups_train"] = int(len(np.unique(groups[train_idx])))
        for c in classes:
            row[f"n_test_class_{int(c)}"] = int(np.sum(y[test_idx] == c))
        rows.append(row)
    return rows


# =============================================================================
# 3. TIRAGE DE L'ENSEMBLE ANNOTE L A L'INTERIEUR D'UN PLI D'APPRENTISSAGE
# =============================================================================
def select_labeled_indices(
    y: np.ndarray,
    train_idx: np.ndarray,
    budget: int | None,
    groups: np.ndarray | None = None,
    sampling: Literal["points", "groups"] = "points",
    seed: int = 0,
) -> np.ndarray:
    """
    Choisit l'ensemble annote L a l'interieur du pli d'apprentissage.

    L'apprentissage semi-supervise n'a d'interet que lorsque l est petit : on ne
    labellise donc pas tout le pli d'apprentissage, mais seulement `budget` points.
    Les points d'apprentissage non retenus NE SONT PAS retires du graphe : ils y
    restent comme points non labellises (ils contribuent a la geometrie du manifold),
    simplement ils ne sont ni annotes ni scores. C'est le regime transductif realiste.

    Parameters
    ----------
    budget : int | None
        None -> tout le pli d'apprentissage est annote (regime « beaucoup de labels »).
        int  -> nombre total de points annotes, repartis aussi equitablement que
                possible entre les classes, avec au moins 1 graine par classe
                (condition de resolubilite du systeme harmonique pour chaque classe).
    sampling : {'points', 'groups'}
        'points' -> tirage point par point (protocole des Phases 1-2 du depot).
        'groups' -> tirage de groupes (trajectoires) entiers jusqu'a atteindre le
                    budget, protocole plus realiste quand l'annotation se fait par
                    trajectoire et plus difficile car les graines sont correlees.
    """
    y = np.asarray(y)
    train_idx = np.asarray(train_idx)
    classes = np.unique(y)
    n_classes = len(classes)

    # Cas trivial : tout le pli d'apprentissage est annote.
    if budget is None:
        return np.sort(train_idx)

    budget = int(budget)
    if budget < n_classes:
        raise ValueError(f"budget={budget} doit etre >= nombre de classes ({n_classes}).")
    if budget > len(train_idx):
        raise ValueError(f"budget={budget} > taille du pli d'apprentissage ({len(train_idx)}).")

    rng = np.random.default_rng(seed)

    # Repartition du budget entre les classes : parts egales, le reste distribue
    # aux premieres classes (identique a `sample_stratified_split` de src/datasets.py).
    base = budget // n_classes
    rem = budget % n_classes
    per_class = [base + (1 if c_i < rem else 0) for c_i in range(n_classes)]

    if sampling == "points":
        parts: list[np.ndarray] = []
        for c_i, c in enumerate(classes):
            pool = train_idx[y[train_idx] == c]
            if len(pool) < per_class[c_i]:
                raise ValueError(
                    f"Classe {c}: {len(pool)} points disponibles dans le pli "
                    f"d'apprentissage, {per_class[c_i]} demandes."
                )
            parts.append(rng.choice(pool, size=per_class[c_i], replace=False))
        return np.sort(np.concatenate(parts))

    if sampling == "groups":
        if groups is None:
            raise ValueError("sampling='groups' exige l'argument `groups`.")
        groups = np.asarray(groups)
        parts = []
        for c_i, c in enumerate(classes):
            pool = train_idx[y[train_idx] == c]
            g_ids = np.unique(groups[pool])
            order = rng.permutation(len(g_ids))
            taken: list[np.ndarray] = []
            collected = 0
            for g_pos in order:
                g_idx = pool[groups[pool] == g_ids[int(g_pos)]]
                remaining = per_class[c_i] - collected
                if remaining <= 0:
                    break
                if len(g_idx) <= remaining:
                    taken.append(g_idx)
                    collected += len(g_idx)
                else:
                    # Sous-echantillonnage a pas regulier pour couvrir toute la trajectoire.
                    sel = np.linspace(0, len(g_idx) - 1, remaining, dtype=int)
                    taken.append(g_idx[sel])
                    collected += remaining
                    break
            if collected == 0:
                raise ValueError(f"Classe {c}: aucune trajectoire annotable dans ce pli.")
            parts.append(np.concatenate(taken))
        return np.sort(np.concatenate(parts))

    raise ValueError(f"sampling='{sampling}' inconnu. Choisir 'points' ou 'groups'.")


# =============================================================================
# 4. METRIQUES
# =============================================================================
def fold_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: np.ndarray,
) -> dict[str, Any]:
    """
    Calcule les metriques d'un pli de test.

    - `acc`      : precision globale (optimiste si les classes sont desequilibrees).
    - `bal_acc`  : moyenne des rappels par classe ; critere de selection par defaut
                   car insensible au desequilibre (crucial pour le scenario
                   Geolife « natural imbalanced » ou 'car' ne pese que ~11 %).
    - `macro_f1` : moyenne non ponderee des F1 par classe.
    - `recall_c` : rappel de chaque classe, pour diagnostiquer quelle classe
                   s'effondre (typiquement la classe minoritaire avec la regle 'thresh').
    """
    labels = [int(c) for c in classes]
    out: dict[str, Any] = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
    }
    rec = recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    for c_i, c in enumerate(labels):
        out[f"recall_c{c}"] = float(rec[c_i])
    return out


# =============================================================================
# 5. EVALUATION D'UN PLI : UN SOLVE HARMONIQUE, DEUX REGLES DE DECISION
# =============================================================================
def evaluate_harmonic_fold(
    W: np.ndarray,
    y: np.ndarray,
    L_idx: np.ndarray,
    score_idx: np.ndarray,
    classes: np.ndarray,
    solver: HarmonicSolver,
    compute_cond: bool = False,
    return_confusion: bool = False,
) -> dict[str, Any]:
    """
    Resout le systeme harmonique pour un ensemble annote L donne et evalue sur `score_idx`.

    Points importants du protocole transductif :
    - L'ensemble non labellise U est le complementaire de L sur TOUT le jeu de donnees :
      il contient les points de test (labels masques) mais aussi les points
      d'apprentissage non retenus par le budget. C'est voulu : ces points apportent de
      l'information geometrique sans apporter de label.
    - La matrice de poids W est passee en argument et non reconstruite ici, car elle ne
      depend que de (X, sigma, k) : on la calcule une seule fois par configuration et on
      la reutilise sur tous les plis, ce qui divise le cout total par le nombre de plis.
    - La normalisation CMN estime les priors sur y[L] et les masses de classe sur
      l'ensemble de U ; aucun label de test n'intervient. Le scoring, lui, est restreint
      a `score_idx`.
    """
    y = np.asarray(y)
    n = len(y)
    n_classes = len(classes)

    # U = complementaire de L (indices tries, indispensable pour le searchsorted ci-dessous).
    is_labeled = np.zeros(n, dtype=bool)
    is_labeled[L_idx] = True
    U_idx = np.flatnonzero(~is_labeled)

    # Garde-fou : les points scores doivent etre non labellises (sinon on evaluerait
    # le modele sur ses propres graines, ce qui est une fuite directe).
    if np.any(is_labeled[score_idx]):
        raise RuntimeError("score_idx contient des points annotes : fuite de labels.")

    # Conditions au bord : F_L = one-hot des labels connus.
    y_L = y[L_idx]
    F_L = np.zeros((len(L_idx), n_classes), dtype=np.float64)
    for c_i, c in enumerate(classes):
        F_L[y_L == c, c_i] = 1.0

    t0 = time.perf_counter()
    F_U = solver.solve_harmonic(W, L_idx, U_idx, F_L, compute_cond=compute_cond)
    solve_time = time.perf_counter() - t0

    # Les deux regles de decision sont deduites du MEME F_U : la seconde est gratuite.
    pred_U = {
        "thresh": solver.predict_thresh(F_U, classes=classes),
        "cmn": solver.predict_cmn(F_U, y_L, classes=classes),
    }

    # Position des points scores a l'interieur de U (U_idx est trie, donc searchsorted
    # donne directement la correspondance ligne de F_U <-> indice global).
    pos = np.searchsorted(U_idx, score_idx)
    if not np.array_equal(U_idx[pos], score_idx):
        raise RuntimeError("score_idx n'est pas un sous-ensemble de U_idx.")

    y_score = y[score_idx]
    result: dict[str, Any] = {
        "n_labeled": int(len(L_idx)),
        "n_unlabeled_in_graph": int(len(U_idx)),
        "n_scored": int(len(score_idx)),
        "solve_time_s": float(solve_time),
        # Diagnostics de topologie remplis par `solve_harmonic` (utiles pour les
        # graphes k-NN tres creux, ou des composantes peuvent se retrouver sans graine).
        "n_components": int(solver.n_components_ or 0),
        "n_seedless_components": int(solver.n_seedless_components_ or 0),
        "n_isolated_unlabeled": int(solver.n_isolated_unlabeled_ or 0),
        "cond_number": float(solver.cond_number_) if solver.cond_number_ is not None else np.nan,
        # Verification de la Proposition 2 du papier : les lignes de F_U somment a 1.
        "mass_row_sum_err": float(
            np.max(np.abs(F_U.sum(axis=1) - 1.0)) if len(F_U) else 0.0
        ),
    }
    for rule in DECISION_RULES:
        m = fold_metrics(y_score, pred_U[rule][pos], classes)
        for key, val in m.items():
            result[f"{rule}_{key}"] = val
        if return_confusion:
            result[f"{rule}_confusion"] = confusion_matrix(
                y_score, pred_U[rule][pos], labels=[int(c) for c in classes]
            ).tolist()
    return result


def one_nn_fold(
    X: np.ndarray,
    y: np.ndarray,
    L_idx: np.ndarray,
    score_idx: np.ndarray,
    classes: np.ndarray,
) -> dict[str, Any]:
    """
    Reference supervisee 1-NN entrainee uniquement sur L et evaluee sur `score_idx`.

    C'est la baseline utilisee dans le papier et dans la Phase 2 du depot : elle ne voit
    que les l points annotes et ignore completement les points non labellises. L'ecart
    entre le modele harmonique et cette baseline mesure l'apport reel de la
    semi-supervision pour un meme budget d'annotation.
    """
    clf = KNeighborsClassifier(n_neighbors=1)
    clf.fit(X[L_idx], y[L_idx])
    y_pred = clf.predict(X[score_idx])
    return fold_metrics(y[score_idx], y_pred, classes)


# =============================================================================
# 6. VALIDATION CROISEE IMBRIQUEE (coeur du module)
# =============================================================================
def nested_cross_validate(
    X: np.ndarray,
    y: np.ndarray,
    graph_grid: Sequence[GraphConfig],
    groups: np.ndarray | None = None,
    budgets: Sequence[int | None] = (10, 50, None),
    n_label_draws: int = 2,
    n_outer: int = 5,
    n_inner: int = 3,
    criterion: str = "bal_acc",
    label_sampling: Literal["points", "groups"] = "points",
    solver_type: Literal["cholesky", "lu", "solve"] = "cholesky",
    d_med: float | None = None,
    seed: int = 42,
    dataset_name: str = "dataset",
    group_name: str = "trajectory",
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Validation croisee imbriquee complete du modele harmonique.

    Schema d'imbrication
    --------------------
        Boucle externe k = 1..n_outer   (plis a groupes disjoints)
            |- pli de test externe  -> JAMAIS utilise pour choisir quoi que ce soit
            |- pli d'apprentissage  -> redecoupe en n_inner plis internes
                 |- pour chaque configuration (sigma, k, regle) : score interne moyen
                 |- la configuration gagnante est figee
            |- evaluation unique de la configuration gagnante sur le pli externe

    L'estimation renvoyee (moyenne des scores externes) est non biaisee vis-a-vis de la
    selection d'hyperparametres, contrairement a un simple balayage de grille evalue sur
    le test.

    Points de conception importants
    -------------------------------
    1. ORDRE DES BOUCLES. La boucle sur les configurations est la plus EXTERNE dans
       l'implementation (pas dans la logique) : la matrice W ne depend que de
       (X, sigma, k), donc on la construit une seule fois par configuration et on la
       reutilise sur tous les plis, budgets et tirages. Cout total :
       |grille| constructions de graphe au lieu de |grille| x n_plis.
    2. COMPARAISON APPARIEE. Les ensembles annotes L sont tires UNE FOIS AVANT la boucle
       sur les configurations et memorises. Toutes les configurations sont donc
       comparees sur exactement les memes ensembles annotes : la variance du tirage
       d'annotation ne pollue pas la comparaison entre hyperparametres.
    3. BUDGETS. `budgets` liste les tailles l de l'ensemble annote. `None` signifie
       « tout le pli d'apprentissage est annote ». Les budgets finis sont repetes
       `n_label_draws` fois (tirages differents) ; `None` n'est evalue qu'une fois
       puisqu'il n'y a pas d'alea de tirage.
    4. REGLE DE DECISION. 'thresh' et 'cmn' sont traitees comme un hyperparametre
       supplementaire, selectionne par la boucle interne au meme titre que sigma et k.

    Returns
    -------
    dict avec les cles :
        'inner_records'     : liste de dicts, un par (config, pli externe, budget, tirage, pli interne).
        'outer_records'     : liste de dicts, un par (config, pli externe, budget, tirage).
        'selection_records' : un dict par (pli externe, budget, tirage) : config retenue,
                              score interne, score externe, oracle, baseline 1-NN.
        'summary_records'   : agregation par budget (moyenne +/- ecart-type sur plis et tirages).
        'fold_audit'        : composition des plis externes et internes.
        'meta'              : parametres, d_med, temps de calcul, nombre de solves.
    """
    t_start = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    n = len(y)
    classes = np.unique(y)
    graph_grid = list(graph_grid)

    if criterion not in METRIC_KEYS:
        raise ValueError(f"criterion='{criterion}' inconnu. Choisir parmi {METRIC_KEYS}.")

    # d_med ne depend que de X : aucune information de label n'intervient dans sigma.
    if d_med is None:
        from src.datasets import compute_median_distance

        d_med = compute_median_distance(X, max_samples=n, seed=seed)
    d_med = float(d_med)

    # -------------------------------------------------------------------------
    # (a) Plis externes, puis plis internes a l'interieur de chaque pli d'apprentissage
    # -------------------------------------------------------------------------
    outer_folds = make_cv_folds(y, groups=groups, n_splits=n_outer, seed=seed)
    all_idx = np.arange(n)
    outer_train: list[np.ndarray] = [np.setdiff1d(all_idx, te) for te in outer_folds]

    inner_folds: list[list[np.ndarray]] = []  # inner_folds[k][j] = indices GLOBAUX de test interne
    for k in range(n_outer):
        tr = outer_train[k]
        g_loc = None if groups is None else np.asarray(groups)[tr]
        # Les plis internes sont calcules dans l'espace local du pli d'apprentissage,
        # puis re-exprimes en indices globaux.
        loc_folds = make_cv_folds(y[tr], groups=g_loc, n_splits=n_inner, seed=seed + 1000 + k)
        inner_folds.append([np.sort(tr[lf]) for lf in loc_folds])

    # -------------------------------------------------------------------------
    # (b) Tirage prealable et memorisation de TOUS les ensembles annotes
    #     (comparaison appariee entre configurations, cf. point 2 ci-dessus)
    # -------------------------------------------------------------------------
    budget_draws: list[tuple[int | None, int]] = []
    for b in budgets:
        n_draws = 1 if b is None else max(1, int(n_label_draws))
        for d in range(n_draws):
            budget_draws.append((b, d))

    outer_L: dict[tuple[int, int | None, int], np.ndarray] = {}
    inner_L: dict[tuple[int, int, int | None, int], np.ndarray] = {}
    for k in range(n_outer):
        for (b, d) in budget_draws:
            # Graine derivee de facon deterministe de (seed, k, budget, tirage).
            s_out = seed + 7_000_000 + 1013 * k + 97 * (0 if b is None else int(b)) + d
            outer_L[(k, b, d)] = select_labeled_indices(
                y, outer_train[k], budget=b, groups=groups, sampling=label_sampling, seed=s_out
            )
            for j in range(n_inner):
                inner_tr = np.setdiff1d(outer_train[k], inner_folds[k][j])
                s_in = s_out + 31 * (j + 1)
                inner_L[(k, j, b, d)] = select_labeled_indices(
                    y, inner_tr, budget=b, groups=groups, sampling=label_sampling, seed=s_in
                )

    # -------------------------------------------------------------------------
    # (c) Baseline supervisee 1-NN sur exactement les memes (pli, budget, tirage)
    # -------------------------------------------------------------------------
    baseline_records: list[dict[str, Any]] = []
    for k in range(n_outer):
        for (b, d) in budget_draws:
            L = outer_L[(k, b, d)]
            m = one_nn_fold(X, y, L, outer_folds[k], classes)
            baseline_records.append(
                {
                    "dataset": dataset_name,
                    "protocol": group_name,
                    "model": "1nn",
                    "outer_fold": k,
                    "budget": -1 if b is None else int(b),
                    "draw": d,
                    "n_labeled": int(len(L)),
                    **m,
                }
            )

    # -------------------------------------------------------------------------
    # (d) Boucle principale : une construction de graphe par configuration,
    #     puis tous les solves (internes + externes) qui la reutilisent
    # -------------------------------------------------------------------------
    inner_records: list[dict[str, Any]] = []
    outer_records: list[dict[str, Any]] = []
    n_solves = 0

    for cfg_i, cfg in enumerate(graph_grid):
        sigma = cfg.sigma_factor * d_med
        solver = HarmonicSolver(
            sigma=sigma,
            k_neighbors=cfg.k_neighbors,
            knn_symmetrization=cfg.knn_symmetrization,
            solver_type=solver_type,
        )
        t_build = time.perf_counter()
        W = solver.build_weight_matrix(X)
        build_time = time.perf_counter() - t_build

        # Diagnostic de graphe independant des plis : un degre minimal nul signifie
        # un point isole, donc un Laplacien singulier sur la composante concernee.
        degrees = W.sum(axis=1)
        deg_min, deg_med = float(degrees.min()), float(np.median(degrees))

        if verbose:
            print(
                f"  [{cfg_i + 1:2d}/{len(graph_grid)}] {cfg.label:<18s} "
                f"sigma={sigma:7.4f}  build={build_time:5.2f}s  "
                f"deg_min={deg_min:.2e} deg_med={deg_med:8.2f}",
                flush=True,
            )

        common = {
            "dataset": dataset_name,
            "protocol": group_name,
            "config": cfg.label,
            "sigma_factor": cfg.sigma_factor,
            "sigma": float(sigma),
            "graph": cfg.graph_label,
            "k_neighbors": -1 if cfg.k_neighbors is None else int(cfg.k_neighbors),
            "deg_min": deg_min,
            "deg_median": deg_med,
        }

        for k in range(n_outer):
            for (b, d) in budget_draws:
                # --- boucle interne : sert UNIQUEMENT a selectionner la configuration
                for j in range(n_inner):
                    res = evaluate_harmonic_fold(
                        W, y, inner_L[(k, j, b, d)], inner_folds[k][j], classes, solver
                    )
                    n_solves += 1
                    inner_records.append(
                        {
                            **common,
                            "outer_fold": k,
                            "inner_fold": j,
                            "budget": -1 if b is None else int(b),
                            "draw": d,
                            **res,
                        }
                    )
                # --- evaluation externe : conservee pour TOUTES les configurations afin
                #     de pouvoir calculer aussi la borne oracle, mais une seule sera
                #     retenue par la selection interne.
                res_out = evaluate_harmonic_fold(
                    W, y, outer_L[(k, b, d)], outer_folds[k], classes, solver
                )
                n_solves += 1
                outer_records.append(
                    {
                        **common,
                        "outer_fold": k,
                        "budget": -1 if b is None else int(b),
                        "draw": d,
                        **res_out,
                    }
                )

    # -------------------------------------------------------------------------
    # (e) Selection et agregation (pure comptabilite, aucun calcul numerique lourd)
    # -------------------------------------------------------------------------
    selection_records = _select_and_pair(
        inner_records, outer_records, baseline_records, graph_grid,
        n_outer=n_outer, budget_draws=budget_draws, criterion=criterion,
        dataset_name=dataset_name, group_name=group_name,
    )
    summary_records = _summarize_selection(
        selection_records, criterion=criterion, dataset_name=dataset_name, group_name=group_name
    )

    fold_audit = {
        "outer": describe_folds(y, outer_folds, groups),
        "inner": {
            str(k): describe_folds(y, inner_folds[k], groups) for k in range(n_outer)
        },
    }

    meta = {
        "dataset": dataset_name,
        "protocol": group_name,
        "n_samples": int(n),
        "n_features": int(X.shape[1]),
        "classes": [int(c) for c in classes],
        "class_counts": {int(c): int(np.sum(y == c)) for c in classes},
        "n_groups": None if groups is None else int(len(np.unique(groups))),
        "d_med": d_med,
        "n_outer": n_outer,
        "n_inner": n_inner,
        "budgets": ["all" if b is None else int(b) for b in budgets],
        "n_label_draws": int(n_label_draws),
        "label_sampling": label_sampling,
        "criterion": criterion,
        "seed": int(seed),
        "grid_size": len(graph_grid),
        "grid": [cfg.label for cfg in graph_grid],
        "n_harmonic_solves": int(n_solves),
        "elapsed_sec": float(time.perf_counter() - t_start),
    }

    return {
        "inner_records": inner_records,
        "outer_records": outer_records,
        "selection_records": selection_records,
        "summary_records": summary_records,
        "baseline_records": baseline_records,
        "fold_audit": fold_audit,
        "meta": meta,
    }


def _select_and_pair(
    inner_records: list[dict[str, Any]],
    outer_records: list[dict[str, Any]],
    baseline_records: list[dict[str, Any]],
    graph_grid: Sequence[GraphConfig],
    n_outer: int,
    budget_draws: list[tuple[int | None, int]],
    criterion: str,
    dataset_name: str,
    group_name: str,
) -> list[dict[str, Any]]:
    """
    Choisit, pour chaque (pli externe, budget, tirage), la configuration qui maximise le
    score interne moyen, puis lit le score externe correspondant.

    Produit aussi deux quantites de controle indispensables a l'interpretation :
    - `oracle_*`  : meilleur score externe atteignable sur ce pli, toutes configurations
                    confondues. L'ecart oracle - selectionne mesure l'optimisme qu'on
                    aurait eu en choisissant les hyperparametres sur le test.
    - `*_best_cmn` / `*_best_thresh` : selection restreinte a une seule regle de decision,
                    pour comparer 'thresh' et 'cmn' a armes egales.
    """
    # Index : (cfg, k, budget, draw) -> moyenne interne par regle
    inner_sum: dict[tuple[str, int, int, int, str], list[float]] = {}
    for r in inner_records:
        for rule in DECISION_RULES:
            key = (r["config"], r["outer_fold"], r["budget"], r["draw"], rule)
            inner_sum.setdefault(key, []).append(float(r[f"{rule}_{criterion}"]))

    outer_idx: dict[tuple[str, int, int, int], dict[str, Any]] = {
        (r["config"], r["outer_fold"], r["budget"], r["draw"]): r for r in outer_records
    }
    base_idx: dict[tuple[int, int, int], dict[str, Any]] = {
        (r["outer_fold"], r["budget"], r["draw"]): r for r in baseline_records
    }

    rows: list[dict[str, Any]] = []
    for k in range(n_outer):
        for (b, d) in budget_draws:
            b_key = -1 if b is None else int(b)

            # Score interne moyen de chaque candidat (config x regle).
            cands: list[tuple[float, str, str]] = []
            for cfg in graph_grid:
                for rule in DECISION_RULES:
                    vals = inner_sum.get((cfg.label, k, b_key, d, rule))
                    if vals:
                        cands.append((float(np.mean(vals)), cfg.label, rule))
            if not cands:
                continue

            # Tri deterministe : score decroissant, puis etiquettes croissantes pour
            # briser les egalites de facon reproductible.
            cands.sort(key=lambda t: (-t[0], t[1], t[2]))
            best_inner, best_cfg, best_rule = cands[0]

            out_r = outer_idx[(best_cfg, k, b_key, d)]
            row: dict[str, Any] = {
                "dataset": dataset_name,
                "protocol": group_name,
                "outer_fold": k,
                "budget": b_key,
                "draw": d,
                "n_labeled": out_r["n_labeled"],
                "n_scored": out_r["n_scored"],
                "selected_config": best_cfg,
                "selected_sigma_factor": out_r["sigma_factor"],
                "selected_sigma": out_r["sigma"],
                "selected_graph": out_r["graph"],
                "selected_k": out_r["k_neighbors"],
                "selected_rule": best_rule,
                f"inner_{criterion}": best_inner,
            }
            for mk in METRIC_KEYS:
                row[f"outer_{mk}"] = float(out_r[f"{best_rule}_{mk}"])

            # Selection restreinte a chaque regle de decision.
            for rule in DECISION_RULES:
                sub = [c for c in cands if c[2] == rule]
                if sub:
                    bi, bc, _ = sub[0]
                    o = outer_idx[(bc, k, b_key, d)]
                    row[f"best_{rule}_config"] = bc
                    row[f"inner_{criterion}_{rule}"] = bi
                    for mk in METRIC_KEYS:
                        row[f"outer_{mk}_{rule}"] = float(o[f"{rule}_{mk}"])

            # Borne oracle : maximum du score EXTERNE sur toute la grille x regles.
            oracle_best = -np.inf
            oracle_cfg, oracle_rule = "", ""
            for cfg in graph_grid:
                o = outer_idx.get((cfg.label, k, b_key, d))
                if o is None:
                    continue
                for rule in DECISION_RULES:
                    v = float(o[f"{rule}_{criterion}"])
                    if v > oracle_best:
                        oracle_best, oracle_cfg, oracle_rule = v, cfg.label, rule
            row[f"oracle_{criterion}"] = oracle_best
            row["oracle_config"] = oracle_cfg
            row["oracle_rule"] = oracle_rule
            row[f"selection_gap_{criterion}"] = oracle_best - row[f"outer_{criterion}"]

            # Baseline 1-NN sur le meme pli et le meme ensemble annote.
            base = base_idx.get((k, b_key, d))
            if base is not None:
                for mk in METRIC_KEYS:
                    row[f"onenn_{mk}"] = float(base[mk])
                row[f"delta_vs_1nn_{criterion}"] = row[f"outer_{criterion}"] - float(base[criterion])

            rows.append(row)
    return rows


def _summarize_selection(
    selection_records: list[dict[str, Any]],
    criterion: str,
    dataset_name: str,
    group_name: str,
) -> list[dict[str, Any]]:
    """
    Agrege les resultats par budget : moyenne et ecart-type sur (plis externes x tirages).

    L'ecart-type rapporte ici melange deux sources de variabilite (le pli externe et le
    tirage de l'ensemble annote) : c'est volontaire, car c'est bien la variabilite totale
    que l'on subit en pratique quand on redeploie la methode sur un nouveau decoupage.
    """
    budgets = sorted({r["budget"] for r in selection_records})
    rows: list[dict[str, Any]] = []
    for b in budgets:
        sub = [r for r in selection_records if r["budget"] == b]
        if not sub:
            continue
        row: dict[str, Any] = {
            "dataset": dataset_name,
            "protocol": group_name,
            "budget": b,
            "n_estimates": len(sub),
            "n_labeled_mean": float(np.mean([r["n_labeled"] for r in sub])),
            "n_scored_mean": float(np.mean([r["n_scored"] for r in sub])),
        }

        def agg(key: str, name: str) -> None:
            vals = [float(r[key]) for r in sub if key in r and np.isfinite(float(r[key]))]
            if vals:
                row[f"{name}_mean"] = float(np.mean(vals))
                row[f"{name}_std"] = float(np.std(vals))

        for mk in METRIC_KEYS:
            agg(f"outer_{mk}", f"nested_{mk}")
        for rule in DECISION_RULES:
            agg(f"outer_{criterion}_{rule}", f"nested_{criterion}_{rule}")
        agg(f"oracle_{criterion}", f"oracle_{criterion}")
        agg(f"selection_gap_{criterion}", f"selection_gap_{criterion}")
        for mk in METRIC_KEYS:
            agg(f"onenn_{mk}", f"onenn_{mk}")

        # Configuration et regle les plus souvent retenues (mode empirique).
        cfgs = [r["selected_config"] for r in sub]
        rules = [r["selected_rule"] for r in sub]
        row["modal_config"] = max(set(cfgs), key=cfgs.count)
        row["modal_config_freq"] = cfgs.count(row["modal_config"]) / len(cfgs)
        row["modal_rule"] = max(set(rules), key=rules.count)
        row["modal_rule_freq"] = rules.count(row["modal_rule"]) / len(rules)
        row["sigma_factor_median"] = float(np.median([r["selected_sigma_factor"] for r in sub]))
        rows.append(row)
    return rows


# =============================================================================
# 7. CV SIMPLE A HYPERPARAMETRES FIXES (comparaison de protocoles)
# =============================================================================
def cross_validate_fixed(
    X: np.ndarray,
    y: np.ndarray,
    config: GraphConfig,
    rule: str,
    groups: np.ndarray | None = None,
    budgets: Sequence[int | None] = (10, 50, None),
    n_label_draws: int = 2,
    n_splits: int = 5,
    label_sampling: Literal["points", "groups"] = "points",
    solver_type: Literal["cholesky", "lu", "solve"] = "cholesky",
    d_med: float | None = None,
    seed: int = 42,
    dataset_name: str = "dataset",
    group_name: str = "trajectory",
    with_1nn: bool = True,
) -> list[dict[str, Any]]:
    """
    Validation croisee simple (non imbriquee) a hyperparametres FIXES.

    Utilite : comparer plusieurs *protocoles de decoupage* (trajectoires disjointes,
    utilisateurs disjoints, decoupage point-par-point) toutes choses egales par ailleurs.
    En figeant le modele et le budget d'annotation, l'ecart de score entre protocoles
    isole exactement l'effet du decoupage, c'est-a-dire l'ampleur de la fuite
    d'information qu'introduit un decoupage qui ignore la structure des donnees.
    Cette fonction ne doit PAS servir a choisir des hyperparametres (elle n'a pas de
    boucle interne) : utiliser `nested_cross_validate` pour cela.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    n = len(y)
    classes = np.unique(y)

    if d_med is None:
        from src.datasets import compute_median_distance

        d_med = compute_median_distance(X, max_samples=n, seed=seed)
    d_med = float(d_med)

    sigma = config.sigma_factor * d_med
    solver = HarmonicSolver(
        sigma=sigma,
        k_neighbors=config.k_neighbors,
        knn_symmetrization=config.knn_symmetrization,
        solver_type=solver_type,
    )
    W = solver.build_weight_matrix(X)

    folds = make_cv_folds(y, groups=groups, n_splits=n_splits, seed=seed)
    all_idx = np.arange(n)
    rows: list[dict[str, Any]] = []

    for k, test_idx in enumerate(folds):
        train_idx = np.setdiff1d(all_idx, test_idx)
        for b in budgets:
            n_draws = 1 if b is None else max(1, int(n_label_draws))
            for d in range(n_draws):
                s = seed + 7_000_000 + 1013 * k + 97 * (0 if b is None else int(b)) + d
                L = select_labeled_indices(
                    y, train_idx, budget=b, groups=groups, sampling=label_sampling, seed=s
                )
                res = evaluate_harmonic_fold(W, y, L, test_idx, classes, solver)
                row: dict[str, Any] = {
                    "dataset": dataset_name,
                    "protocol": group_name,
                    "config": config.label,
                    "rule": rule,
                    "sigma_factor": config.sigma_factor,
                    "sigma": float(sigma),
                    "graph": config.graph_label,
                    "fold": k,
                    "budget": -1 if b is None else int(b),
                    "draw": d,
                    "n_labeled": res["n_labeled"],
                    "n_scored": res["n_scored"],
                }
                for mk in METRIC_KEYS:
                    row[mk] = float(res[f"{rule}_{mk}"])
                for c in classes:
                    row[f"recall_c{int(c)}"] = float(res[f"{rule}_recall_c{int(c)}"])
                if with_1nn:
                    m1 = one_nn_fold(X, y, L, test_idx, classes)
                    for mk in METRIC_KEYS:
                        row[f"onenn_{mk}"] = float(m1[mk])
                rows.append(row)
    return rows
