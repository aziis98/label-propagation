"""
Mesure et prevention du surapprentissage du modele harmonique semi-supervise.

CE QUE FAIT CE MODULE (paragraphe introductif)
----------------------------------------------
Ce module fournit les instruments permettant de *quantifier* le surapprentissage du
modele de minimisation d'energie harmonique (Zhu, Ghahramani & Lafferty, ICML 2003), puis
les regles permettant de le *prevenir*. La difficulte propre a ce modele est que les
outils habituels ne s'appliquent pas : la fonction harmonique satisfait la condition au
bord F(x_i) = one_hot(y_i) pour tout point annote, donc **l'erreur d'apprentissage est
identiquement nulle, quels que soient les hyperparametres**. Tracer « erreur
d'apprentissage contre erreur de test » ne montrerait rien : la premiere courbe est plate
a zero. Le surapprentissage se manifeste ailleurs, et ce module l'attrape par cinq
instruments complementaires. (1) La **capacite effective du graphe** : la solution
harmonique est lineaire en les labels, F_U = S F_L avec S = Delta_UU^{-1} W_UL et des
lignes de somme 1 ; le nombre effectif de graines qui influencent un point donne,
mesure par le rapport de participation 1 / somme_j s_ij^2, passe de l (toutes les graines
contribuent, modele tres lisse, biais eleve) a 1 (une seule graine decide, le modele
degenere en plus proche voisin, variance elevee). C'est la mesure de capacite la plus
directe, et elle se calcule sans aucun label de test. (2) L'**energie de Dirichlet
normalisee** de la solution, qui mesure a quel point la solution varie d'une arete a
l'autre : une solution en pics autour des graines a une energie normalisee elevee.
(3) La **calibration** : un modele qui surapprend devient sur-confiant, et l'ecart entre
confiance moyenne et precision reelle (Expected Calibration Error) le quantifie. (4) La
**stabilite** : en rejouant le meme protocole avec d'autres tirages de l'ensemble annote,
le taux de desaccord des predictions sur les memes points mesure la variance du modele.
(5) La **sensibilite au bruit d'etiquettes** : on corrompt une fraction croissante des
graines et on mesure la pente de la degradation. Attention au sens de lecture, que la
mesure contredit : sur ces donnees c'est le graphe le plus lisse qui s'effondre le plus
(-0.182 a c=0.50 contre -0.051 a c=0.12), parce qu'une graine fausse y est lue par tous
les points et deplace les masses de classe dont depend la regle CMN, alors qu'a petite
echelle son influence reste confinee a sa composante. Cette pente mesure donc la portee
d'une erreur d'annotation, et non la capacite. A cote de ces cinq instruments sur le modele lui-meme, le module quantifie aussi
le surapprentissage de la **procedure** : l'optimisme de selection croit comme l'esperance
du maximum de m estimateurs bruites, et la fonction dediee trace cette croissance en
fonction de la taille de la grille. Du cote prevention, le module fournit la regle du
**1-ecart-type** (retenir le modele le plus lisse dont le score reste a moins d'un
ecart-type du meilleur), la separation **par groupes** des graines en ensemble
d'ajustement et ensemble de validation (indispensable ici, car des graines issues de la
meme trajectoire GPS ne constituent pas une validation independante), et les elements
necessaires pour arreter l'apprentissage de sigma sur un critere tenu a l'ecart plutot
que sur la convergence de l'objectif d'entropie.

ORGANISATION DU FICHIER
-----------------------
1. `interpolation_residual`      : verifie que l'erreur d'apprentissage est nulle par construction.
2. `dirichlet_energy`            : energie de la solution, brute et normalisee.
3. `influence_statistics`        : capacite effective (nombre de graines influentes, influence maximale).
4. `confidence_metrics`          : confiance, precision, ECE, entropie des predictions.
5. `prediction_disagreement`     : stabilite des predictions entre tirages.
6. `corrupt_seed_labels`         : bruitage controle des etiquettes de graines.
7. `selection_optimism_curve`    : optimisme de selection en fonction de la taille de la grille.
8. `simplicity_key`              : ordre de simplicite (lissage) d'une configuration.
9. `one_standard_error_rule`     : selection du modele le plus lisse a moins d'un ecart-type du meilleur.
10. `split_seeds_by_group`       : separation des graines en ajustement / validation, par groupes disjoints.

Reference : X. Zhu, Z. Ghahramani, J. Lafferty, ICML 2003 (voir `docs/PAPER.pdf`).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import scipy.linalg
from sklearn.metrics import accuracy_score


# =============================================================================
# 1. L'ERREUR D'APPRENTISSAGE EST NULLE PAR CONSTRUCTION
# =============================================================================
def interpolation_residual(
    F: np.ndarray,
    L_idx: np.ndarray,
    y_L: np.ndarray,
    classes: np.ndarray,
) -> dict[str, float]:
    """
    Mesure l'ecart entre la solution harmonique sur L et les etiquettes imposees.

    La condition au bord du probleme variationnel impose F(x_i, :) = one_hot(y_i) pour
    tout i dans L : cette fonction doit donc renvoyer un residu nul a la precision
    machine, et une precision d'apprentissage de 1.0, **pour toute valeur des
    hyperparametres**. C'est la raison pour laquelle le diagnostic classique
    « erreur d'apprentissage contre erreur de test » est inutilisable ici, et pourquoi
    les instruments qui suivent sont necessaires.
    """
    F_L = np.asarray(F)[np.asarray(L_idx)]
    target = np.zeros_like(F_L)
    for c_i, c in enumerate(classes):
        target[y_L == c, c_i] = 1.0
    residual = float(np.max(np.abs(F_L - target))) if len(F_L) else 0.0
    train_pred = np.asarray(classes)[np.argmax(F_L, axis=1)] if len(F_L) else np.empty(0)
    return {
        "max_interpolation_residual": residual,
        "train_accuracy": float(accuracy_score(y_L, train_pred)) if len(F_L) else 1.0,
        "n_labeled": int(len(F_L)),
    }


# =============================================================================
# 2. ENERGIE DE DIRICHLET : A QUEL POINT LA SOLUTION EST-ELLE ACCIDENTEE ?
# =============================================================================
def dirichlet_energy(W: np.ndarray, F: np.ndarray) -> dict[str, float]:
    """
    Calcule l'energie de Dirichlet E(F) = (1/2) somme_{i,j} w_ij ||F_i - F_j||^2.

    L'energie brute n'est pas comparable d'une valeur de sigma a l'autre, puisque les
    poids w_ij changent d'echelle avec sigma. On renvoie donc aussi l'**energie
    normalisee** E / (somme des poids), qui s'interprete comme l'ecart quadratique moyen
    de la solution le long d'une arete, pondere par le poids de cette arete. Une solution
    lisse a une energie normalisee faible ; une solution qui forme des pics autour de
    chaque graine, signature d'un modele a forte capacite, a une energie normalisee
    elevee. La valeur est bornee par 2 (deux classes exactement opposees sur une arete).
    """
    W = np.asarray(W, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    # E = trace(F^T Delta F) avec Delta = D - W, calcule sans former Delta :
    #   trace(F^T D F) = somme_i d_i ||F_i||^2 ;  trace(F^T W F) = somme_ij w_ij <F_i, F_j>
    d = W.sum(axis=1)
    quad_d = float(np.sum(d * np.sum(F * F, axis=1)))
    quad_w = float(np.sum(F * (W @ F)))
    energy = quad_d - quad_w  # = (1/2) somme_ij w_ij ||F_i - F_j||^2
    total_weight = float(W.sum())
    return {
        "dirichlet_energy": energy,
        "dirichlet_energy_normalized": energy / total_weight if total_weight > 0 else np.nan,
        "total_edge_weight": total_weight,
    }


# =============================================================================
# 3. CAPACITE EFFECTIVE : COMBIEN DE GRAINES DECIDENT REELLEMENT ?
# =============================================================================
def influence_statistics(
    W: np.ndarray,
    L_idx: np.ndarray,
    U_idx: np.ndarray,
    epsilon_reg: float = 1e-10,
    max_seeds: int = 400,
) -> dict[str, float]:
    """
    Calcule la matrice d'influence S = Delta_UU^{-1} W_UL et en resume la concentration.

    La solution harmonique est lineaire en les etiquettes : F_U = S F_L, et les lignes de
    S somment a 1 lorsque chaque composante connexe contient une graine. La ligne i est
    donc une distribution de probabilite sur les graines : elle dit quelle graine decide
    du sort du point i. Deux resumes en decoulent.

    - `effective_seeds` : le rapport de participation
      (somme_j s_ij)^2 / somme_j s_ij^2 = 1 / somme_j s_ij^2 pour une ligne normalisee.
      Il vaut l lorsque toutes les graines pesent egalement (modele maximalement lisse,
      biais eleve) et 1 lorsqu'une seule graine decide (le modele degenere en plus proche
      voisin : capacite maximale, variance maximale). C'est **la** mesure de capacite de
      ce modele, et elle ne consomme aucun label de test.
    - `single_seed_dominated_frac` : proportion de points non annotes dont une graine
      unique capte plus de la moitie de l'influence.

    Le calcul demande l resolutions supplementaires (une par graine) partageant la meme
    factorisation de Cholesky ; il est donc plafonne a `max_seeds` graines pour rester
    bon marche aux grands budgets d'annotation.
    """
    L_idx = np.asarray(L_idx)
    U_idx = np.asarray(U_idx)
    u, l = len(U_idx), len(L_idx)
    if u == 0 or l == 0:
        return {"effective_seeds_median": np.nan, "effective_seeds_p10": np.nan,
                "effective_seeds_frac": np.nan, "max_influence_median": np.nan,
                "single_seed_dominated_frac": np.nan, "n_seeds_used": 0}

    # Au-dela de max_seeds, on echantillonne un sous-ensemble de graines : les statistiques
    # sont alors relatives a ce sous-ensemble (le rapport `effective_seeds_frac` reste
    # interpretable car il est rapporte au nombre de graines effectivement utilisees).
    if l > max_seeds:
        step = int(np.ceil(l / max_seeds))
        L_used = L_idx[::step]
    else:
        L_used = L_idx
    l_used = len(L_used)

    d = W.sum(axis=1)
    A = -W[np.ix_(U_idx, U_idx)]
    A.flat[:: u + 1] += d[U_idx] + epsilon_reg
    B = W[np.ix_(U_idx, L_used)]

    try:
        c, lower = scipy.linalg.cho_factor(A, lower=True, check_finite=False)
        S = scipy.linalg.cho_solve((c, lower), B, check_finite=False)
    except (scipy.linalg.LinAlgError, ValueError):
        S = np.linalg.lstsq(A, B, rcond=None)[0]

    S = np.clip(S, 0.0, None)
    row_sum = S.sum(axis=1)
    # Les points sans aucune influence (composante sans graine) sont exclus : leur
    # prediction est la distribution uniforme, ils ne renseignent pas sur la capacite.
    ok = row_sum > 1e-12
    if not np.any(ok):
        return {"effective_seeds_median": np.nan, "effective_seeds_p10": np.nan,
                "effective_seeds_frac": np.nan, "max_influence_median": np.nan,
                "single_seed_dominated_frac": np.nan, "n_seeds_used": int(l_used)}

    P = S[ok] / row_sum[ok, None]
    eff = 1.0 / np.sum(P * P, axis=1)
    max_infl = P.max(axis=1)
    return {
        "effective_seeds_median": float(np.median(eff)),
        "effective_seeds_p10": float(np.percentile(eff, 10.0)),
        "effective_seeds_frac": float(np.median(eff) / float(l_used)),
        "max_influence_median": float(np.median(max_infl)),
        "single_seed_dominated_frac": float(np.mean(max_infl > 0.5)),
        "n_seeds_used": int(l_used),
    }


# =============================================================================
# 4. CALIBRATION : LE MODELE EST-IL SUR-CONFIANT ?
# =============================================================================
def confidence_metrics(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    classes: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """
    Mesure la calibration des predictions : confiance, precision, ECE et entropie.

    Un modele qui surapprend devient sur-confiant : il attribue des probabilites proches
    de 1 a des predictions fausses. Trois grandeurs le detectent.

    - `mean_confidence` - `accuracy` : l'exces de confiance moyen. Positif = sur-confiance.
    - `ece` (Expected Calibration Error) : moyenne ponderee, sur `n_bins` tranches de
      confiance, de l'ecart |precision du bin - confiance du bin|. C'est la mesure
      standard du desaccord entre confiance annoncee et succes reel.
    - `mean_entropy` : entropie moyenne des predictions, normalisee par log(C) pour etre
      comparable entre le binaire et le multiclasse. Elle chute quand le modele devient
      peremptoire ; c'est exactement la quantite que l'apprentissage de sigma par
      minimisation d'entropie cherche a reduire, ce qui explique sa tendance a pousser
      vers des modeles sur-confiants.
    """
    P = np.asarray(probabilities, dtype=np.float64)
    if P.ndim == 1:  # vecteur binaire f_u : probabilite de la classe 1
        P = np.column_stack([1.0 - P, P])
    y_true = np.asarray(y_true)
    classes = np.asarray(classes)
    if len(P) == 0:
        return {"mean_confidence": np.nan, "accuracy": np.nan, "overconfidence": np.nan,
                "ece": np.nan, "mean_entropy": np.nan}

    # Renormalisation defensive. Sur un graphe tres fragmente (sigma minuscule), une
    # ligne peut etre numeriquement nulle : la resolution a echoue sur une composante
    # sans graine exploitable. Semantiquement, le modele n'a alors AUCUNE information
    # sur ce point ; on lui attribue la distribution uniforme, ce qui evite de compter
    # une confiance nulle (qui n'a pas de sens) dans les moyennes de calibration.
    row = P.sum(axis=1, keepdims=True)
    degenerate = (row <= 1e-12).ravel()
    P = np.where(degenerate[:, None], 1.0 / P.shape[1], P / np.where(row > 1e-12, row, 1.0))

    conf = P.max(axis=1)
    pred = classes[np.argmax(P, axis=1)]
    correct = (pred == y_true).astype(np.float64)
    acc = float(correct.mean())

    # ECE : decoupage en bins de confiance de largeur egale sur [0, 1].
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if not np.any(m):
            continue
        ece += float(np.mean(m)) * abs(float(correct[m].mean()) - float(conf[m].mean()))

    P_safe = np.clip(P, 1e-15, 1.0)
    ent = -np.sum(P_safe * np.log(P_safe), axis=1) / np.log(max(len(classes), 2))
    return {
        "degenerate_frac": float(np.mean(degenerate)),
        "mean_confidence": float(conf.mean()),
        "accuracy": acc,
        "overconfidence": float(conf.mean()) - acc,
        "ece": float(ece),
        "mean_entropy": float(ent.mean()),
    }


# =============================================================================
# 5. STABILITE : LE MODELE DIT-IL LA MEME CHOSE SI L'ON CHANGE LES GRAINES ?
# =============================================================================
def prediction_disagreement(predictions: Sequence[np.ndarray]) -> dict[str, float]:
    """
    Mesure la variance du modele par le desaccord entre predictions issues de tirages
    differents de l'ensemble annote, sur **les memes points**.

    Un modele a forte capacite depend beaucoup des graines qu'on lui donne : deux tirages
    de meme taille produisent des predictions differentes. Le taux de desaccord moyen par
    paire de tirages est une estimation directe de cette variance, et il se calcule
    **sans aucune etiquette de test** : c'est donc un diagnostic utilisable en situation
    reelle, ou les labels de test n'existent pas.

    - `mean_pairwise_disagreement` : moyenne, sur toutes les paires de tirages, de la
      proportion de points ou les deux predictions different.
    - `unstable_point_frac` : proportion de points qui ne recoivent pas la meme classe
      dans tous les tirages.
    """
    preds = [np.asarray(p) for p in predictions]
    if len(preds) < 2:
        return {"mean_pairwise_disagreement": np.nan, "unstable_point_frac": np.nan,
                "n_draws": len(preds)}
    n = len(preds[0])
    if any(len(p) != n for p in preds):
        raise ValueError("Toutes les predictions doivent porter sur le meme nombre de points.")

    diffs: list[float] = []
    for a in range(len(preds)):
        for b in range(a + 1, len(preds)):
            diffs.append(float(np.mean(preds[a] != preds[b])))

    stacked = np.vstack(preds)
    unstable = np.mean([len(np.unique(stacked[:, i])) > 1 for i in range(n)])
    return {
        "mean_pairwise_disagreement": float(np.mean(diffs)),
        "unstable_point_frac": float(unstable),
        "n_draws": len(preds),
    }


# =============================================================================
# 6. SENSIBILITE AU BRUIT D'ETIQUETTES
# =============================================================================
def corrupt_seed_labels(
    y_L: np.ndarray,
    rate: float,
    classes: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """
    Remplace une fraction `rate` des etiquettes de graines par une autre classe tiree
    uniformement, en garantissant qu'au moins une graine de chaque classe reste correcte.

    La pente de la degradation de la precision en fonction de `rate` mesure la **portee**
    d'une erreur d'annotation. On attend intuitivement qu'un modele a forte capacite
    memorise la graine erronee et soit donc le plus fragile ; sur Geolife c'est l'inverse
    qui se produit, et pour deux raisons cumulees. D'une part, a grande echelle chaque
    point non annote moyenne presque toutes les graines (35.8 graines effectives sur 50 a
    c=0.50) et une graine fausse deplace en outre les masses de classe estimees dont
    depend la regle CMN : l'erreur est globale. D'autre part, a petite echelle l'influence
    d'une graine reste confinee a sa composante connexe, et une fraction importante des
    points ne recoit aucune influence (47 % a c=0.03), donc ne peut pas etre contaminee.
    Il faut lire cette pente comme une mesure de portee, pas de capacite, et la croiser
    avec `calib_degenerate_frac` pour savoir quelle part du jeu est reellement propagee.
    """
    y_L = np.asarray(y_L).copy()
    classes = np.asarray(classes)
    n = len(y_L)
    n_flip = int(round(float(rate) * n))
    if n_flip <= 0:
        return y_L, 0

    # On protege une graine par classe : sans cela, une classe peut disparaitre de L et
    # le probleme change de nature (ce n'est plus du bruit, c'est une classe absente).
    protected: list[int] = []
    for c in classes:
        pos = np.flatnonzero(y_L == c)
        if len(pos) > 0:
            protected.append(int(pos[0]))
    candidates = np.setdiff1d(np.arange(n), np.array(protected, dtype=int))
    n_flip = min(n_flip, len(candidates))
    if n_flip <= 0:
        return y_L, 0

    flip_idx = rng.choice(candidates, size=n_flip, replace=False)
    for i in flip_idx:
        others = classes[classes != y_L[i]]
        y_L[i] = others[rng.integers(0, len(others))]
    return y_L, int(n_flip)


# =============================================================================
# 7. SURAPPRENTISSAGE DE LA PROCEDURE DE SELECTION
# =============================================================================
def selection_optimism_curve(
    scores: np.ndarray,
    grid_sizes: Sequence[int],
    n_resamples: int = 2000,
    seed: int = 42,
) -> list[dict[str, float]]:
    """
    Trace l'optimisme de selection en fonction du nombre de configurations evaluees.

    Principe : si l'on evalue m configurations sur un jeu de test et que l'on rapporte le
    maximum, on rapporte l'esperance du maximum de m estimateurs bruites, qui croit avec
    m meme lorsque toutes les configurations sont de qualite identique. La fonction tire
    `n_resamples` sous-ensembles aleatoires de taille m parmi les scores observes et
    renvoie, pour chaque m, l'ecart moyen entre le maximum du sous-ensemble et le score
    d'une configuration tiree au hasard. Cet ecart est l'optimisme qu'on s'attribue en
    rapportant le meilleur point d'un balayage de grille.

    Parameters
    ----------
    scores : np.ndarray de forme (n_configs,) ou (n_configs, n_folds)
        Scores externes observes. Si 2D, la moyenne sur les plis est utilisee.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim == 2:
        scores = np.nanmean(scores, axis=1)
    scores = scores[np.isfinite(scores)]
    n_cfg = len(scores)
    if n_cfg < 2:
        return []

    rng = np.random.default_rng(seed)
    baseline = float(np.mean(scores))
    rows: list[dict[str, float]] = []
    for m in grid_sizes:
        m_eff = int(min(max(1, m), n_cfg))
        maxima = np.empty(n_resamples, dtype=np.float64)
        for r in range(n_resamples):
            maxima[r] = np.max(rng.choice(scores, size=m_eff, replace=False))
        rows.append({
            "grid_size": m_eff,
            "expected_max": float(np.mean(maxima)),
            "expected_single": baseline,
            "optimism": float(np.mean(maxima)) - baseline,
            "std_max": float(np.std(maxima)),
        })
    return rows


# =============================================================================
# 8-9. PREVENTION : REGLE DU 1-ECART-TYPE
# =============================================================================
def simplicity_key(sigma_factor: float, k_neighbors: int | None) -> tuple[float, float]:
    """
    Ordre de simplicite (lissage) d'une configuration : plus grand = plus lisse.

    Deux leviers controlent la capacite du modele harmonique, et tous deux vont dans le
    meme sens : un sigma plus grand elargit le noyau RBF et lisse la solution ; un graphe
    plus dense (k plus grand, le graphe dense etant la limite) multiplie les chemins de
    propagation et lisse egalement. La cle place donc sigma en premier critere et la
    densite du graphe en second, le graphe dense etant traite comme un k infini.
    """
    k_eff = float("inf") if (k_neighbors is None or int(k_neighbors) < 0) else float(k_neighbors)
    return (float(sigma_factor), k_eff)


def one_standard_error_rule(
    candidates: Sequence[dict[str, Any]],
    score_key: str = "score_mean",
    std_key: str = "score_std",
    n_key: str | None = "n_folds",
) -> dict[str, Any]:
    """
    Applique la regle du 1-ecart-type : retenir le modele **le plus lisse** dont le score
    reste a moins d'une erreur-type du meilleur score observe.

    Justification : les scores de la boucle interne sont bruites, et prendre leur
    argmax revient a selectionner autant le bruit que le signal — c'est precisement le
    mecanisme quantifie par `selection_optimism_curve`. La regle du 1-ecart-type, usuelle
    pour le choix du parametre de penalisation en regression penalisee, remplace l'argmax
    par le modele le plus regularise qui reste statistiquement indiscernable du meilleur.
    Elle sacrifie un peu de score interne pour reduire la variance de la selection.

    Parameters
    ----------
    candidates : liste de dicts contenant au moins `score_key`, `std_key`,
        `sigma_factor` et `k_neighbors`.
    n_key : str | None
        Cle donnant le nombre de plis ; si fournie, le seuil utilise l'erreur-type
        std / sqrt(n) plutot que l'ecart-type brut.

    Returns
    -------
    dict : la configuration retenue, augmentee de `best_score`, `threshold` et
    `score_sacrificed` (ecart au meilleur score interne).
    """
    cands = [c for c in candidates if c.get(score_key) is not None and np.isfinite(float(c[score_key]))]
    if not cands:
        raise ValueError("Aucun candidat exploitable.")

    best = max(cands, key=lambda c: float(c[score_key]))
    best_score = float(best[score_key])
    std = float(best.get(std_key) or 0.0)
    if n_key is not None and best.get(n_key):
        std = std / np.sqrt(max(1.0, float(best[n_key])))
    threshold = best_score - std

    within = [c for c in cands if float(c[score_key]) >= threshold]
    chosen = max(
        within,
        key=lambda c: simplicity_key(float(c["sigma_factor"]), c.get("k_neighbors")),
    )
    out = dict(chosen)
    out["best_score"] = best_score
    out["threshold"] = float(threshold)
    out["score_sacrificed"] = best_score - float(chosen[score_key])
    out["n_within_one_se"] = len(within)
    return out


# =============================================================================
# 10. PREVENTION : VALIDATION DES GRAINES PAR GROUPES DISJOINTS
# =============================================================================
def split_seeds_by_group(
    y: np.ndarray,
    L_idx: np.ndarray,
    groups: np.ndarray,
    classes: np.ndarray,
    val_fraction: float = 0.34,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Separe l'ensemble annote L en un ensemble d'ajustement et un ensemble de validation,
    **par groupes entiers** (trajectoires) et en gardant chaque classe des deux cotes.

    Pourquoi par groupes : deux graines prelevees sur la meme trajectoire GPS sont
    quasiment le meme point. Valider un hyperparametre sur des graines tirees au hasard
    dans L reviendrait a valider sur des points deja vus, et l'estimation obtenue serait
    aussi optimiste que le decoupage point a point l'est pour l'evaluation finale. La
    separation par trajectoires fournit au contraire un signal de validation honnete,
    utilisable pour arreter l'apprentissage de sigma ou departager des hyperparametres
    sans toucher au pli de test.

    Returns
    -------
    (L_fit, L_val) : indices globaux, tries, disjoints, d'union L_idx.
    """
    y = np.asarray(y)
    L_idx = np.asarray(L_idx)
    groups = np.asarray(groups)
    classes = np.asarray(classes)
    rng = np.random.default_rng(seed)

    fit_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for c in classes:
        idx_c = L_idx[y[L_idx] == c]
        if len(idx_c) == 0:
            continue
        g_c = np.unique(groups[idx_c])
        if len(g_c) < 2:
            # Une seule trajectoire annotee pour cette classe : impossible de valider par
            # groupes sans vider l'ajustement. On place tout du cote ajustement.
            fit_parts.append(idx_c)
            continue
        n_val_g = max(1, min(len(g_c) - 1, int(round(val_fraction * len(g_c)))))
        val_g = rng.choice(g_c, size=n_val_g, replace=False)
        in_val = np.isin(groups[idx_c], val_g)
        val_parts.append(idx_c[in_val])
        fit_parts.append(idx_c[~in_val])

    L_fit = np.sort(np.concatenate(fit_parts)) if fit_parts else np.empty(0, dtype=np.int64)
    L_val = np.sort(np.concatenate(val_parts)) if val_parts else np.empty(0, dtype=np.int64)

    if len(L_val) > 0:
        g_fit = set(groups[L_fit].tolist())
        g_val = set(groups[L_val].tolist())
        if g_fit & g_val:
            raise RuntimeError(f"Fuite de groupe entre ajustement et validation : {g_fit & g_val}")
    return L_fit, L_val
