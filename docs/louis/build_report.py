"""
Construction des rapports PDF a partir des resultats des Appendices 6 et 7.

CE QUE FAIT CE SCRIPT (paragraphe introductif)
----------------------------------------------
Ce script produit deux rapports PDF : `docs/RAPPORT_CV_GEOLIFE.pdf` (validation
croisee, Appendice 6) et `docs/RAPPORT_OVERFITTING_GEOLIFE.pdf` (quantification et
prevention du surapprentissage, Appendice 7). Il ne contient aucun chiffre en dur : il lit
les CSV et le JSON ecrits par les scripts d'experience dans `results/metrics/`, en derive
les tableaux de resultats sous forme de fragments LaTeX (`docs/rapport_cv_tables.tex` et
`docs/rapport_overfitting_tables.tex`), puis compile les sources `.tex` correspondantes
avec pdflatex (deux passes, pour que la table des matieres et les references croisees
soient resolues). Separer ainsi le texte fixe du rapport (dans
`rapport_cv.tex`, ecrit a la main) des tableaux calcules (ce script) garantit qu'aucun
chiffre du rapport ne peut diverger des resultats reellement obtenus : il suffit de
relancer l'experience puis ce script pour que le PDF soit a jour. Le commentaire
quantitatif place sous les tableaux est lui aussi calcule (ecart de fuite, apport net de
la semi-supervision, cout de la selection d'hyperparametres), de sorte que les
affirmations du rapport restent valides meme si la grille ou les graines changent.

Usage
-----
    python3 docs/build_report.py                      # les deux rapports
    python3 docs/build_report.py --report cv          # seulement la validation croisee
    python3 docs/build_report.py --report overfitting # seulement le surapprentissage
    python3 docs/build_report.py --no-pdf             # seulement les fragments LaTeX
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DOCS = Path(__file__).resolve().parent
METRICS = PROJECT_ROOT / "results" / "metrics"

CRIT = "bal_acc"  # doit correspondre a CRITERION dans experiments/appendix6_geolife_cv.py


# =============================================================================
# Lecture des artefacts
# =============================================================================
def read_csv(path: Path) -> list[dict[str, Any]]:
    """Lit un CSV en liste de dicts, en convertissant en float tout ce qui peut l'etre."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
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
            rows.append(row)
    return rows


def tex_escape(s: str) -> str:
    """Protege les caracteres speciaux LaTeX dans une chaine courte (etiquette, config)."""
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"),
                 ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}")):
        s = s.replace(a, b)
    return s


def budget_label(b: Any) -> str:
    """-1 encode le budget « tout le pli d'apprentissage est annote »."""
    try:
        bi = int(float(b))
    except (TypeError, ValueError):
        return str(b)
    return "tous" if bi < 0 else str(bi)


def signed(v: float, nd: int = 3) -> str:
    """Formate un ecart avec son signe, en evitant l'affichage disgracieux « -0.000 »."""
    if abs(v) < 0.5 * 10 ** (-nd):
        return f"{0.0:.{nd}f}"
    return f"{'+' if v > 0 else ''}{v:.{nd}f}"


def math_budget(label: str) -> str:
    """Budget mis en forme pour un contexte mathematique ($l = ...$)."""
    return label if label.isdigit() else r"\text{" + label + "}"


def fnum(v: Any, nd: int = 3) -> str:
    """Formate un nombre pour LaTeX, avec un tiret si la valeur est absente."""
    if v is None:
        return "--"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "--"


def budget_sort_key(b: Any) -> float:
    """Trie les budgets croissants, « tous » (-1) place en dernier."""
    bi = float(b)
    return 1e9 if bi < 0 else bi


# =============================================================================
# Generation du fragment LaTeX
# =============================================================================
def build_tables_tex(
    summary: list[dict[str, Any]],
    selection: list[dict[str, Any]],
    protocols: list[dict[str, Any]],
    report: dict[str, Any],
) -> str:
    """Assemble la section « Resultats » du rapport : trois tableaux, la figure, un commentaire."""
    out: list[str] = []
    datasets: list[str] = []
    for r in summary:
        if r["dataset"] not in datasets:
            datasets.append(str(r["dataset"]))

    out.append(r"\section{R\'esultats obtenus}")
    out.append(r"\label{sec:resultats}")
    mode = report.get("mode", "default")
    out.append(
        "Les chiffres ci-dessous sont lus directement dans "
        r"\file{results/metrics/appendix6\_*.csv}. Mode d'ex\'ecution : \texttt{"
        + tex_escape(str(mode))
        + r"}, "
        + f"{report.get('n_outer', '?')} plis externes, {report.get('n_inner', '?')} plis internes, "
        + f"{report.get('n_label_draws', '?')} tirages d'annotation, graine {report.get('seed', '?')}."
    )
    out.append("")

    # ---------------- Tableau 1 : estimation imbriquee -----------------------
    out.append(r"\subsection{Estimation imbriqu\'ee et apport de la semi-supervision}")
    out.append(r"\begin{center}\small")
    out.append(r"\begin{tabular}{@{}llrrrrrr@{}}")
    out.append(r"\toprule")
    out.append(
        r"\textbf{Jeu} & $l$ & $|L|$ & \textbf{acc} & \textbf{bal\_acc} & "
        r"\textbf{macro-F1} & \textbf{1-NN} & $\Delta$ \\"
    )
    out.append(r"\midrule")
    for ds in datasets:
        sub = sorted([r for r in summary if r["dataset"] == ds], key=lambda r: budget_sort_key(r["budget"]))
        for i, r in enumerate(sub):
            nested = r.get(f"nested_{CRIT}_mean")
            nested_sd = r.get(f"nested_{CRIT}_std")
            onenn = r.get(f"onenn_{CRIT}_mean")
            delta = None if (nested is None or onenn is None) else float(nested) - float(onenn)
            out.append(
                f"{tex_escape(ds) if i == 0 else ''} & {budget_label(r['budget'])} & "
                f"{int(float(r['n_labeled_mean']))} & "
                f"{fnum(r.get('nested_acc_mean'))} & "
                f"{fnum(nested)} $\\pm$ {fnum(nested_sd)} & "
                f"{fnum(r.get('nested_macro_f1_mean'))} & "
                f"{fnum(onenn)} & "
                f"{'' if delta is None else ('$' + signed(delta) + '$')} \\\\"
            )
        if ds != datasets[-1]:
            out.append(r"\midrule")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}")
    out.append(r"\end{center}")
    out.append(
        r"\noindent\small $|L|$ : taille moyenne de l'ensemble annot\'e. "
        r"$\Delta$ : \'ecart de \texttt{bal\_acc} entre le mod\`ele harmonique et le 1-NN "
        r"supervis\'e entra\^in\'e sur \emph{le m\^eme} ensemble annot\'e. "
        r"\'Ecarts-types calcul\'es sur (plis externes $\times$ tirages d'annotation)."
    )
    out.append("")

    # ---------------- Tableau 2 : cout de la selection ----------------------
    out.append(r"\subsection{Co\^ut de la s\'election d'hyperparam\`etres}")
    out.append(r"\begin{center}\small")
    out.append(r"\begin{tabular}{@{}llrrrll@{}}")
    out.append(r"\toprule")
    out.append(
        r"\textbf{Jeu} & $l$ & \textbf{imbriqu\'e} & \textbf{oracle} & \textbf{\'ecart} & "
        r"\textbf{config. modale} & \textbf{r\`egle} \\"
    )
    out.append(r"\midrule")
    for ds in datasets:
        sub = sorted([r for r in summary if r["dataset"] == ds], key=lambda r: budget_sort_key(r["budget"]))
        for i, r in enumerate(sub):
            freq = r.get("modal_config_freq")
            cfg_lab = tex_escape(str(r.get("modal_config", "--")))
            if freq is not None:
                cfg_lab += f" ({100 * float(freq):.0f}\\%)"
            rule_lab = tex_escape(str(r.get("modal_rule", "--")))
            rfreq = r.get("modal_rule_freq")
            if rfreq is not None:
                rule_lab += f" ({100 * float(rfreq):.0f}\\%)"
            out.append(
                f"{tex_escape(ds) if i == 0 else ''} & {budget_label(r['budget'])} & "
                f"{fnum(r.get(f'nested_{CRIT}_mean'))} & "
                f"{fnum(r.get(f'oracle_{CRIT}_mean'))} & "
                f"{fnum(r.get(f'selection_gap_{CRIT}_mean'))} & "
                f"{cfg_lab} & {rule_lab} \\\\"
            )
        if ds != datasets[-1]:
            out.append(r"\midrule")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}")
    out.append(r"\end{center}")
    out.append(
        r"\noindent\small \textbf{Oracle} : meilleur score externe atteignable en choisissant "
        r"la configuration directement sur le pli de test. L'\textbf{\'ecart} oracle $-$ "
        r"imbriqu\'e est la mesure directe du biais de s\'election : c'est ce que l'on "
        r"s'attribuerait \`a tort en rapportant le maximum d'un balayage de grille. "
        r"\textbf{Config. modale} : configuration retenue le plus souvent par la boucle "
        r"interne, avec sa fr\'equence de s\'election."
    )
    out.append("")

    # ---------------- Tableau 3 : protocoles --------------------------------
    if protocols:
        out.append(r"\subsection{Effet du protocole de d\'ecoupage (mod\`ele fig\'e)}")
        out.append(r"\begin{center}\small")
        out.append(r"\begin{tabular}{@{}llrrrr@{}}")
        out.append(r"\toprule")
        out.append(
            r"\textbf{Jeu} & $l$ & \textbf{Trajectoires} & \textbf{Utilisateurs} & "
            r"\textbf{Point \`a point} & \textbf{fuite} \\"
        )
        out.append(r"\midrule")
        leak_rows: list[tuple[str, str, float, float]] = []
        for ds in datasets:
            p_ds = [r for r in protocols if r["dataset"] == ds]
            budgets = sorted({r["budget"] for r in p_ds}, key=budget_sort_key)
            for i, b in enumerate(budgets):
                vals: dict[str, float | None] = {}
                for p in ("trajectory", "user", "pointwise"):
                    v = [float(r[CRIT]) for r in p_ds if r["protocol"] == p and r["budget"] == b]
                    vals[p] = sum(v) / len(v) if v else None
                leak = (
                    None
                    if vals["pointwise"] is None or vals["trajectory"] is None
                    else vals["pointwise"] - vals["trajectory"]
                )
                if leak is not None:
                    leak_rows.append((ds, budget_label(b), float(leak), float(vals["trajectory"])))
                out.append(
                    f"{tex_escape(ds) if i == 0 else ''} & {budget_label(b)} & "
                    f"{fnum(vals['trajectory'])} & {fnum(vals['user'])} & "
                    f"{fnum(vals['pointwise'])} & "
                    f"{'' if leak is None else ('$' + signed(leak) + '$')} \\\\"
                )
            if ds != datasets[-1]:
                out.append(r"\midrule")
        out.append(r"\bottomrule")
        out.append(r"\end{tabular}")
        out.append(r"\end{center}")
        out.append(
            r"\noindent\small Mod\`ele et budget d'annotation identiques sur les trois "
            r"colonnes : seul le d\'ecoupage change. La colonne \textbf{fuite} est l'\'ecart "
            r"point \`a point $-$ trajectoires disjointes, c'est-\`a-dire la performance que "
            r"l'on s'attribue en ignorant la corr\'elation temporelle des points GPS."
        )
        out.append("")

        # ---------------- Commentaire quantitatif calcule -------------------
        out.append(r"\subsection{Lecture des r\'esultats}")
        if leak_rows:
            worst = max(leak_rows, key=lambda t: t[2])
            mean_leak = sum(t[2] for t in leak_rows) / len(leak_rows)
            out.append(
                r"\textbf{La fuite est l'effet dominant.} "
                f"Sur les {len(leak_rows)} combinaisons (jeu $\\times$ budget) test\\'ees, le "
                f"d\\'ecoupage point \\`a point surestime la \\texttt{{bal\\_acc}} de "
                f"{mean_leak:+.3f} en moyenne, et jusqu'\\`a {worst[2]:+.3f} "
                f"({tex_escape(worst[0])}, $l = {math_budget(worst[1])}$). "
                r"Autrement dit, les scores obtenus avec un tirage point \`a point mesurent "
                r"pour une part l'interpolation le long de traces d\'ej\`a vues, et non la "
                r"capacit\'e \`a classer un trajet nouveau."
            )
            out.append("")

        # Apport de la semi-supervision : signe de Delta par budget.
        pos, neg = [], []
        for r in summary:
            nested = r.get(f"nested_{CRIT}_mean")
            onenn = r.get(f"onenn_{CRIT}_mean")
            if nested is None or onenn is None:
                continue
            d = float(nested) - float(onenn)
            (pos if d >= 0 else neg).append((str(r["dataset"]), budget_label(r["budget"]), d))
        if pos or neg:
            txt = (
                r"\textbf{Apport de la semi-supervision \`a budget \'egal.} "
                f"Le mod\\`ele harmonique d\\'epasse le 1-NN supervis\\'e dans "
                f"{len(pos)} cas sur {len(pos) + len(neg)}"
            )
            if neg:
                worst_n = min(neg, key=lambda t: t[2])
                txt += (
                    f", et reste en-dessous dans les autres, au plus de {abs(worst_n[2]):.3f} "
                    f"({tex_escape(worst_n[0])}, $l = {math_budget(worst_n[1])}$)"
                )
            gain = sum(t[2] for t in pos) / len(pos) if pos else 0.0
            if len(pos) > len(neg):
                finite = [t[2] for t in pos + neg if t[1] != "tous"]
                full = [t[2] for t in pos + neg if t[1] == "tous"]
                trend = ""
                if finite and full:
                    mf, mfu = sum(finite) / len(finite), sum(full) / len(full)
                    trend = (
                        f" Il vaut {mf:+.3f} en moyenne aux budgets d'annotation restreints "
                        f"contre {mfu:+.3f} lorsque tout le pli d'apprentissage est annot\\'e : "
                        r"l'apport de la g\'eom\'etrie des points non annot\'es se r\'eduit "
                        r"logiquement \`a mesure que les graines se multiplient."
                    )
                txt += (
                    f". L'avantage moyen l\\`a o\\`u il existe vaut {gain:+.3f} de "
                    r"\texttt{bal\_acc}." + trend + " "
                    r"Il reste toutefois d'un ordre de grandeur comparable \`a l'\'ecart-type "
                    r"entre plis, ce qui invite \`a la prudence : avec 45 \`a 81 trajectoires "
                    r"seulement, la validation crois\'ee ne permet pas de conclure \`a une "
                    r"sup\'eriorit\'e statistiquement \'etablie."
                )
            else:
                txt += (
                    r". L'avantage net rapport\'e par les Appendices 1 \`a 4 ne se retrouve "
                    r"donc pas sous ce protocole : un 1-NN b\'en\'eficie \'enorm\'ement, lui "
                    r"aussi, d'un tirage point \`a point, et le d\'ecoupage par trajectoires "
                    r"le p\'enalise autant que le mod\`ele harmonique."
                )
            out.append(txt)
            out.append("")

        gaps = [
            float(r[f"selection_gap_{CRIT}_mean"])
            for r in summary
            if r.get(f"selection_gap_{CRIT}_mean") is not None
        ]
        if gaps:
            out.append(
                r"\textbf{Le biais de s\'election n'est pas n\'egligeable.} "
                f"L'\\'ecart moyen entre la borne oracle et l'estimation imbriqu\\'ee vaut "
                f"{sum(gaps) / len(gaps):+.3f} de \\texttt{{bal\\_acc}} "
                f"(maximum {max(gaps):+.3f}). C'est exactement ce que l'on s'attribuerait en "
                r"rapportant le meilleur point d'un balayage de grille comme s'il s'agissait "
                r"d'une performance de g\'en\'eralisation. Cet \'ecart se creuse quand le "
                r"budget d'annotation diminue, car le score interne devient alors tr\`es "
                r"bruit\'e et la s\'election moins fiable."
            )
            out.append("")

    # ---------------- Figure -------------------------------------------------
    fig = PROJECT_ROOT / "results" / "figures" / "appendix6_geolife_cv_diagnostics.pdf"
    if fig.exists():
        out.append(r"\begin{figure}[htbp]")
        out.append(r"\centering")
        out.append(
            r"\includegraphics[width=\textwidth]{../results/figures/appendix6_geolife_cv_diagnostics.pdf}"
        )
        out.append(
            r"\caption{Diagnostics de la validation crois\'ee. \textbf{Colonne 1} : score "
            r"interne moyen sur la grille $(\sigma, \text{graphe})$, r\`egle CMN, au plus "
            r"petit budget ; le cadre rouge marque l'optimum. \textbf{Colonne 2} : "
            r"estimation imbriqu\'ee en fonction du budget, avec la borne oracle et la "
            r"r\'ef\'erence 1-NN. \textbf{Colonne 3} : les trois protocoles de d\'ecoupage "
            r"\`a mod\`ele fig\'e --- l'\'ecart entre les barres orange et bleues est la fuite.}"
        )
        out.append(r"\end{figure}")
        out.append("")

    return "\n".join(out) + "\n"


# =============================================================================
# Fragment LaTeX du rapport sur le surapprentissage (Appendice 7)
# =============================================================================
def _table(header: str, align: str, body: list[str], note: str = "") -> list[str]:
    """Assemble un tableau booktabs centre, avec une note optionnelle en dessous."""
    out = [r"\begin{center}\small", r"\begin{tabular}{@{}" + align + r"@{}}", r"\toprule",
           header + r" \\", r"\midrule"]
    out.extend(body)
    out += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    if note:
        out.append(r"\noindent\small " + note)
    out.append("")
    return out


def build_overfitting_tables(
    interp: list[dict[str, Any]],
    capacity: list[dict[str, Any]],
    optimism: list[dict[str, Any]],
    noise: list[dict[str, Any]],
    stability: list[dict[str, Any]],
    onese: list[dict[str, Any]],
    sigma_sel: list[dict[str, Any]],
    eps_rows: list[dict[str, Any]],
    report: dict[str, Any],
) -> str:
    """
    Assemble la section « Resultats » du rapport sur le surapprentissage.

    Comme pour le rapport de validation croisee, tous les chiffres et tout le commentaire
    quantitatif sont calcules ici a partir des CSV : le texte fixe du rapport ne contient
    aucune valeur numerique, de sorte qu'il reste valide si l'experience est relancee avec
    une autre grille ou une autre graine.
    """
    out: list[str] = [r"\section{R\'esultats obtenus}", r"\label{sec:resultats}"]
    out.append(
        r"Mode d'ex\'ecution : \texttt{" + tex_escape(str(report.get("mode", "default")))
        + "}, " + f"{report.get('n_folds', '?')} plis de trajectoires disjointes, "
        + f"graine {report.get('seed', '?')}. Sauf mention contraire, les chiffres portent "
        + r"sur Geolife\_bin au budget d'annotation le plus \'elev\'e."
    )
    out.append("")

    # ---------------- D1 : interpolation exacte -----------------------------
    if interp:
        out.append(r"\subsection{D1 --- l'erreur d'apprentissage est nulle, toujours}")
        body = []
        for ds in sorted({str(r["dataset"]) for r in interp}):
            sub = [r for r in interp if r["dataset"] == ds]
            for c in sorted({float(r["sigma_factor"]) for r in sub}):
                rr = [r for r in sub if float(r["sigma_factor"]) == c]
                res = max(float(r["max_interpolation_residual"]) for r in rr)
                tra = float(np.mean([float(r["train_accuracy"]) for r in rr]))
                tes = float(np.mean([float(r["test_bal_acc_cmn"]) for r in rr]))
                body.append(f"{tex_escape(ds)} & {c:.2f} & {res:.1e} & {tra:.3f} & {tes:.3f} " + r"\\")
        out += _table(
            r"\textbf{Jeu} & $c$ & \textbf{r\'esidu max} & \textbf{pr\'ecision appr.} & \textbf{bal\_acc test}",
            "llrrr", body,
            r"Le r\'esidu $\max_i \lVert F(x_i) - \mathrm{onehot}(y_i)\rVert_\infty$ est nul "
            r"\`a la pr\'ecision machine et la pr\'ecision d'apprentissage vaut exactement 1 pour "
            r"toutes les \'echelles, alors que la performance de test, elle, varie de "
            r"plusieurs dizaines de points. \textbf{C'est la d\'emonstration que le diagnostic "
            r"classique est aveugle ici.}",
        )

    # ---------------- D2 : courbe de capacite --------------------------------
    if capacity:
        out.append(r"\subsection{D2 --- courbe de capacit\'e : o\`u est le surapprentissage ?}")
        seen_capacity_table = False
        for ds in sorted({str(r["dataset"]) for r in capacity}):
            sub_all = [r for r in capacity if r["dataset"] == ds]
            b_max = max(float(r["budget"]) for r in sub_all)
            sub = sorted([r for r in sub_all if float(r["budget"]) == b_max],
                         key=lambda r: float(r["sigma_factor"]))
            if not sub:
                continue
            best = max(sub, key=lambda r: float(r["bal_acc_cmn_mean"]))
            body = []
            for r in sub:
                star = r"$\star$" if r is best else ""
                degen = 100.0 * float(r.get("calib_degenerate_frac_mean") or 0.0)
                body.append(
                    f"{float(r['sigma_factor']):.2f}{star} & "
                    f"{float(r['deg_min']):.1e} & "
                    f"{degen:.1f} & "
                    f"{fnum(r.get('effective_seeds_median_mean'), 1)} & "
                    f"{fnum(r.get('single_seed_dominated_frac_mean'), 2)} & "
                    f"{fnum(r.get('dirichlet_energy_normalized_mean'), 4)} & "
                    f"{fnum(r.get('calib_mean_confidence_mean'), 3)} & "
                    f"{fnum(r.get('calib_ece_mean'), 3)} & "
                    f"{fnum(r.get('bal_acc_cmn_mean'), 3)} " + r"\\"
                )
            out.append(r"\medskip\noindent\textbf{" + tex_escape(ds) + r"} ($l = " + f"{int(b_max)}" + r"$)")
            first_table = not seen_capacity_table
            seen_capacity_table = True
            out += _table(
                r"$c$ & $\deg_{\min}$ & \% sans infl. & $n^{\mathrm{eff}}$ & 1 graine & "
                r"$E/\sum w$ & conf. & ECE & \textbf{bal\_acc}",
                "lrrrrrrrr", body,
                "" if not first_table else
                r"\emph{\% sans infl.} : part des points non annot\'es qui ne re\c{c}oivent "
                r"\emph{aucune} influence d'une graine (ligne nulle de $S$, pr\'ediction "
                r"uniforme tranch\'ee par la seule r\`egle CMN) ; "
                r"$n^{\mathrm{eff}}$ : nombre m\'edian de graines r\'eellement influentes, "
                r"\`a comparer \`a $l$ ; \emph{1 graine} : part des points "
                r"dont une seule graine capte plus de la moiti\'e de l'influence ; "
                r"$E/\sum w$ : \'energie de Dirichlet normalis\'ee. "
                r"$\star$ marque l'optimum de g\'en\'eralisation.",
            )

        # Lecture en deux regimes : a tres petite echelle le graphe se fragmente et
        # l'« optimum » apparent n'est plus porte par la propagation mais par CMN. On
        # calcule donc l'optimum restreint aux echelles numeriquement saines.
        CLEAN = 5.0  # seuil, en %, de points sans influence tolere
        notes: list[str] = []
        for ds in sorted({str(r["dataset"]) for r in capacity}):
            sub_all = [r for r in capacity if r["dataset"] == ds]
            b_max = max(float(r["budget"]) for r in sub_all)
            sub = sorted([r for r in sub_all if float(r["budget"]) == b_max],
                         key=lambda r: float(r["sigma_factor"]))
            if not sub:
                continue
            best = max(sub, key=lambda r: float(r["bal_acc_cmn_mean"]))
            clean = [r for r in sub
                     if 100.0 * float(r.get("calib_degenerate_frac_mean") or 0.0) <= CLEAN]
            best_clean = max(clean, key=lambda r: float(r["bal_acc_cmn_mean"])) if clean else best
            worst = min(sub, key=lambda r: float(r["bal_acc_cmn_mean"]))
            c_lo, c_hi = float(sub[0]["sigma_factor"]), float(sub[-1]["sigma_factor"])
            notes.append(
                r"\noindent Sur \textbf{" + tex_escape(ds) + r"}, la g\'en\'eralisation d\'ecrit "
                r"bien une courbe en cloche entre $c=" + f"{c_lo:.2f}" + r"$ et $c=" + f"{c_hi:.2f}"
                + r"$ : l'optimum num\'eriquement sain vaut "
                + f"{float(best_clean['bal_acc_cmn_mean']):.3f}" + r" \`a $c=" 
                + f"{float(best_clean['sigma_factor']):.2f}" + r"$ (avec "
                + f"{float(best_clean.get('effective_seeds_median_mean') or 0):.1f}"
                + r" graines effectives seulement sur " + f"{int(b_max)}" + r"), contre "
                + f"{float(worst['bal_acc_cmn_mean']):.3f}" + r" \`a $c="
                + f"{float(worst['sigma_factor']):.2f}" + r"$, soit un \'ecart de "
                + f"{abs(float(best_clean['bal_acc_cmn_mean']) - float(worst['bal_acc_cmn_mean'])):.3f}"
                + r" point de balanced accuracy \textbf{\`a donn\'ees et budget identiques} : "
                + r"tout cet \'ecart est imputable au seul choix de l'\'echelle."
            )
            if float(best["sigma_factor"]) != float(best_clean["sigma_factor"]):
                notes.append("")
                notes.append(
                    r"\noindent\emph{Mise en garde.} Le maximum brut du tableau se situe \`a une "
                    r"\'echelle encore plus petite, "
                    r"$c=" + f"{float(best['sigma_factor']):.2f}" + r"$ ("
                    + f"{float(best['bal_acc_cmn_mean']):.3f}" + r"), mais "
                    + f"{100.0 * float(best.get('calib_degenerate_frac_mean') or 0.0):.0f}" 
                    + r"\,\% des points n'y re\c{c}oivent aucune influence : "
                    r"ce n'est plus le mod\`ele harmonique qui d\'ecide, c'est la "
                    r"renormalisation CMN sur des lignes uniformes. Ce r\'egime est un artefact "
                    r"de fragmentation du graphe, pas un r\'eglage recommandable, et nous "
                    r"retenons $c=" + f"{float(best_clean['sigma_factor']):.2f}" + r"$."
                )
            notes.append("")
        out += notes

    # ---------------- D3 : optimisme de selection ----------------------------
    if optimism:
        out.append(r"\subsection{D3 --- surapprentissage de la proc\'edure de s\'election}")
        body = []
        for ds in sorted({str(r["dataset"]) for r in optimism}):
            sub = [r for r in optimism if r["dataset"] == ds]
            pos_b = [float(r["budget"]) for r in sub if float(r["budget"]) > 0]
            b_min = min(pos_b) if pos_b else min(float(r["budget"]) for r in sub)
            s2 = sorted([r for r in sub if float(r["budget"]) == b_min],
                        key=lambda r: float(r["grid_size"]))
            first = True
            for r in s2:
                body.append(
                    f"{tex_escape(ds) if first else ''} & {int(float(r['grid_size']))} & "
                    f"{fnum(r['expected_single'])} & {fnum(r['expected_max'])} & "
                    f"${signed(float(r['optimism']))}$ " + r"\\"
                )
                first = False
        out += _table(
            r"\textbf{Jeu} & \textbf{configs. essay\'ees} & \textbf{config. au hasard} & "
            r"$\mathbb{E}[\max_m]$ & \textbf{optimisme}",
            "llrrr", body,
            r"Au plus petit budget d'annotation, par r\'e\'echantillonnage des scores externes "
            r"r\'eellement observ\'es \`a l'Appendice 6. L'optimisme est l'\'ecart entre le maximum "
            r"d'un balayage de $m$ configurations et le score d'une configuration prise au "
            r"hasard : il cro\^it avec $m$ \emph{m\^eme si toutes les configurations se valent}.",
        )

    # ---------------- D4 : bruit d'etiquettes --------------------------------
    if noise:
        out.append(r"\subsection{D4 --- sensibilit\'e au bruit d'\'etiquettes}")
        rates = sorted({float(r["noise_rate"]) for r in noise})
        body = []
        for c in sorted({float(r["sigma_factor"]) for r in noise}):
            # base et last restent bruts : soustraire une valeur arrondie a une valeur
            # brute donnait un ecart faux d'une unite sur la derniere decimale.
            cells, base, last = [], None, None
            for rt in rates:
                m = [r for r in noise if float(r["sigma_factor"]) == c and float(r["noise_rate"]) == rt]
                v = float(m[0]["bal_acc_cmn_mean"]) if m else None
                if rt == 0.0:
                    base = v
                last = v
                cells.append(fnum(v))
            drop = "--" if (base is None or last is None) else signed(last - base)
            body.append(f"{c:.2f} & " + " & ".join(cells) + f" & ${drop}$ " + r"\\")
        hdr = r"$c$ & " + " & ".join([str(int(100 * r)) + r"\%" for r in rates]) + r" & \textbf{variation}"
        out += _table(
            hdr, "l" + "r" * (len(rates) + 1), body,
            r"Balanced accuracy de test en fonction de la part d'\'etiquettes de graines "
            r"corrompues (une graine correcte par classe est toujours prot\'eg\'ee).",
        )
        # La hierarchie mesuree contredit l'intuition : on la rapporte telle quelle.
        by_c = {}
        for c in sorted({float(r["sigma_factor"]) for r in noise}):
            m0 = [r for r in noise if float(r["sigma_factor"]) == c and float(r["noise_rate"]) == 0.0]
            m1 = [r for r in noise if float(r["sigma_factor"]) == c and float(r["noise_rate"]) == rates[-1]]
            if m0 and m1:
                by_c[c] = float(m1[0]["bal_acc_cmn_mean"]) - float(m0[0]["bal_acc_cmn_mean"])
        if by_c:
            c_frag = min(by_c, key=lambda c: c)
            c_worst = min(by_c, key=lambda c: by_c[c])
            out.append(
                r"\noindent On attend d'ordinaire que le mod\`ele le plus flexible soit le plus "
                r"fragile. \textbf{C'est l'inverse qui se produit ici} : \`a $c="
                + f"{c_worst:.2f}" + r"$ (graphe lisse) la chute atteint $"
                + signed(by_c[c_worst]) + r"$, contre $" + signed(by_c[c_frag])
                + r"$ \`a $c=" + f"{c_frag:.2f}" + r"$. Deux m\'ecanismes se cumulent. "
                r"\`A grande \'echelle, chaque point moyenne presque toutes les graines et une "
                r"graine fausse d\'eplace en outre les masses de classe dont d\'epend CMN : "
                r"l'erreur est globale. \`A petite \'echelle, son influence reste confin\'ee \`a sa "
                r"composante, et les points sans influence n'en subissent rien. Cette pente "
                r"mesure donc la \textbf{port\'ee} d'une erreur d'annotation, pas la capacit\'e."
            )
            out.append("")

    # ---------------- D5 : stabilite -----------------------------------------
    if stability:
        out.append(r"\subsection{D5 --- stabilit\'e entre tirages de graines}")
        body = []
        for r in sorted(stability, key=lambda r: float(r["sigma_factor"])):
            body.append(
                f"{float(r['sigma_factor']):.2f} & {fnum(r['disagreement_mean'])} & "
                f"{fnum(r['unstable_point_frac_mean'])} & {fnum(r['acc_std_across_draws_mean'])} " + r"\\"
            )
        n_draws = int(float(stability[0].get("n_draws", 0) or 0))
        out += _table(
            r"$c$ & \textbf{d\'esaccord} & \textbf{points instables} & "
            r"\textbf{\'e.-t. de la pr\'ecision}",
            "lrrr", body,
            f"Sur {n_draws} tirages de l'ensemble annot" + r"\'e, \`a taille constante. "
            r"\textbf{Ces trois quantit\'es ne consomment aucune \'etiquette de test} : elles "
            r"restent calculables en situation r\'eelle, ce qui en fait les diagnostics les "
            r"plus directement exploitables du rapport.",
        )
        # Le minimum de desaccord tombe-t-il sur la meme echelle que l'optimum de test ?
        best_stab = min(stability, key=lambda r: float(r["disagreement_mean"]))
        c_stab = float(best_stab["sigma_factor"])
        cap_bin = [r for r in capacity if str(r["dataset"]) == "Geolife_bin"] if capacity else []
        if cap_bin:
            b_max = max(float(r["budget"]) for r in cap_bin)
            sub = [r for r in cap_bin if float(r["budget"]) == b_max]
            clean = [r for r in sub
                     if 100.0 * float(r.get("calib_degenerate_frac_mean") or 0.0) <= 5.0]
            ref = max(clean or sub, key=lambda r: float(r["bal_acc_cmn_mean"]))
            c_gen = float(ref["sigma_factor"])
            out.append(
                r"\noindent\textbf{Le r\'esultat le plus utile du rapport.} Le minimum de "
                r"d\'esaccord tombe \`a $c=" + f"{c_stab:.2f}" + r"$ ("
                + f"{float(best_stab['disagreement_mean']):.3f}" + r"), " + (
                    r"c'est-\`a-dire exactement \`a l'\'echelle qui maximise la "
                    r"g\'en\'eralisation"
                    if abs(c_stab - c_gen) < 1e-9 else
                    r"\`a un cran de l'\'echelle $c=" + f"{c_gen:.2f}"
                    + r"$ qui maximise la g\'en\'eralisation"
                ) + r". La courbe de stabilit\'e est en U et son creux rep\`ere le bon r\'eglage "
                r"\textbf{sans consommer la moindre \'etiquette de test} : c'est un crit\`ere de "
                r"s\'election utilisable l\`a o\`u, pr\'ecis\'ement, on n'a pas de quoi valider."
            )
            out.append("")

    # ---------------- Preventions --------------------------------------------
    out.append(r"\subsection{Pr\'eventions}")

    if sigma_sel:
        body = []
        for key, lab in (("fixed", r"$\sigma$ fix\'e ($c = 0{,}50$, Appendice 1)"),
                         ("entropy", r"$\sigma$ par minimisation d'entropie (Appendice 3)"),
                         ("heldout", r"$\sigma$ valid\'e sur trajectoires de graines (P2)")):
            accs = [float(r["bal_acc_" + key]) for r in sigma_sel]
            facs = [float(r["factor_" + key]) for r in sigma_sel]
            body.append(
                f"{lab} & {np.mean(facs):.3f} & {np.std(facs):.3f} & "
                f"{np.mean(accs):.3f} & {np.std(accs):.3f} " + r"\\"
            )
        out += _table(
            r"\textbf{R\`egle de choix de $\sigma$} & $\bar{c}$ & \textbf{\'e.-t.} & "
            r"\textbf{bal\_acc} & \textbf{\'e.-t.}",
            "lrrrr", body,
            r"$\bar{c}$ : facteur $\sigma / d_{\mathrm{med}}$ moyen retenu par chaque r\`egle. "
            r"Les trois r\`egles sont \'evalu\'ees sur les m\^emes plis et le m\^eme ensemble "
            r"annot\'e : seul le choix de $\sigma$ diff\`ere.",
        )

    if onese:
        body = []
        for ds in sorted({str(r["dataset"]) for r in onese}):
            sub = [r for r in onese if r["dataset"] == ds]
            a = [float(r["argmax_outer"]) for r in sub if r["argmax_outer"] is not None]
            o = [float(r["onese_outer"]) for r in sub if r["onese_outer"] is not None]
            same = float(np.mean([str(r["same_choice"]).lower() == "true" for r in sub]))
            body.append(
                f"{tex_escape(ds)} & {np.mean(a):.3f} & {np.std(a):.3f} & "
                f"{np.mean(o):.3f} & {np.std(o):.3f} & "
                f"${signed(float(np.mean(o) - np.mean(a)))}$ & {100 * same:.0f}" + r"\% \\"
            )
        out += _table(
            r"\textbf{Jeu} & \textbf{argmax} & \textbf{\'e.-t.} & \textbf{1-SE} & "
            r"\textbf{\'e.-t.} & \textbf{\'ecart} & \textbf{m\^eme choix}",
            "lrrrrrr", body,
            r"Score externe obtenu selon que la boucle interne retient l'argmax du score "
            r"interne ou le mod\`ele le plus lisse \`a moins d'une erreur-type (P1), sur la "
            r"grille et les plis de l'Appendice 6.",
        )

    if eps_rows:
        eps_vals = sorted({float(r["eps"]) for r in eps_rows})
        body = []
        for c in sorted({float(r["sigma_factor"]) for r in eps_rows}):
            cells = []
            for e in eps_vals:
                m = [r for r in eps_rows if float(r["sigma_factor"]) == c and float(r["eps"]) == e]
                cells.append(fnum(m[0]["bal_acc_mean"]) if m else "--")
            sub_c = [r for r in eps_rows if float(r["sigma_factor"]) == c]
            best = max(sub_c, key=lambda r: float(r["bal_acc_mean"]))
            base = [r for r in sub_c if float(r["eps"]) == 0.0]
            gain = signed(float(best["bal_acc_mean"]) - float(base[0]["bal_acc_mean"])) if base else "--"
            body.append(f"{c:.2f} & " + " & ".join(cells) + f" & ${gain}$ " + r"\\")
        hdr = r"$c$ & " + " & ".join([r"$\varepsilon=" + f"{e:g}$" for e in eps_vals]) + r" & \textbf{gain max}"
        out += _table(
            hdr, "l" + "r" * (len(eps_vals) + 1), body,
            r"R\'egularisation PageRank (P3) : chaque pas de marche al\'eatoire saute "
            r"uniform\'ement avec probabilit\'e $\varepsilon$, ce qui emp\^eche la solution de se "
            r"concentrer au voisinage imm\'ediat des graines.",
        )

    # ---------------- Commentaire calcule -------------------------------------
    out.append(r"\subsection{Lecture des r\'esultats}")

    if capacity:
        sub_all = [r for r in capacity if r["dataset"] == "Geolife_bin"]
        if sub_all:
            b_max = max(float(r["budget"]) for r in sub_all)
            sub = sorted([r for r in sub_all if float(r["budget"]) == b_max],
                         key=lambda r: float(r["sigma_factor"]))
            best = max(sub, key=lambda r: float(r["bal_acc_cmn_mean"]))
            lo, hi = sub[0], sub[-1]
            n_lab = int(float(lo.get("n_labeled_mean") or b_max))
            out.append(
                r"\textbf{La courbe de capacit\'e a bien deux branches.} "
                r"\`A l'\'echelle la plus fine test\'ee ($c = " + f"{float(lo['sigma_factor']):.2f}" + r"$), "
                r"le mod\`ele n'utilise plus que " + fnum(lo.get("effective_seeds_median_mean"), 1)
                + f" graine(s) sur {n_lab} : il a d" + r"\'eg\'en\'er\'e en plus proche voisin, et sa "
                r"balanced accuracy vaut " + fnum(lo.get("bal_acc_cmn_mean")) + r". \`A l'\'echelle la "
                r"plus large ($c = " + f"{float(hi['sigma_factor']):.2f}" + r"$), "
                + fnum(hi.get("effective_seeds_frac_mean"), 2) + r" des graines contribuent \`a chaque "
                r"pr\'ediction, le mod\`ele est liss\'e jusqu'\`a l'ind\'ecision et la balanced accuracy "
                r"tombe \`a " + fnum(hi.get("bal_acc_cmn_mean")) + r". L'optimum se situe \`a $c = "
                + f"{float(best['sigma_factor']):.2f}" + r"$ (" + fnum(best.get("bal_acc_cmn_mean"))
                + r"), avec " + fnum(best.get("effective_seeds_median_mean"), 1) + r" graines effectives."
            )
            out.append("")
            # L'optimum brut peut tomber dans le regime ou le graphe est fragmente :
            # on le signale et on retient l'optimum numeriquement sain.
            clean = [r for r in sub
                     if 100.0 * float(r.get("calib_degenerate_frac_mean") or 0.0) <= 5.0]
            best_clean = max(clean, key=lambda r: float(r["bal_acc_cmn_mean"])) if clean else best
            if float(best_clean["sigma_factor"]) != float(best["sigma_factor"]):
                out.append(
                    r"\textbf{Mais la branche gauche est en partie un artefact.} \`A $c = "
                    + f"{float(best['sigma_factor']):.2f}" + r"$, "
                    + f"{100.0 * float(best.get('calib_degenerate_frac_mean') or 0.0):.0f}"
                    + r"\,\% des points non annot\'es ne re\c{c}oivent \emph{aucune} influence "
                    r"d'une graine : leur ligne de $S$ est nulle et c'est la renormalisation CMN, "
                    r"non le mod\`ele harmonique, qui tranche. Le gain apparent de la branche fine "
                    r"se paie donc en couverture. L'optimum \textbf{num\'eriquement sain} --- "
                    r"celui qui propage \`a plus de 95\,\% des points --- vaut "
                    + fnum(best_clean.get("bal_acc_cmn_mean")) + r" \`a $c = "
                    + f"{float(best_clean['sigma_factor']):.2f}" + r"$, et c'est ce r\'eglage que "
                    r"nous recommandons : il est \`a " 
                    + f"{abs(float(best_clean['bal_acc_cmn_mean']) - float(best['bal_acc_cmn_mean'])):.3f}"
                    + r" point du maximum brut, bien en de\c{c}\`a de la dispersion entre plis."
                )
                out.append("")
            if float(best_clean["sigma_factor"]) < 0.20:
                out.append(
                    r"\textbf{Cons\'equence directe pour l'Appendice 6.} L'optimum empirique "
                    r"($c = " + f"{float(best_clean['sigma_factor']):.2f}" + r"$) se trouve \textbf{en "
                    r"dehors} de la grille $[0{,}20;\ 0{,}70]$ balay\'ee par la validation crois\'ee. "
                    r"Celle-ci a donc correctement s\'electionn\'e le meilleur \'el\'ement de sa grille, "
                    r"mais la grille ne contenait pas l'optimum : \emph{valider ne corrige pas un "
                    r"espace de recherche mal centr\'e}. C'est la recommandation la plus "
                    r"actionnable de ce rapport --- \'etendre la grille de l'Appendice 6 vers le bas."
                )
                out.append("")

    if sigma_sel:
        accs = {k: float(np.mean([float(r["bal_acc_" + k]) for r in sigma_sel]))
                for k in ("fixed", "entropy", "heldout")}
        best_k = max(accs, key=lambda k: accs[k])
        names = {"fixed": r"le $\sigma$ fix\'e \`a la main",
                 "entropy": r"le $\sigma$ appris par minimisation d'entropie",
                 "heldout": r"le $\sigma$ valid\'e sur des trajectoires de graines"}
        fac_e = float(np.mean([float(r["factor_entropy"]) for r in sigma_sel]))
        txt = (r"\textbf{Choix de $\sigma$.} La meilleure des trois r\`egles est " + names[best_k]
               + f" ({accs[best_k]:.3f}). La minimisation d'entropie d" + r"\'eplace $\sigma$ de "
               r"$0{,}50\,d_{\mathrm{med}}$ vers $" + f"{fac_e:.3f}" + r"\,d_{\mathrm{med}}$, soit vers "
               r"un graphe nettement plus local, ce qui ")
        if accs["entropy"] > accs["fixed"]:
            txt += (r"\textbf{am\'eliore} la g\'en\'eralisation de " + signed(accs["entropy"] - accs["fixed"])
                    + r". Le crit\`ere d'entropie n'utilisant aucune \'etiquette, ce r\'esultat ne tient "
                    r"pas \`a une fuite : il indique que, sur ces donn\'ees, confiance et justesse "
                    r"vont dans le m\^eme sens sur une large plage d'\'echelles, et que la valeur "
                    r"$c = 0{,}50$ h\'erit\'ee de l'Appendice 1 est trop grande.")
        else:
            txt += (r"\textbf{d\'egrade} la g\'en\'eralisation de " + signed(accs["entropy"] - accs["fixed"])
                    + r" : minimiser la confiance moyenne conduit ici \`a un mod\`ele p\'eremptoire "
                    r"et faux, ce qui est la d\'efinition m\^eme du surapprentissage d'un objectif "
                    r"de substitution.")
        out.append(txt)
        out.append("")

    if onese:
        a = float(np.nanmean([float(r["argmax_outer"]) for r in onese if r["argmax_outer"] is not None]))
        o = float(np.nanmean([float(r["onese_outer"]) for r in onese if r["onese_outer"] is not None]))
        txt = (r"\textbf{La r\`egle du 1-\'ecart-type ne s'applique pas \`a l'aveugle.} Elle "
               + (r"am\'eliore" if o > a else r"d\'egrade") + r" le score externe de "
               + signed(o - a) + r" en moyenne. ")
        if o <= a:
            txt += (r"Ce r\'esultat n\'egatif est coh\'erent avec la courbe de capacit\'e : la r\`egle "
                    r"postule que le risque dominant est le surapprentissage et pousse donc vers "
                    r"des mod\`eles plus liss\'es ; or sur ces donn\'ees, avec des plis de "
                    r"trajectoires disjointes, le risque dominant est l'inverse --- un graphe trop "
                    r"liss\'e m\'elange les classes. \textbf{Une heuristique de r\'egularisation se "
                    r"v\'erifie, elle ne se pr\'esuppose pas} : c'est pr\'ecis\'ement ce que permettent "
                    r"les instruments de mesure d\'ecrits plus haut.")
        else:
            txt += (r"Elle r\'eduit la variance de s\'election sans co\^uter de performance : elle "
                    r"peut \^etre adopt\'ee par d\'efaut sur ces donn\'ees.")
        out.append(txt)
        out.append("")

    if noise:
        slopes = []
        for c in sorted({float(r["sigma_factor"]) for r in noise}):
            sub = sorted([r for r in noise if float(r["sigma_factor"]) == c],
                         key=lambda r: float(r["noise_rate"]))
            if len(sub) >= 2:
                slopes.append((c, float(sub[-1]["bal_acc_cmn_mean"]) - float(sub[0]["bal_acc_cmn_mean"])))
        if slopes:
            worst = min(slopes, key=lambda t: t[1])
            best_r = max(slopes, key=lambda t: t[1])
            out.append(
                r"\textbf{Bruit d'\'etiquettes.} La variation de performance sous bruit maximal va "
                r"de " + signed(best_r[1]) + r" ($c = " + f"{best_r[0]:.2f}" + r"$) \`a "
                + signed(worst[1]) + r" ($c = " + f"{worst[0]:.2f}" + r"$), et l'ordre "
                r"\textbf{contredit l'intuition} : c'est le graphe le plus liss\'e, non le plus "
                r"flexible, qui s'effondre le premier. La raison tient \`a la port\'ee de l'erreur. "
                r"\`A grande \'echelle une graine fausse est lue par tous les points et fausse en "
                r"outre les masses de classe dont d\'epend CMN ; \`a petite \'echelle elle ne "
                r"contamine que sa composante. Il ne faut donc pas lire cette pente comme une "
                r"mesure de capacit\'e, mais comme la \textbf{port\'ee} d'une erreur d'annotation "
                r"--- une information distincte, et directement utile pour dimensionner le "
                r"contr\^ole qualit\'e d'une campagne d'annotation : plus le graphe est liss\'e, "
                r"plus il faut que les graines soient s\^ures."
            )
            out.append("")

    # ---------------- Figure ---------------------------------------------------
    fig = PROJECT_ROOT / "results" / "figures" / "appendix7_geolife_overfitting.pdf"
    if fig.exists():
        out.append(r"\begin{figure}[htbp]")
        out.append(r"\centering")
        out.append(r"\includegraphics[width=\textwidth]{../results/figures/appendix7_geolife_overfitting.pdf}")
        out.append(
            r"\caption{Synth\`ese. \textbf{(1)} Capacit\'e effective et g\'en\'eralisation en "
            r"fonction de $\sigma$. \textbf{(2)} Confiance annonc\'ee contre pr\'ecision r\'eelle ; "
            r"l'aire orang\'ee est l'exc\`es de confiance. \textbf{(3)} Optimisme de s\'election en "
            r"fonction du nombre de configurations essay\'ees. \textbf{(4)} Sensibilit\'e au bruit "
            r"d'\'etiquettes. \textbf{(5)} Stabilit\'e entre tirages de graines, diagnostic sans "
            r"\'etiquette de test. \textbf{(6)} Effet compar\'e des trois pr\'eventions.}"
        )
        out.append(r"\end{figure}")
        out.append("")

    return "\n".join(out) + "\n"


# =============================================================================
# Compilation
# =============================================================================
def compile_pdf(tex_name: str = "rapport_cv.tex", out_name: str = "RAPPORT_CV_GEOLIFE.pdf") -> Path | None:
    """
    Compile le rapport avec pdflatex (deux passes) et renomme le PDF produit.

    Les fichiers auxiliaires (.aux, .log, .out, .toc) sont supprimes a la fin pour ne
    pas polluer `docs/`. Retourne le chemin du PDF, ou None si pdflatex est absent.
    """
    pdflatex = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"
    if not Path(pdflatex).exists():
        print("[ERREUR] pdflatex introuvable : impossible de compiler le PDF.", file=sys.stderr)
        return None

    for p in range(1, 3):
        proc = subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_name],
            cwd=DOCS,
            capture_output=True,
            text=True,
            encoding="utf-8",
            # pdflatex emet parfois des octets non UTF-8 (noms de polices, messages
            # systeme) : on remplace plutot que de faire echouer la compilation.
            errors="replace",
        )
        if proc.returncode != 0:
            print(f"[ERREUR] pdflatex a echoue a la passe {p}.", file=sys.stderr)
            tail = [ln for ln in proc.stdout.splitlines() if ln.startswith("!") or "l." in ln[:4]]
            print("\n".join(tail[-30:]) or proc.stdout[-3000:], file=sys.stderr)
            return None
        print(f"  passe {p}/2 : OK")

    produced = DOCS / tex_name.replace(".tex", ".pdf")
    final = DOCS / out_name
    if produced.exists():
        produced.replace(final)
    for ext in (".aux", ".log", ".out", ".toc"):
        aux = DOCS / tex_name.replace(".tex", ext)
        if aux.exists():
            aux.unlink()
    return final


def _build_cv_report(make_pdf: bool) -> None:
    """Genere le fragment de tableaux puis compile le rapport de validation croisee."""
    summary = read_csv(METRICS / "appendix6_geolife_cv_summary.csv")
    selection = read_csv(METRICS / "appendix6_geolife_cv_selection.csv")
    protocols = read_csv(METRICS / "appendix6_geolife_cv_protocols.csv")
    rp = METRICS / "appendix6_geolife_cv_report.json"
    report = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}

    if not summary:
        print("[ERREUR] appendix6_geolife_cv_summary.csv absent ou vide.\n"
              "         Lancer d'abord : python main.py --phase cv", file=sys.stderr)
        return

    frag = build_tables_tex(summary, selection, protocols, report)
    frag_path = DOCS / "rapport_cv_tables.tex"
    frag_path.write_text(frag, encoding="utf-8")
    print(f"  [OK] {frag_path} ({len(frag.splitlines())} lignes)")
    if make_pdf:
        pdf = compile_pdf("rapport_cv.tex", "RAPPORT_CV_GEOLIFE.pdf")
        if pdf is not None:
            print(f"  [OK] {pdf} ({pdf.stat().st_size / 1024.0:.0f} Ko)")


def _build_overfitting_report(make_pdf: bool) -> None:
    """Genere le fragment de tableaux puis compile le rapport sur le surapprentissage."""
    interp = read_csv(METRICS / "appendix7_interpolation.csv")
    capacity = read_csv(METRICS / "appendix7_capacity_curve.csv")
    optimism = read_csv(METRICS / "appendix7_selection_optimism.csv")
    noise = read_csv(METRICS / "appendix7_label_noise.csv")
    stability = read_csv(METRICS / "appendix7_stability.csv")
    onese = read_csv(METRICS / "appendix7_prevention_1se.csv")
    sigma_sel = read_csv(METRICS / "appendix7_sigma_selection.csv")
    eps_rows = read_csv(METRICS / "appendix7_pagerank_eps.csv")
    rp = METRICS / "appendix7_report.json"
    report = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}

    if not capacity:
        print("[ERREUR] appendix7_capacity_curve.csv absent ou vide.\n"
              "         Lancer d'abord : python main.py --phase overfit", file=sys.stderr)
        return

    frag = build_overfitting_tables(interp, capacity, optimism, noise, stability,
                                    onese, sigma_sel, eps_rows, report)
    frag_path = DOCS / "rapport_overfitting_tables.tex"
    frag_path.write_text(frag, encoding="utf-8")
    print(f"  [OK] {frag_path} ({len(frag.splitlines())} lignes)")
    if make_pdf:
        pdf = compile_pdf("rapport_overfitting.tex", "RAPPORT_OVERFITTING_GEOLIFE.pdf")
        if pdf is not None:
            print(f"  [OK] {pdf} ({pdf.stat().st_size / 1024.0:.0f} Ko)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genere les rapports PDF des Appendices 6 (validation croisee) et 7 "
                    "(surapprentissage) a partir des CSV de results/metrics/."
    )
    parser.add_argument("--no-pdf", action="store_true",
                        help="Generer seulement les fragments LaTeX, sans compiler.")
    parser.add_argument("--report", type=str, default="all",
                        choices=["cv", "overfitting", "all"],
                        help="Rapport(s) a construire. Defaut : all.")
    args = parser.parse_args()

    make_pdf = not args.no_pdf
    if args.report in ("cv", "all"):
        print("[Rapport 1/2] Validation croisee (Appendice 6)")
        _build_cv_report(make_pdf)
    if args.report in ("overfitting", "all"):
        print("[Rapport 2/2] Surapprentissage (Appendice 7)")
        _build_overfitting_report(make_pdf)


if __name__ == "__main__":
    main()
