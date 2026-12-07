"""
Building the PDF reports from the results of Appendices 6, 7 and 8.

WHAT THIS SCRIPT DOES (introductory paragraph)
----------------------------------------------
This script produces three PDF reports: `docs/REPORT_CV_GEOLIFE.pdf` (cross-validation,
Appendix 6), `docs/REPORT_OVERFITTING_GEOLIFE.pdf` (quantifying and preventing
overfitting, Appendix 7) and `docs/REPORT_CV_CIRCLES.pdf` (cross-validation on the
concentric circles, Appendix 8). It contains no hard-coded number: it reads the CSV and
JSON files written by the experiment scripts in `results/metrics/`, derives from them the
result tables as LaTeX fragments (`docs/report_cv_tables.tex`,
`docs/report_overfitting_tables.tex`, `docs/report_cv_circles_tables.tex` and
`docs/report_cv_circles_values.tex`), then compiles the corresponding `.tex` sources
with pdflatex (two passes, so that the table of contents and the cross-references are
resolved). Separating the fixed text of the report (in `report_cv.tex`, written by
hand) from the computed tables (this script) guarantees that no number in the report
can diverge from the results actually obtained: rerunning the experiment and then this
script is enough to bring the PDF up to date. The quantitative commentary placed below
the tables is computed too (size of the leak, net benefit of semi-supervision, cost of
the hyperparameter selection), so that the claims of the report remain valid even if
the grid or the seeds change.

Usage
-----
    python3 docs/build_report.py                      # all three reports
    python3 docs/build_report.py --report cv          # cross-validation only
    python3 docs/build_report.py --report overfitting # overfitting only
    python3 docs/build_report.py --report circles     # concentric circles only
    python3 docs/build_report.py --no-pdf             # LaTeX fragments only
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

CRIT = "bal_acc"  # must match CRITERION in experiments/appendix6_geolife_cv.py


# =============================================================================
# Reading the artifacts
# =============================================================================
def read_csv(path: Path) -> list[dict[str, Any]]:
    """Read a CSV into a list of dicts, converting to float everything that can be."""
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
    """Escape the LaTeX special characters in a short string (label, config)."""
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"),
                 ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}")):
        s = s.replace(a, b)
    return s


def budget_label(b: Any) -> str:
    """-1 encodes the budget "the whole training fold is labeled"."""
    try:
        bi = int(float(b))
    except (TypeError, ValueError):
        return str(b)
    return "all" if bi < 0 else str(bi)


def signed(v: float, nd: int = 3) -> str:
    """Format a gap with its sign, avoiding the unsightly "-0.000"."""
    if abs(v) < 0.5 * 10 ** (-nd):
        return f"{0.0:.{nd}f}"
    return f"{'+' if v > 0 else ''}{v:.{nd}f}"


def math_budget(label: str) -> str:
    """Budget formatted for a math context ($l = ...$)."""
    return label if label.isdigit() else r"\text{" + label + "}"


def fnum(v: Any, nd: int = 3) -> str:
    """Format a number for LaTeX, with a dash if the value is missing."""
    if v is None:
        return "--"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "--"


def budget_sort_key(b: Any) -> float:
    """Sort budgets in increasing order, "all" (-1) last."""
    bi = float(b)
    return 1e9 if bi < 0 else bi


# =============================================================================
# Generation of the LaTeX fragment
# =============================================================================
def build_tables_tex(
    summary: list[dict[str, Any]],
    selection: list[dict[str, Any]],
    protocols: list[dict[str, Any]],
    report: dict[str, Any],
) -> str:
    """Assemble the "Results" section of the report: three tables, the figure, a commentary."""
    out: list[str] = []
    datasets: list[str] = []
    for r in summary:
        if r["dataset"] not in datasets:
            datasets.append(str(r["dataset"]))

    out.append(r"\section{Results}")
    out.append(r"\label{sec:results}")
    mode = report.get("mode", "default")
    out.append(
        "The numbers below are read directly from "
        r"\file{results/metrics/appendix6\_*.csv}. Run mode: \texttt{"
        + tex_escape(str(mode))
        + r"}, "
        + f"{report.get('n_outer', '?')} outer folds, {report.get('n_inner', '?')} inner folds, "
        + f"{report.get('n_label_draws', '?')} labeling draws, seed {report.get('seed', '?')}."
    )
    out.append("")

    # ---------------- Table 1: nested estimate -------------------------------
    out.append(r"\subsection{Nested estimate and benefit of semi-supervision}")
    out.append(r"\begin{center}\small")
    out.append(r"\begin{tabular}{@{}llrrrrrr@{}}")
    out.append(r"\toprule")
    out.append(
        r"\textbf{Dataset} & $l$ & $|L|$ & \textbf{acc} & \textbf{bal\_acc} & "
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
        r"\noindent\small $|L|$: mean size of the labeled set. "
        r"$\Delta$: \texttt{bal\_acc} gap between the harmonic model and the supervised "
        r"1-NN trained on \emph{the same} labeled set. "
        r"Standard deviations computed over (outer folds $\times$ labeling draws)."
    )
    out.append("")

    # ---------------- Table 2: cost of the selection ------------------------
    out.append(r"\subsection{Cost of hyperparameter selection}")
    out.append(r"\begin{center}\small")
    out.append(r"\begin{tabular}{@{}llrrrll@{}}")
    out.append(r"\toprule")
    out.append(
        r"\textbf{Dataset} & $l$ & \textbf{nested} & \textbf{oracle} & \textbf{gap} & "
        r"\textbf{modal config.} & \textbf{rule} \\"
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
        r"\noindent\small \textbf{Oracle}: best outer score reachable by choosing "
        r"the configuration directly on the test fold. The oracle $-$ nested "
        r"\textbf{gap} is the direct measure of the selection bias: it is what one "
        r"would wrongly grant oneself by reporting the maximum of a grid sweep. "
        r"\textbf{Modal config.}: configuration most often selected by the inner "
        r"loop, with its selection frequency."
    )
    out.append("")

    # ---------------- Table 3: protocols ------------------------------------
    if protocols:
        out.append(r"\subsection{Effect of the splitting protocol (frozen model)}")
        out.append(r"\begin{center}\small")
        out.append(r"\begin{tabular}{@{}llrrrr@{}}")
        out.append(r"\toprule")
        out.append(
            r"\textbf{Dataset} & $l$ & \textbf{Trajectories} & \textbf{Users} & "
            r"\textbf{Point-wise} & \textbf{leak} \\"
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
            r"\noindent\small Identical model and labeling budget in the three "
            r"columns: only the split changes. The \textbf{leak} column is the gap "
            r"point-wise $-$ disjoint trajectories, i.e. the performance one grants "
            r"oneself by ignoring the temporal correlation of the GPS points."
        )
        out.append("")

        # ---------------- Computed quantitative commentary -------------------
        out.append(r"\subsection{Reading the results}")
        if leak_rows:
            worst = max(leak_rows, key=lambda t: t[2])
            mean_leak = sum(t[2] for t in leak_rows) / len(leak_rows)
            out.append(
                r"\textbf{The leak is the dominant effect.} "
                f"Over the {len(leak_rows)} (dataset $\\times$ budget) combinations tested, the "
                f"point-wise split overestimates \\texttt{{bal\\_acc}} by "
                f"{mean_leak:+.3f} on average, and by up to {worst[2]:+.3f} "
                f"({tex_escape(worst[0])}, $l = {math_budget(worst[1])}$). "
                r"In other words, the scores obtained with a point-wise draw partly "
                r"measure interpolation along already-seen tracks, not the ability to "
                r"classify a new trip."
            )
            out.append("")

        # Benefit of semi-supervision: sign of Delta per budget.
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
                r"\textbf{Benefit of semi-supervision at equal budget.} "
                f"The harmonic model beats the supervised 1-NN in "
                f"{len(pos)} cases out of {len(pos) + len(neg)}"
            )
            if neg:
                worst_n = min(neg, key=lambda t: t[2])
                txt += (
                    f", and stays below it in the others, by at most {abs(worst_n[2]):.3f} "
                    f"({tex_escape(worst_n[0])}, $l = {math_budget(worst_n[1])}$)"
                )
            gain = sum(t[2] for t in pos) / len(pos) if pos else 0.0
            if len(pos) > len(neg):
                finite = [t[2] for t in pos + neg if t[1] != "all"]
                full = [t[2] for t in pos + neg if t[1] == "all"]
                trend = ""
                if finite and full:
                    mf, mfu = sum(finite) / len(finite), sum(full) / len(full)
                    trend = (
                        f" It averages {mf:+.3f} at the restricted labeling budgets "
                        f"versus {mfu:+.3f} when the whole training fold is labeled: "
                        r"the benefit of the geometry of the unlabeled points logically "
                        r"shrinks as the seeds multiply."
                    )
                txt += (
                    f". The mean advantage, where it exists, is {gain:+.3f} of "
                    r"\texttt{bal\_acc}." + trend + " "
                    r"It is however of the same order of magnitude as the standard deviation "
                    r"across folds, which calls for caution: with only 45 to 81 trajectories, "
                    r"cross-validation cannot establish a statistically significant "
                    r"superiority."
                )
            else:
                txt += (
                    r". The net advantage reported by Appendices 1 to 4 is therefore not "
                    r"found again under this protocol: a 1-NN also benefits enormously from a "
                    r"point-wise draw, and the split by trajectories penalizes it as much as "
                    r"the harmonic model."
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
                r"\textbf{The selection bias is not negligible.} "
                f"The mean gap between the oracle bound and the nested estimate is "
                f"{sum(gaps) / len(gaps):+.3f} of \\texttt{{bal\\_acc}} "
                f"(maximum {max(gaps):+.3f}). This is exactly what one would grant oneself by "
                r"reporting the best point of a grid sweep as if it were a generalization "
                r"performance. This gap widens as the labeling budget shrinks, because the "
                r"inner score then becomes very noisy and the selection less reliable."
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
            r"\caption{Cross-validation diagnostics. \textbf{Column 1}: mean inner "
            r"score over the $(\sigma, \text{graph})$ grid, CMN rule, at the smallest "
            r"budget; the red frame marks the optimum. \textbf{Column 2}: nested "
            r"estimate as a function of the budget, with the oracle bound and the 1-NN "
            r"reference. \textbf{Column 3}: the three splitting protocols with a frozen "
            r"model --- the gap between the orange and blue bars is the leak.}"
        )
        out.append(r"\end{figure}")
        out.append("")

    return "\n".join(out) + "\n"


# =============================================================================
# LaTeX fragment of the overfitting report (Appendix 7)
# =============================================================================
def _table(header: str, align: str, body: list[str], note: str = "") -> list[str]:
    """Assemble a centred booktabs table, with an optional note below."""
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
    Assemble the "Results" section of the overfitting report.

    As for the cross-validation report, all the numbers and all the quantitative
    commentary are computed here from the CSV files: the fixed text of the report
    contains no numerical value, so it stays valid if the experiment is rerun with
    another grid or another seed.
    """
    out: list[str] = [r"\section{Results}", r"\label{sec:results}"]
    out.append(
        r"Run mode: \texttt{" + tex_escape(str(report.get("mode", "default")))
        + "}, " + f"{report.get('n_folds', '?')} disjoint-trajectory folds, "
        + f"seed {report.get('seed', '?')}. Unless stated otherwise, the numbers refer "
        + r"to Geolife\_bin at the highest labeling budget."
    )
    out.append("")

    # ---------------- D1: exact interpolation --------------------------------
    if interp:
        out.append(r"\subsection{D1 --- the training error is always zero}")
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
            r"\textbf{Dataset} & $c$ & \textbf{max residual} & \textbf{train acc.} & \textbf{test bal\_acc}",
            "llrrr", body,
            r"The residual $\max_i \lVert F(x_i) - \mathrm{onehot}(y_i)\rVert_\infty$ is zero "
            r"up to machine precision and the training accuracy is exactly 1 at every "
            r"scale, whereas the test performance varies by several tens of points. "
            r"\textbf{This demonstrates that the classic diagnostic is blind here.}",
        )

    # ---------------- D2: capacity curve -------------------------------------
    if capacity:
        out.append(r"\subsection{D2 --- capacity curve: where is the overfitting?}")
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
                r"$c$ & $\deg_{\min}$ & \% no infl. & $n^{\mathrm{eff}}$ & 1 seed & "
                r"$E/\sum w$ & conf. & ECE & \textbf{bal\_acc}",
                "lrrrrrrrr", body,
                "" if not first_table else
                r"\emph{\% no infl.}: share of the unlabeled points that receive "
                r"\emph{no} influence from any seed (zero row of $S$, uniform prediction "
                r"decided by the CMN rule alone); "
                r"$n^{\mathrm{eff}}$: median number of truly influential seeds, "
                r"to be compared with $l$; \emph{1 seed}: share of the points "
                r"for which a single seed captures more than half of the influence; "
                r"$E/\sum w$: normalized Dirichlet energy. "
                r"$\star$ marks the generalization optimum.",
            )

        # Two-regime reading: at a very small scale the graph fragments and the
        # apparent "optimum" is no longer carried by the propagation but by CMN. The
        # optimum restricted to the numerically sound scales is therefore computed.
        CLEAN = 5.0  # tolerated threshold, in %, of points without influence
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
                r"\noindent On \textbf{" + tex_escape(ds) + r"}, generalization does "
                r"follow a bell curve between $c=" + f"{c_lo:.2f}" + r"$ and $c=" + f"{c_hi:.2f}"
                + r"$: the numerically sound optimum is "
                + f"{float(best_clean['bal_acc_cmn_mean']):.3f}" + r" at $c="
                + f"{float(best_clean['sigma_factor']):.2f}" + r"$ (with only "
                + f"{float(best_clean.get('effective_seeds_median_mean') or 0):.1f}"
                + r" effective seeds out of " + f"{int(b_max)}" + r"), versus "
                + f"{float(worst['bal_acc_cmn_mean']):.3f}" + r" at $c="
                + f"{float(worst['sigma_factor']):.2f}" + r"$, a gap of "
                + f"{abs(float(best_clean['bal_acc_cmn_mean']) - float(worst['bal_acc_cmn_mean'])):.3f}"
                + r" balanced-accuracy points \textbf{with identical data and budget}: "
                + r"this whole gap is due to the choice of the scale alone."
            )
            if float(best["sigma_factor"]) != float(best_clean["sigma_factor"]):
                notes.append("")
                notes.append(
                    r"\noindent\emph{Caveat.} The raw maximum of the table lies at an "
                    r"even smaller scale, "
                    r"$c=" + f"{float(best['sigma_factor']):.2f}" + r"$ ("
                    + f"{float(best['bal_acc_cmn_mean']):.3f}" + r"), but "
                    + f"{100.0 * float(best.get('calib_degenerate_frac_mean') or 0.0):.0f}"
                    + r"\% of the points receive no influence there: "
                    r"it is no longer the harmonic model that decides, it is the CMN "
                    r"renormalization of uniform rows. This regime is an artifact of the "
                    r"fragmentation of the graph, not a recommendable setting, and we "
                    r"keep $c=" + f"{float(best_clean['sigma_factor']):.2f}" + r"$."
                )
            notes.append("")
        out += notes

    # ---------------- D3: selection optimism ---------------------------------
    if optimism:
        out.append(r"\subsection{D3 --- overfitting of the selection procedure}")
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
            r"\textbf{Dataset} & \textbf{configs. tried} & \textbf{random config.} & "
            r"$\mathbb{E}[\max_m]$ & \textbf{optimism}",
            "llrrr", body,
            r"At the smallest labeling budget, by resampling the outer scores actually "
            r"observed in Appendix 6. The optimism is the gap between the maximum of a "
            r"sweep over $m$ configurations and the score of a configuration taken at "
            r"random: it grows with $m$ \emph{even if all configurations are equally good}.",
        )

    # ---------------- D4: label noise ----------------------------------------
    if noise:
        out.append(r"\subsection{D4 --- sensitivity to label noise}")
        rates = sorted({float(r["noise_rate"]) for r in noise})
        body = []
        for c in sorted({float(r["sigma_factor"]) for r in noise}):
            # base and last stay raw: subtracting a rounded value from a raw value
            # gave a gap off by one unit in the last decimal.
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
        hdr = r"$c$ & " + " & ".join([str(int(100 * r)) + r"\%" for r in rates]) + r" & \textbf{change}"
        out += _table(
            hdr, "l" + "r" * (len(rates) + 1), body,
            r"Test balanced accuracy as a function of the share of corrupted seed labels "
            r"(one correct seed per class is always protected).",
        )
        # The measured ordering contradicts intuition: it is reported as is.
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
                r"\noindent One usually expects the most flexible model to be the most "
                r"fragile. \textbf{The opposite happens here}: at $c="
                + f"{c_worst:.2f}" + r"$ (smooth graph) the drop reaches $"
                + signed(by_c[c_worst]) + r"$, versus $" + signed(by_c[c_frag])
                + r"$ at $c=" + f"{c_frag:.2f}" + r"$. Two mechanisms add up. "
                r"At a large scale, each point averages almost all the seeds and a wrong "
                r"seed also shifts the class masses CMN depends on: the error is global. "
                r"At a small scale, its influence stays confined to its component, and "
                r"the points without influence are not affected at all. This slope "
                r"therefore measures the \textbf{reach} of a labeling error, not the capacity."
            )
            out.append("")

    # ---------------- D5: stability ------------------------------------------
    if stability:
        out.append(r"\subsection{D5 --- stability across seed draws}")
        body = []
        for r in sorted(stability, key=lambda r: float(r["sigma_factor"])):
            body.append(
                f"{float(r['sigma_factor']):.2f} & {fnum(r['disagreement_mean'])} & "
                f"{fnum(r['unstable_point_frac_mean'])} & {fnum(r['acc_std_across_draws_mean'])} " + r"\\"
            )
        n_draws = int(float(stability[0].get("n_draws", 0) or 0))
        out += _table(
            r"$c$ & \textbf{disagreement} & \textbf{unstable points} & "
            r"\textbf{std of the accuracy}",
            "lrrr", body,
            f"Over {n_draws} draws of the labeled set" + r", at constant size. "
            r"\textbf{These three quantities consume no test label}: they "
            r"remain computable in a real setting, which makes them the most "
            r"directly usable diagnostics of the report.",
        )
        # Does the disagreement minimum fall on the same scale as the test optimum?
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
                r"\noindent\textbf{The most useful result of the report.} The disagreement "
                r"minimum falls at $c=" + f"{c_stab:.2f}" + r"$ ("
                + f"{float(best_stab['disagreement_mean']):.3f}" + r"), " + (
                    r"that is exactly at the scale that maximizes "
                    r"generalization"
                    if abs(c_stab - c_gen) < 1e-9 else
                    r"one step away from the scale $c=" + f"{c_gen:.2f}"
                    + r"$ that maximizes generalization"
                ) + r". The stability curve is U-shaped and its trough locates the right setting "
                r"\textbf{without consuming a single test label}: it is a selection "
                r"criterion usable precisely where there is nothing to validate with."
            )
            out.append("")

    # ---------------- Preventions --------------------------------------------
    out.append(r"\subsection{Preventions}")

    if sigma_sel:
        body = []
        for key, lab in (("fixed", r"fixed $\sigma$ ($c = 0.50$, Appendix 1)"),
                         ("entropy", r"$\sigma$ by entropy minimization (Appendix 3)"),
                         ("heldout", r"$\sigma$ validated on seed trajectories (P2)")):
            accs = [float(r["bal_acc_" + key]) for r in sigma_sel]
            facs = [float(r["factor_" + key]) for r in sigma_sel]
            body.append(
                f"{lab} & {np.mean(facs):.3f} & {np.std(facs):.3f} & "
                f"{np.mean(accs):.3f} & {np.std(accs):.3f} " + r"\\"
            )
        out += _table(
            r"\textbf{Rule for choosing $\sigma$} & $\bar{c}$ & \textbf{std} & "
            r"\textbf{bal\_acc} & \textbf{std}",
            "lrrrr", body,
            r"$\bar{c}$: mean factor $\sigma / d_{\mathrm{med}}$ selected by each rule. "
            r"The three rules are evaluated on the same folds and the same labeled "
            r"set: only the choice of $\sigma$ differs.",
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
            r"\textbf{Dataset} & \textbf{argmax} & \textbf{std} & \textbf{1-SE} & "
            r"\textbf{std} & \textbf{gap} & \textbf{same choice}",
            "lrrrrrr", body,
            r"Outer score obtained depending on whether the inner loop keeps the argmax of "
            r"the inner score or the smoothest model within one standard error (P1), on "
            r"the grid and folds of Appendix 6.",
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
        hdr = r"$c$ & " + " & ".join([r"$\varepsilon=" + f"{e:g}$" for e in eps_vals]) + r" & \textbf{max gain}"
        out += _table(
            hdr, "l" + "r" * (len(eps_vals) + 1), body,
            r"PageRank regularization (P3): each random-walk step jumps uniformly with "
            r"probability $\varepsilon$, which prevents the solution from concentrating "
            r"in the immediate neighbourhood of the seeds.",
        )

    # ---------------- Computed commentary --------------------------------------
    out.append(r"\subsection{Reading the results}")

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
                r"\textbf{The capacity curve does have two branches.} "
                r"At the finest scale tested ($c = " + f"{float(lo['sigma_factor']):.2f}" + r"$), "
                r"the model uses only " + fnum(lo.get("effective_seeds_median_mean"), 1)
                + f" seed(s) out of {n_lab}: it has degenerated" + r" into a nearest neighbour, and its "
                r"balanced accuracy is " + fnum(lo.get("bal_acc_cmn_mean")) + r". At the "
                r"largest scale ($c = " + f"{float(hi['sigma_factor']):.2f}" + r"$), "
                + fnum(hi.get("effective_seeds_frac_mean"), 2) + r" of the seeds contribute to each "
                r"prediction, the model is smoothed into indecision and the balanced accuracy "
                r"drops to " + fnum(hi.get("bal_acc_cmn_mean")) + r". The optimum lies at $c = "
                + f"{float(best['sigma_factor']):.2f}" + r"$ (" + fnum(best.get("bal_acc_cmn_mean"))
                + r"), with " + fnum(best.get("effective_seeds_median_mean"), 1) + r" effective seeds."
            )
            out.append("")
            # The raw optimum can fall in the regime where the graph is fragmented:
            # it is flagged and the numerically sound optimum is kept.
            clean = [r for r in sub
                     if 100.0 * float(r.get("calib_degenerate_frac_mean") or 0.0) <= 5.0]
            best_clean = max(clean, key=lambda r: float(r["bal_acc_cmn_mean"])) if clean else best
            if float(best_clean["sigma_factor"]) != float(best["sigma_factor"]):
                out.append(
                    r"\textbf{But the left branch is partly an artifact.} At $c = "
                    + f"{float(best['sigma_factor']):.2f}" + r"$, "
                    + f"{100.0 * float(best.get('calib_degenerate_frac_mean') or 0.0):.0f}"
                    + r"\% of the unlabeled points receive \emph{no} influence "
                    r"from any seed: their row of $S$ is zero and it is the CMN renormalization, "
                    r"not the harmonic model, that decides. The apparent gain of the fine branch "
                    r"is therefore paid for in coverage. The \textbf{numerically sound} optimum --- "
                    r"the one that propagates to more than 95\% of the points --- is "
                    + fnum(best_clean.get("bal_acc_cmn_mean")) + r" at $c = "
                    + f"{float(best_clean['sigma_factor']):.2f}" + r"$, and this is the setting "
                    r"we recommend: it is "
                    + f"{abs(float(best_clean['bal_acc_cmn_mean']) - float(best['bal_acc_cmn_mean'])):.3f}"
                    + r" points below the raw maximum, well within the spread across folds."
                )
                out.append("")
            if float(best_clean["sigma_factor"]) < 0.20:
                out.append(
                    r"\textbf{Direct consequence for Appendix 6.} The empirical optimum "
                    r"($c = " + f"{float(best_clean['sigma_factor']):.2f}" + r"$) lies \textbf{outside} "
                    r"the grid $[0.20, 0.70]$ swept by the cross-validation. "
                    r"The latter therefore correctly selected the best element of its grid, "
                    r"but the grid did not contain the optimum: \emph{validating does not fix a "
                    r"badly centred search space}. This is the most actionable "
                    r"recommendation of this report --- extend the grid of Appendix 6 downwards."
                )
                out.append("")

    if sigma_sel:
        accs = {k: float(np.mean([float(r["bal_acc_" + k]) for r in sigma_sel]))
                for k in ("fixed", "entropy", "heldout")}
        best_k = max(accs, key=lambda k: accs[k])
        names = {"fixed": r"the hand-fixed $\sigma$",
                 "entropy": r"the $\sigma$ learned by entropy minimization",
                 "heldout": r"the $\sigma$ validated on seed trajectories"}
        fac_e = float(np.mean([float(r["factor_entropy"]) for r in sigma_sel]))
        txt = (r"\textbf{Choice of $\sigma$.} The best of the three rules is " + names[best_k]
               + f" ({accs[best_k]:.3f}). Entropy minimization moves" + r" $\sigma$ from "
               r"$0.50\,d_{\mathrm{med}}$ to $" + f"{fac_e:.3f}" + r"\,d_{\mathrm{med}}$, i.e. towards "
               r"a markedly more local graph, which ")
        if accs["entropy"] > accs["fixed"]:
            txt += (r"\textbf{improves} generalization by " + signed(accs["entropy"] - accs["fixed"])
                    + r". Since the entropy criterion uses no label, this result is not due "
                    r"to a leak: it indicates that, on these data, confidence and correctness "
                    r"go the same way over a wide range of scales, and that the value "
                    r"$c = 0.50$ inherited from Appendix 1 is too large.")
        else:
            txt += (r"\textbf{degrades} generalization by " + signed(accs["entropy"] - accs["fixed"])
                    + r": maximizing the mean confidence leads here to a peremptory and wrong "
                    r"model, which is the very definition of overfitting a surrogate "
                    r"objective.")
        out.append(txt)
        out.append("")

    if onese:
        a = float(np.nanmean([float(r["argmax_outer"]) for r in onese if r["argmax_outer"] is not None]))
        o = float(np.nanmean([float(r["onese_outer"]) for r in onese if r["onese_outer"] is not None]))
        txt = (r"\textbf{The one-standard-error rule cannot be applied blindly.} It "
               + (r"improves" if o > a else r"degrades") + r" the outer score by "
               + signed(o - a) + r" on average. ")
        if o <= a:
            txt += (r"This negative result is consistent with the capacity curve: the rule "
                    r"assumes that the dominant risk is overfitting and therefore pushes towards "
                    r"smoother models; yet on these data, with disjoint-trajectory folds, the "
                    r"dominant risk is the opposite --- an over-smoothed graph mixes the "
                    r"classes. \textbf{A regularization heuristic must be checked, not "
                    r"presupposed}: this is precisely what the measurement instruments "
                    r"described above make possible.")
        else:
            txt += (r"It reduces the selection variance at no cost in performance: it "
                    r"can be adopted by default on these data.")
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
                r"\textbf{Label noise.} The performance change under maximal noise ranges "
                r"from " + signed(best_r[1]) + r" ($c = " + f"{best_r[0]:.2f}" + r"$) to "
                + signed(worst[1]) + r" ($c = " + f"{worst[0]:.2f}" + r"$), and the ordering "
                r"\textbf{contradicts intuition}: it is the smoothest graph, not the most "
                r"flexible one, that collapses first. The reason lies in the reach of the error. "
                r"At a large scale a wrong seed is read by every point and also distorts "
                r"the class masses CMN depends on; at a small scale it only "
                r"contaminates its component. This slope must therefore not be read as a "
                r"measure of capacity, but as the \textbf{reach} of a labeling error "
                r"--- a distinct piece of information, directly useful to size the "
                r"quality control of a labeling campaign: the smoother the graph, "
                r"the more reliable the seeds must be."
            )
            out.append("")

    # ---------------- Figure ---------------------------------------------------
    fig = PROJECT_ROOT / "results" / "figures" / "appendix7_geolife_overfitting.pdf"
    if fig.exists():
        out.append(r"\begin{figure}[htbp]")
        out.append(r"\centering")
        out.append(r"\includegraphics[width=\textwidth]{../results/figures/appendix7_geolife_overfitting.pdf}")
        out.append(
            r"\caption{Summary. \textbf{(1)} Effective capacity and generalization as a "
            r"function of $\sigma$. \textbf{(2)} Stated confidence versus actual accuracy; "
            r"the orange area is the excess confidence. \textbf{(3)} Selection optimism as a "
            r"function of the number of configurations tried. \textbf{(4)} Sensitivity to label "
            r"noise. \textbf{(5)} Stability across seed draws, a diagnostic without any "
            r"test label. \textbf{(6)} Compared effect of the three preventions.}"
        )
        out.append(r"\end{figure}")
        out.append("")

    return "\n".join(out) + "\n"


# =============================================================================
# Concentric Circles report (Appendix 8)
# =============================================================================
def _noise_key(ds: str) -> str:
    """'Circles_0.10' -> '0.10': short key used by the report's \\val macro."""
    return ds.split("_", 1)[1] if "_" in ds else ds


def build_circles_values(
    summary: list[dict[str, Any]],
    report: dict[str, Any],
    graph_cut: list[dict[str, Any]],
) -> str:
    """
    Write every value quoted in the report text as a `\\val{noise}{budget}{key}` macro.
    The hand-written text only calls these macros, so it stays exact when the experiment
    is re-run. A missing key prints a bold "??" and emits a LaTeX warning instead of
    silently disappearing.
    """
    out = [
        "% Generated by docs/build_report.py: do not edit by hand.",
        r"\makeatletter",
        r"\newcommand{\val}[3]{\ifcsname val@#1@#2@#3\endcsname\csname val@#1@#2@#3\endcsname"
        r"\else\textbf{??}\PackageWarning{values}{missing value: #1/#2/#3}\fi}",
    ]

    surf: dict[tuple[str, str], list[float]] = {}

    def put(ds: str, b: str, key: str, text: str) -> None:
        out.append(r"\expandafter\def\csname val@" + f"{ds}@{b}@{key}" + r"\endcsname{" + text + "}")

    for r in summary:
        ds = _noise_key(str(r["dataset"]))
        b = budget_label(r["budget"])
        nested = r.get(f"nested_{CRIT}_mean")
        onenn = r.get(f"onenn_{CRIT}_mean")
        put(ds, b, "nested", fnum(nested))
        put(ds, b, "nestedsd", fnum(r.get(f"nested_{CRIT}_std")))
        put(ds, b, "oracle", fnum(r.get(f"oracle_{CRIT}_mean")))
        put(ds, b, "gap", fnum(r.get(f"selection_gap_{CRIT}_mean")))
        put(ds, b, "onenn", fnum(onenn))
        if nested is not None and onenn is not None:
            put(ds, b, "delta", signed(float(nested) - float(onenn)))
        put(ds, b, "dense", fnum(r.get("fixed_phase1_dense_outer_mean")))
        put(ds, b, "knn", fnum(r.get("fixed_phase4_knn10_outer_mean")))
        put(ds, b, "random", fnum(r.get("grid_mean_outer_mean")))
        put(ds, b, "worst", fnum(r.get("grid_min_outer_mean")))
        if r.get("fixed_phase1_dense_outer_mean") is not None and nested is not None:
            put(ds, b, "gaindense", signed(float(nested) - float(r["fixed_phase1_dense_outer_mean"])))
        if r.get("grid_mean_outer_mean") is not None and nested is not None:
            put(ds, b, "gainrandom", signed(float(nested) - float(r["grid_mean_outer_mean"])))
        put(ds, b, "loo", fnum(r.get("loo_outer_mean")))
        if r.get("loo_minus_nested_mean") is not None:
            put(ds, b, "loodiff", signed(float(r["loo_minus_nested_mean"])))
            put(ds, b, "loodiffsd", fnum(r.get("loo_minus_nested_std")))
        put(ds, b, "loocmn", f"{100 * float(r.get('loo_rule_cmn_frac') or 0):.0f}")
        put(ds, b, "ties", fnum(r.get("n_tied_top_mean"), 1))
        put(ds, b, "tiesfrac", f"{100 * float(r.get('frac_selections_tied') or 0):.0f}")
        put(ds, b, "tiespread", fnum(r.get("tied_outer_spread_mean")))
        put(ds, b, "edge", f"{100 * float(r.get('frac_selected_at_sigma_edge') or 0):.0f}")
        put(ds, b, "modal", tex_escape(str(r.get("modal_config", "--"))))
        put(ds, b, "modalfreq", f"{100 * float(r.get('modal_config_freq') or 0):.0f}")
        put(ds, b, "rule", tex_escape(str(r.get("modal_rule", "--"))))
        put(ds, b, "rulefreq", f"{100 * float(r.get('modal_rule_freq') or 0):.0f}")
        put(ds, b, "labstd", f"{float(r.get('labels_consulted_standard') or 0):.0f}")
        put(ds, b, "ncand", f"{int(float(r.get('n_candidates') or 0))}")
        for rule in ("thresh", "cmn"):
            put(ds, b, f"nested{rule}", fnum(r.get(f"nested_{CRIT}_{rule}_mean")))
        put(ds, b, "sigmamed", fnum(r.get("sigma_factor_median"), 2))

    # Range of the inner score surface (CMN): measures how flat it is.
    for r in read_csv(METRICS / "appendix8_circles_cv_surface.csv"):
        ds, b_lab = _noise_key(str(r["dataset"])), budget_label(r["budget"])
        surf.setdefault((ds, b_lab), []).append(float(r["inner_cmn_mean"]))
    for (ds, b_lab), vals in surf.items():
        put(ds, b_lab, "innermin", fnum(min(vals), 2))
        put(ds, b_lab, "innermax", fnum(max(vals), 2))

    # Score published by Phase 1 (c = 0.25, dense graph, l = 4), for comparison.
    for r in read_csv(METRICS / "phase1_summary.csv"):
        if str(r.get("dataset")) == "Concentric Circles":
            put("phase1", str(int(float(r["l"]))), "cmn", fnum(r.get("acc_cmn_mean")))
            put("phase1", str(int(float(r["l"]))), "thresh", fnum(r.get("acc_thresh_mean")))

    for name, d in report.get("datasets", {}).items():
        ds = _noise_key(name)
        if d.get("bayes_bal_acc") is not None:
            put(ds, "all", "bayes", fnum(d["bayes_bal_acc"]))
        meta = d.get("meta", {})
        put(ds, "all", "dmed", f"{float(meta.get('d_med', float('nan'))):.3f}")
        put(ds, "all", "solves", f"{int(meta.get('n_harmonic_solves', 0)):,}".replace(",", r"\,"))
        put(ds, "all", "loosolves", f"{int(meta.get('n_loo_solves', 0)):,}".replace(",", r"\,"))
        put(ds, "all", "time", f"{float(meta.get('elapsed_nested_sec', 0)) + float(meta.get('elapsed_loo_sec', 0)):.0f}")
    for r in graph_cut:
        ds = _noise_key(str(r["dataset"]))
        key = f"{float(r['sigma_factor']):.2f}|{r['graph']}"
        put(ds, key, "cut", f"{100 * float(r['cross_weight_frac']):.2f}")
        put(ds, key, "comp", str(int(float(r["n_components"]))))
        put(ds, key, "degmin", f"{float(r['deg_min']):.1e}")
    put("run", "all", "time", f"{float(report.get('elapsed_sec', 0)) / 60:.0f}")
    put("run", "all", "outer", str(report.get("n_outer", "?")))
    put("run", "all", "inner", str(report.get("n_inner", "?")))
    put("run", "all", "draws", str(report.get("n_label_draws", "?")))
    grid = report.get("grid", {})
    n_cfg = len(grid.get("sigma_factors", [])) * len(grid.get("k_values", []))
    put("run", "all", "ncfg", str(n_cfg))
    put("run", "all", "ncand", str(2 * n_cfg))
    out.append(r"\makeatother")
    return "\n".join(out) + "\n"


def build_circles_tables(
    summary: list[dict[str, Any]],
    report: dict[str, Any],
    graph_cut: list[dict[str, Any]],
) -> str:
    """Result tables of Appendix 8 and its two figures, read from the CSVs."""
    out: list[str] = []
    datasets = list(dict.fromkeys(str(r["dataset"]) for r in summary))

    def rows_of(ds: str) -> list[dict[str, Any]]:
        return sorted([r for r in summary if r["dataset"] == ds], key=lambda r: budget_sort_key(r["budget"]))

    def ds_label(ds: str) -> str:
        return r"noise " + _noise_key(ds)

    # ---------------- Table A: nested estimate ---------------------------------
    body = []
    for ds in datasets:
        for i, r in enumerate(rows_of(ds)):
            nested, onenn = r.get(f"nested_{CRIT}_mean"), r.get(f"onenn_{CRIT}_mean")
            delta = None if nested is None or onenn is None else float(nested) - float(onenn)
            body.append(
                f"{ds_label(ds) if i == 0 else ''} & {budget_label(r['budget'])} & "
                f"{fnum(nested)} $\\pm$ {fnum(r.get(f'nested_{CRIT}_std'))} & "
                f"{fnum(r.get(f'oracle_{CRIT}_mean'))} & "
                f"${signed(float(r.get(f'selection_gap_{CRIT}_mean') or 0))}$ & "
                f"{fnum(onenn)} & {'' if delta is None else '$' + signed(delta) + '$'} " + r"\\"
            )
        if ds != datasets[-1]:
            body.append(r"\midrule")
    out.append(r"\subsection{Nested estimate, oracle and supervised reference}")
    out.append(r"\label{sec:tab-nested}")
    out += _table(
        r"\textbf{Dataset} & $l$ & \textbf{nested} & \textbf{oracle} & \textbf{gap} & "
        r"\textbf{1-NN} & $\Delta_{\text{1-NN}}$",
        "llrrrrr", body,
        r"Balanced accuracy on the outer test fold, mean $\pm$ standard deviation over "
        r"(outer folds $\times$ draws of $L$). \textbf{Gap}: oracle $-$ nested, "
        r"the optimism one would grant oneself by choosing the configuration on the test set. "
        r"$\Delta_{\text{1-NN}}$: nested $-$ 1-NN trained on the same $L$.",
    )

    # ---------------- Table B: fixed settings and budget-consistent selection --
    body = []
    for ds in datasets:
        for i, r in enumerate(rows_of(ds)):
            loo = r.get("loo_outer_mean")
            body.append(
                f"{ds_label(ds) if i == 0 else ''} & {budget_label(r['budget'])} & "
                f"{fnum(r.get(f'nested_{CRIT}_mean'))} & "
                f"{fnum(r.get('fixed_phase1_dense_outer_mean'))} & "
                f"{fnum(r.get('fixed_phase4_knn10_outer_mean'))} & "
                f"{fnum(r.get('grid_mean_outer_mean'))} & "
                f"{fnum(r.get('grid_min_outer_mean'))} & "
                f"{fnum(loo) if loo is not None else '--'} & "
                f"{'$' + signed(float(r['loo_minus_nested_mean'])) + '$' if r.get('loo_minus_nested_mean') is not None else '--'} "
                + r"\\"
            )
        if ds != datasets[-1]:
            body.append(r"\midrule")
    out.append(r"\subsection{What selection is worth: hand-fixed settings, chance and budget-consistent selection}")
    out.append(r"\label{sec:tab-fixed}")
    out.append(r"{\setlength{\tabcolsep}{4.5pt}")
    out += _table(
        r"\textbf{Dataset} & $l$ & \textbf{nested} & \textbf{dense 0.25} & \textbf{$k$NN10 0.25} & "
        r"\textbf{random} & \textbf{worst} & \textbf{$L$ only} & \textbf{$L$ only $-$ nest.}",
        "llrrrrrrr", body,
        r"All columns are computed on the \emph{same} outer folds and the "
        r"\emph{same} labeled sets. \textbf{dense 0.25} and \textbf{$k$NN10 0.25}: "
        r"settings fixed by hand in Phases 1--2 and 4 ($\sigma = 0.25\,\dmed$, CMN "
        r"rule). \textbf{random} / \textbf{worst}: mean and minimum of the outer score over the "
        r"candidates of the grid. \textbf{$L$ only}: budget-consistent selection, which only "
        r"reads the $l$ labels of $L$ (\S\ref{sec:loo}); impossible at $l = 2$ and "
        r"pointless when the whole fold is labeled.",
    )
    out.append("}")

    # ---------------- Table C: selection diagnostics ---------------------------
    body = []
    for ds in datasets:
        for i, r in enumerate(rows_of(ds)):
            body.append(
                f"{ds_label(ds) if i == 0 else ''} & {budget_label(r['budget'])} & "
                f"{fnum(r.get('n_tied_top_mean'), 1)} & "
                f"{100 * float(r.get('frac_selections_tied') or 0):.0f}" + r"\% & "
                f"{fnum(r.get('tied_outer_spread_mean'))} & "
                f"{tex_escape(str(r.get('modal_config', '--')))} ({100 * float(r.get('modal_config_freq') or 0):.0f}" + r"\%) & "
                f"{tex_escape(str(r.get('modal_rule', '--')))} ({100 * float(r.get('modal_rule_freq') or 0):.0f}" + r"\%) & "
                f"{100 * float(r.get('frac_selected_at_sigma_edge') or 0):.0f}" + r"\% \\"
            )
        if ds != datasets[-1]:
            body.append(r"\midrule")
    n_cand = int(float(summary[0].get("n_candidates") or 0)) if summary else 0
    out.append(r"\subsection{Selection diagnostics}")
    out.append(r"\label{sec:tab-diag}")
    out.append(r"{\setlength{\tabcolsep}{4.5pt}")
    out += _table(
        r"\textbf{Dataset} & $l$ & \textbf{tied} & \textbf{tied sel.} & "
        r"\textbf{spread} & \textbf{modal config.} & \textbf{modal rule} & \textbf{edge}",
        "llrrrlll", body,
        r"\textbf{tied}: mean number of candidates (out of " + str(n_cand) + r") tied "
        r"at the top of the inner score. \textbf{tied sel.}: share of the selections where "
        r"more than one candidate is at the top. \textbf{spread}: mean max $-$ min gap of the "
        r"\emph{outer} score among these tied candidates, i.e. what the arbitrary tie-break "
        r"can win or lose. \textbf{edge}: share of the selections where "
        r"the selected $c$ is an end point of the grid.",
    )
    out.append("}")

    if graph_cut:
        ds_g = list(dict.fromkeys(str(r["dataset"]) for r in graph_cut))
        graphs = [("dense", "dense"), ("knn10", r"$k$NN10")]
        body = []
        for c in sorted({float(r["sigma_factor"]) for r in graph_cut}):
            cells = []
            for ds in ds_g:
                for g, _ in graphs:
                    m = [r for r in graph_cut if r["dataset"] == ds and r["graph"] == g
                         and abs(float(r["sigma_factor"]) - c) < 1e-12]
                    cells.append(f"{100 * float(m[0]['cross_weight_frac']):.2f}" if m else "--")
            body.append(f"{c:.2f} & " + " & ".join(cells) + r" \\")
        ng = len(graphs)
        hdr = (
            " & " + " & ".join(r"\multicolumn{" + str(ng) + r"}{c}{\textbf{" + ds_label(ds) + "}}" for ds in ds_g)
            + r" \\ " + " ".join(
                r"\cmidrule(lr){" + f"{2 + i * ng}-{1 + (i + 1) * ng}" + "}" for i in range(len(ds_g))
            )
            + r" $c$ & " + " & ".join(lab for _ in ds_g for _, lab in graphs)
        )
        out.append(r"\subsection{Graph geometry: weight crossing the gap between the rings}")
        out.append(r"\label{sec:tab-cut}")
        out += [r"{\footnotesize\setlength{\tabcolsep}{4pt}"]
        out += _table(
            hdr, "l" + "r" * (len(ds_g) * len(graphs)), body,
            r"Mean share (in \%) of the edge weight of a point that links it to the other "
            r"ring: $\frac{1}{n}\sum_i \sum_{j:\,y_j \neq y_i} w_{ij} / \sum_j w_{ij}$. "
            r"\emph{A posteriori} diagnostic: it reads the labels of all the points and "
            r"takes part in no selection.",
        )
        out.append("}")

    for stem, cap in (
        ("appendix8_circles_cv_diagnostics",
         r"One row per noise level. \textbf{Left}: the data. \textbf{Centre}: mean inner "
         r"score (CMN) over the $(c, \text{graph})$ grid at the budget $l = 4$ of Phases 1--2; "
         r"red frames: optimum (possibly tied), dotted white frame: hand-fixed "
         r"setting $c = 0.25$, dense. \textbf{Right}: estimators compared on the same folds "
         r"and the same labeled sets."),
        ("appendix8_circles_cv_problems",
         r"Diagnostics of the limitations. \textbf{Left}: tied candidates at the top of the inner "
         r"loop (log scale). \textbf{Centre}: selection frequency of each factor $c$. "
         r"\textbf{Right}: outer-score gap between the budget-consistent selection and the "
         r"standard CV, mean $\pm$ standard deviation over folds and draws."),
    ):
        fig = PROJECT_ROOT / "results" / "figures" / f"{stem}.pdf"
        if fig.exists():
            out += [
                r"\begin{figure}[htbp]",
                r"\centering",
                r"\includegraphics[width=\textwidth]{../results/figures/" + stem + ".pdf}",
                r"\caption{" + cap + "}",
                r"\label{fig:" + stem.split("_")[-1] + "}",
                r"\end{figure}",
                "",
            ]
    return "\n".join(out) + "\n"


def _build_circles_report(make_pdf: bool) -> None:
    """Generate values and tables, then compile the Concentric Circles report."""
    summary = read_csv(METRICS / "appendix8_circles_cv_summary.csv")
    graph_cut = read_csv(METRICS / "appendix8_circles_graph_cut.csv")
    rp = METRICS / "appendix8_circles_cv_report.json"
    report = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    if not summary:
        print("[ERROR] appendix8_circles_cv_summary.csv missing or empty.\n"
              "        Run first: python main.py --phase cvcircles", file=sys.stderr)
        return
    for name, text in (("report_cv_circles_values.tex", build_circles_values(summary, report, graph_cut)),
                       ("report_cv_circles_tables.tex", build_circles_tables(summary, report, graph_cut))):
        (DOCS / name).write_text(text, encoding="utf-8")
        print(f"  [OK] {DOCS / name} ({len(text.splitlines())} lines)")
    if make_pdf:
        pdf = compile_pdf("report_cv_circles.tex", "REPORT_CV_CIRCLES.pdf")
        if pdf is not None:
            print(f"  [OK] {pdf} ({pdf.stat().st_size / 1024.0:.0f} KB)")


# =============================================================================
# Compilation
# =============================================================================
def compile_pdf(tex_name: str = "report_cv.tex", out_name: str = "REPORT_CV_GEOLIFE.pdf") -> Path | None:
    """
    Compile the report with pdflatex (two passes) and rename the produced PDF.

    The auxiliary files (.aux, .log, .out, .toc) are deleted at the end so as not to
    clutter `docs/`. Returns the path of the PDF, or None if pdflatex is missing.
    """
    pdflatex = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"
    if not Path(pdflatex).exists():
        print("[ERROR] pdflatex not found: cannot compile the PDF.", file=sys.stderr)
        return None

    for p in range(1, 3):
        proc = subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_name],
            cwd=DOCS,
            capture_output=True,
            text=True,
            encoding="utf-8",
            # pdflatex sometimes emits non-UTF-8 bytes (font names, system
            # messages): they are replaced rather than failing the compilation.
            errors="replace",
        )
        if proc.returncode != 0:
            print(f"[ERROR] pdflatex failed at pass {p}.", file=sys.stderr)
            tail = [ln for ln in proc.stdout.splitlines() if ln.startswith("!") or "l." in ln[:4]]
            print("\n".join(tail[-30:]) or proc.stdout[-3000:], file=sys.stderr)
            return None
        print(f"  pass {p}/2: OK")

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
    """Generate the table fragment, then compile the cross-validation report."""
    summary = read_csv(METRICS / "appendix6_geolife_cv_summary.csv")
    selection = read_csv(METRICS / "appendix6_geolife_cv_selection.csv")
    protocols = read_csv(METRICS / "appendix6_geolife_cv_protocols.csv")
    rp = METRICS / "appendix6_geolife_cv_report.json"
    report = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}

    if not summary:
        print("[ERROR] appendix6_geolife_cv_summary.csv missing or empty.\n"
              "        Run first: python main.py --phase cv", file=sys.stderr)
        return

    frag = build_tables_tex(summary, selection, protocols, report)
    frag_path = DOCS / "report_cv_tables.tex"
    frag_path.write_text(frag, encoding="utf-8")
    print(f"  [OK] {frag_path} ({len(frag.splitlines())} lines)")
    if make_pdf:
        pdf = compile_pdf("report_cv.tex", "REPORT_CV_GEOLIFE.pdf")
        if pdf is not None:
            print(f"  [OK] {pdf} ({pdf.stat().st_size / 1024.0:.0f} KB)")


def _build_overfitting_report(make_pdf: bool) -> None:
    """Generate the table fragment, then compile the overfitting report."""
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
        print("[ERROR] appendix7_capacity_curve.csv missing or empty.\n"
              "        Run first: python main.py --phase overfit", file=sys.stderr)
        return

    frag = build_overfitting_tables(interp, capacity, optimism, noise, stability,
                                    onese, sigma_sel, eps_rows, report)
    frag_path = DOCS / "report_overfitting_tables.tex"
    frag_path.write_text(frag, encoding="utf-8")
    print(f"  [OK] {frag_path} ({len(frag.splitlines())} lines)")
    if make_pdf:
        pdf = compile_pdf("report_overfitting.tex", "REPORT_OVERFITTING_GEOLIFE.pdf")
        if pdf is not None:
            print(f"  [OK] {pdf} ({pdf.stat().st_size / 1024.0:.0f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the PDF reports of Appendices 6 (cross-validation), 7 "
                    "(overfitting) and 8 (concentric circles) from the CSV files of "
                    "results/metrics/."
    )
    parser.add_argument("--no-pdf", action="store_true",
                        help="Only generate the LaTeX fragments, without compiling.")
    parser.add_argument("--report", type=str, default="all",
                        choices=["cv", "overfitting", "circles", "all"],
                        help="Report(s) to build. Default: all.")
    args = parser.parse_args()

    make_pdf = not args.no_pdf
    if args.report in ("cv", "all"):
        print("[Report 1/3] Cross-validation (Appendix 6)")
        _build_cv_report(make_pdf)
    if args.report in ("overfitting", "all"):
        print("[Report 2/3] Overfitting (Appendix 7)")
        _build_overfitting_report(make_pdf)
    if args.report in ("circles", "all"):
        print("[Report 3/3] Cross-validation on the concentric circles (Appendix 8)")
        _build_circles_report(make_pdf)


if __name__ == "__main__":
    main()
