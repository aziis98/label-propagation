"""Publish local results/ to a single-commit orphan 'results' branch with a generated README gallery.

Usage:
    uv run python scripts/publish_results.py [--no-push] [--branch results] [--remote origin]
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

SECTIONS: list[tuple[str, str, tuple[str, ...]]] = [
    ("phase1", "Phase 1 — Binary Benchmark (Thresh vs CMN)", ("phase1_",)),
    ("phase2", "Phase 2 — Joint (l, u) Sensitivity & 1-NN Baseline", ("phase2_",)),
    ("phase3", "Phase 3 — Scale Selection & Anisotropic Learning (MNIST)", ("phase3_",)),
    ("phase4", "Phase 4 — Sparse k-NN Graphs (Toy 2D)", ("phase4_",)),
    ("phase5", "Phase 5 — Multiclass 10-Digit MNIST", ("phase5_",)),
    ("phase6", "Phase 6 — Harmonic Diffusion vs Local Averaging (NW & k-NN)", ("phase6_",)),
    ("phase7", "Phase 7 — 10-Class MNIST Sigma Optimization & Digit Graph", ("phase7_",)),
    ("phase8", "Phase 8 — MNIST_bin (l, u) Grid with Sigma Optimization", ("phase8_",)),
    ("phase9", "Phase 9 — Balanced MNIST Slide Comparison (n=2048)", ("phase9_",)),
    ("phase10", "Phase 10 — Nadaraya-Watson LOOCV Bandwidth Selection", ("phase10_",)),
    ("appendix0", "Appendix 0 & 0-bis — Geolife Data Prep & Anti-Leakage EDA", ("appendix0_", "appendix0b_")),
    ("appendix1", "Appendix 1 — Geolife Binary Benchmark", ("appendix1_",)),
    ("appendix2", "Appendix 2 — Geolife Joint (l, u) Sensitivity", ("appendix2_",)),
    ("appendix3", "Appendix 3 — Geolife Scale Selection & ARD", ("appendix3_",)),
    ("appendix4", "Appendix 4 — Geolife Sparse k-NN vs Dense RBF", ("appendix4_",)),
    ("appendix5", "Appendix 5 — Geolife Multiclass (4 Transport Modes)", ("appendix5_",)),
    ("appendix6", "Appendix 6 — Geolife Leakage-Free Nested Cross-Validation", ("appendix6_",)),
    ("appendix7", "Appendix 7 — Geolife Overfitting Quantification & Prevention", ("appendix7_",)),
]


def _run_git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _github_https_url(remote_url: str) -> str | None:
    m = re.match(r"git@github\.com:([^/]+/[^/]+?)(?:\.git)?$", remote_url)
    if m:
        return f"https://github.com/{m.group(1)}"
    m = re.match(r"https://github\.com/([^/]+/[^/]+?)(?:\.git)?$", remote_url)
    if m:
        return f"https://github.com/{m.group(1)}"
    return None


def _pretty_title(stem: str) -> str:
    cleaned = re.sub(r"^(phase\d+|appendix\d+b?)_", "", stem)
    return cleaned.replace("_", " ").title()


def build_results_readme(
    figures_dir: Path,
    metrics_dir: Path,
    commit_sha: str,
    repo_https: str | None,
) -> str:
    short_sha = commit_sha[:7]
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    commit_ref = f"[`{short_sha}`]({repo_https}/commit/{commit_sha})" if repo_https else f"`{short_sha}`"

    all_pngs = sorted(figures_dir.glob("*.png")) if figures_dir.exists() else []
    all_pdfs = {p.stem: p for p in (figures_dir.glob("*.pdf") if figures_dir.exists() else [])}
    all_metrics = sorted(metrics_dir.iterdir()) if metrics_dir.exists() else []

    lines: list[str] = [
        "# Experiment Results — Label Propagation via Diffusion on a Graph",
        "",
        f"> Auto-generated from `main` @ {commit_ref} on {timestamp}.",
        "> This orphan branch keeps a single always-up-to-date commit of generated figures and metrics.",
        "",
        "## Table of Contents",
        "",
    ]

    used_pngs: set[Path] = set()
    used_metrics: set[Path] = set()
    section_blocks: list[str] = []

    for slug, title, prefixes in SECTIONS:
        sec_pngs = [p for p in all_pngs if p.name.startswith(prefixes)]
        sec_metrics = [m for m in all_metrics if m.is_file() and m.name.startswith(prefixes)]
        if not sec_pngs and not sec_metrics:
            continue

        used_pngs.update(sec_pngs)
        used_metrics.update(sec_metrics)
        lines.append(f"- [{title}](#{slug})")

        block: list[str] = [f'<a id="{slug}"></a>', f"## {title}", ""]
        if sec_metrics:
            metric_links = ", ".join(f"[`{m.name}`](metrics/{m.name})" for m in sec_metrics)
            block.append(f"**Metrics:** {metric_links}")
            block.append("")

        for png in sec_pngs:
            fig_title = _pretty_title(png.stem)
            pdf_link = f" ([PDF](figures/{png.stem}.pdf))" if png.stem in all_pdfs else ""
            block.append(f"### {fig_title}{pdf_link}")
            block.append("")
            block.append(f"![{fig_title}](figures/{png.name})")
            block.append("")

        section_blocks.append("\n".join(block))

    other_metrics = [m for m in all_metrics if m.is_file() and m not in used_metrics]
    other_pngs = [p for p in all_pngs if p not in used_pngs]
    if other_metrics or other_pngs:
        lines.append("- [Shared / Other Artifacts](#other)")
        block = ['<a id="other"></a>', "## Shared / Other Artifacts", ""]
        if other_metrics:
            metric_links = ", ".join(f"[`{m.name}`](metrics/{m.name})" for m in other_metrics)
            block.append(f"**Metrics:** {metric_links}")
            block.append("")
        for png in other_pngs:
            fig_title = _pretty_title(png.stem)
            block.append(f"### {fig_title}")
            block.append("")
            block.append(f"![{fig_title}](figures/{png.name})")
            block.append("")
        section_blocks.append("\n".join(block))

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.extend(section_blocks)
    return "\n".join(lines).rstrip() + "\n"


def publish_results(
    *,
    branch: str = "results",
    remote: str = "origin",
    push: bool = True,
) -> None:
    if not RESULTS_DIR.exists():
        raise FileNotFoundError(f"Results directory not found: {RESULTS_DIR}")

    commit_sha = _run_git(["rev-parse", "HEAD"], cwd=PROJECT_ROOT)
    short_sha = commit_sha[:7]
    remote_url = _run_git(["remote", "get-url", remote], cwd=PROJECT_ROOT)
    repo_https = _github_https_url(remote_url)

    with tempfile.TemporaryDirectory(prefix="lp_results_") as tmp:
        tmp_path = Path(tmp)
        for sub in ("figures", "metrics"):
            src = RESULTS_DIR / sub
            if src.exists():
                shutil.copytree(src, tmp_path / sub)

        readme_text = build_results_readme(
            tmp_path / "figures",
            tmp_path / "metrics",
            commit_sha=commit_sha,
            repo_https=repo_https,
        )
        (tmp_path / "README.md").write_text(readme_text, encoding="utf-8")

        _run_git(["init", "-b", branch], cwd=tmp_path)
        _run_git(["add", "."], cwd=tmp_path)
        _run_git(["commit", "-m", f"Update results (main@{short_sha})"], cwd=tmp_path)

        # Update local branch ref without touching the main working tree
        _run_git(["push", "--force", str(PROJECT_ROOT), f"{branch}:{branch}"], cwd=tmp_path)
        print(f"[OK] Updated local orphan branch '{branch}' (main@{short_sha}).")

        if push:
            _run_git(["push", "--force", remote_url, f"{branch}:{branch}"], cwd=tmp_path)
            print(f"[OK] Force-pushed '{branch}' to '{remote}' ({remote_url}).")
        else:
            print(f"[INFO] --no-push set; skipped pushing '{branch}' to '{remote}'.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publish results/ to a single-commit orphan branch with a README gallery."
    )
    parser.add_argument("--branch", default="results", help="Target orphan branch name (default: results).")
    parser.add_argument("--remote", default="origin", help="Git remote name (default: origin).")
    parser.add_argument("--no-push", action="store_true", help="Update local branch only; do not push to remote.")
    args = parser.parse_args()
    publish_results(branch=args.branch, remote=args.remote, push=not args.no_push)


if __name__ == "__main__":
    main()
