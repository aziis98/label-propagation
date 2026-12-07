# Repository Agent Guidelines

## Presentation Submodule (`presentation/`)
- Always auto-commit and push (`git add ... && git commit ... && git push`) after making verified changes inside the `presentation/` Overleaf git submodule.
- Verify LaTeX compilation (`pdflatex -interaction=nonstopmode label_propagation.tex`) before committing changes to `presentation/label_propagation.tex`.

## Main Repository Workflow
- Keep core algorithms in `src/` and keep `experiments/` as thin glue scripts for data loading, running experiments, and plotting.
- Do not track generated `results/` in `main` (publish to the orphan `results` branch via `uv run python scripts/publish_results.py`).
- On `main`, auto-commit verified changes after completing each task.
