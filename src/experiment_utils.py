"""Shared utilities for reproducible experiments: caching and cross-platform CSV I/O."""

from __future__ import annotations

import csv
import functools
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_FORCE_RECOMPUTE: bool = os.environ.get("LABEL_PROP_FORCE", "").lower() in ("1", "true", "yes")

F = TypeVar("F", bound=Callable[..., Any])


def set_force_recompute(force: bool) -> None:
    """Enable or disable bypassing @cached_step caches."""
    global _FORCE_RECOMPUTE
    _FORCE_RECOMPUTE = bool(force)


def is_force_recompute() -> bool:
    """Return True when cached steps should be recomputed."""
    return _FORCE_RECOMPUTE


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def cached_step(
    outputs: Sequence[str | Path] | Callable[..., Sequence[str | Path]],
    *,
    name: str | None = None,
) -> Callable[[F], F]:
    """Skip an experiment step when all declared output files already exist.

    Bypassed when ``set_force_recompute(True)`` is set or ``LABEL_PROP_FORCE=1``.
    """

    def decorator(func: F) -> F:
        step_name = name or func.__name__

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            expected = outputs(*args, **kwargs) if callable(outputs) else outputs
            resolved = [_resolve_path(p) for p in expected]

            if not _FORCE_RECOMPUTE and resolved and all(p.exists() for p in resolved):
                print(
                    f"[CACHE HIT] {step_name}: all {len(resolved)} output(s) exist. "
                    "Pass --force to recompute."
                )
                return None

            return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator


def write_csv(
    path: str | Path,
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
) -> Path:
    """Write rows to a CSV file using LF line endings on all platforms."""
    out_path = _resolve_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return out_path
