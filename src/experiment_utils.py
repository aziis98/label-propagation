"""Shared utilities for reproducible experiments: audit-hook caching and cross-platform CSV I/O."""

from __future__ import annotations

import csv
import functools
import json
import os
import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = (PROJECT_ROOT / "results").resolve()
CACHE_DIR = (RESULTS_DIR / ".cache").resolve()

_FORCE_RECOMPUTE: bool = os.environ.get("LABEL_PROP_FORCE", "").lower() in ("1", "true", "yes")
_ACTIVE_RECORDERS: list[set[Path]] = []
_HOOK_INSTALLED: bool = False

F = TypeVar("F", bound=Callable[..., Any])


def set_force_recompute(force: bool) -> None:
    """Enable or disable bypassing @cached_step caches."""
    global _FORCE_RECOMPUTE
    _FORCE_RECOMPUTE = bool(force)


def is_force_recompute() -> bool:
    """Return True when cached steps should be recomputed."""
    return _FORCE_RECOMPUTE


def _is_write_open(mode: Any, flags: Any) -> bool:
    if isinstance(mode, str):
        return any(ch in mode for ch in ("w", "a", "x", "+"))
    if isinstance(flags, int):
        return bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
    return False


def _audit_open_hook(event: str, args: tuple[Any, ...]) -> None:
    if event != "open" or not _ACTIVE_RECORDERS or len(args) < 2:
        return
    path_arg = args[0]
    mode = args[1]
    flags = args[2] if len(args) >= 3 else 0
    if not isinstance(path_arg, (str, bytes, os.PathLike)) or not _is_write_open(mode, flags):
        return
    try:
        resolved = Path(os.fsdecode(path_arg)).resolve()
    except (OSError, ValueError):
        return
    if resolved.is_relative_to(RESULTS_DIR) and not resolved.is_relative_to(CACHE_DIR):
        for recorder in _ACTIVE_RECORDERS:
            recorder.add(resolved)


def _ensure_audit_hook() -> None:
    global _HOOK_INSTALLED
    if not _HOOK_INSTALLED:
        sys.addaudithook(_audit_open_hook)
        _HOOK_INSTALLED = True


def _manifest_path(step_name: str) -> Path:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", step_name).strip("_").lower()
    return CACHE_DIR / f"{slug}.json"


def cached_step(name: str | None = None) -> Callable[[F], F]:
    """Skip an experiment step when all previously recorded outputs under results/ still exist.

    Uses ``sys.addaudithook`` to automatically record files written under ``results/``
    and stores a manifest in ``results/.cache/<step>.json``. Bypassed when
    ``set_force_recompute(True)`` is set or ``LABEL_PROP_FORCE=1``.
    """

    def decorator(func: F) -> F:
        step_name = name or func.__name__
        manifest = _manifest_path(step_name)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not _FORCE_RECOMPUTE and manifest.exists():
                try:
                    recorded = json.loads(manifest.read_text(encoding="utf-8"))
                    paths = [PROJECT_ROOT / p for p in recorded]
                    if paths and all(p.exists() for p in paths):
                        print(
                            f"[CACHE HIT] {step_name}: all {len(paths)} output(s) exist. "
                            "Pass --force to recompute."
                        )
                        return None
                except (OSError, json.JSONDecodeError, TypeError):
                    pass

            _ensure_audit_hook()
            recorded_paths: set[Path] = set()
            _ACTIVE_RECORDERS.append(recorded_paths)
            try:
                result = func(*args, **kwargs)
            finally:
                _ACTIVE_RECORDERS.pop()

            written = sorted(
                p.relative_to(PROJECT_ROOT).as_posix()
                for p in recorded_paths
                if p.exists()
            )
            if written:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                manifest.write_text(json.dumps(written, indent=2) + "\n", encoding="utf-8")

            return result

        return wrapper  # type: ignore[return-value]

    return decorator


def write_csv(
    path: str | Path,
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
) -> Path:
    """Write rows to a CSV file using LF line endings on all platforms."""
    p = Path(path)
    out_path = p if p.is_absolute() else PROJECT_ROOT / p
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return out_path
