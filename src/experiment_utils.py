"""Shared utilities for reproducible experiments: audit-hook caching and cross-platform CSV I/O."""

from __future__ import annotations

import csv
import functools
import hashlib
import inspect
import json
import os
import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timezone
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_func(func: Callable[..., Any]) -> str | None:
    try:
        src = inspect.getsource(func)
    except (OSError, TypeError):
        return None
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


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


def _cache_valid(manifest: Path, code_hash: str | None) -> tuple[bool, int]:
    if not manifest.exists():
        return False, 0
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False, 0
        if code_hash is not None and data.get("code_sha256") != code_hash:
            return False, 0
        outputs = data.get("outputs", {})
        if not isinstance(outputs, dict) or not outputs:
            return False, 0
        for rel_path, meta in outputs.items():
            p = PROJECT_ROOT / rel_path
            if not p.exists():
                return False, 0
            if isinstance(meta, dict):
                if meta.get("size") is not None and p.stat().st_size != meta["size"]:
                    return False, 0
                if meta.get("sha256") is not None and _sha256_file(p) != meta["sha256"]:
                    return False, 0
        return True, len(outputs)
    except (OSError, json.JSONDecodeError, TypeError):
        return False, 0


def cached_step(name: str | None = None) -> Callable[[F], F]:
    """Skip an experiment step when its code checksum and all recorded outputs match.

    Uses ``sys.addaudithook`` to automatically record files written under ``results/``
    and stores a manifest (code SHA-256 + per-file SHA-256/size) in
    ``results/.cache/<step>.json``. Bypassed when ``set_force_recompute(True)``
    is set or ``LABEL_PROP_FORCE=1``.
    """

    def decorator(func: F) -> F:
        step_name = name or func.__name__
        manifest = _manifest_path(step_name)
        code_hash = _sha256_func(func)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not _FORCE_RECOMPUTE:
                valid, n_outputs = _cache_valid(manifest, code_hash)
                if valid:
                    print(
                        f"[CACHE HIT] {step_name}: code & {n_outputs} output(s) verified. "
                        "Pass --force to recompute."
                    )
                    return None

            _ensure_audit_hook()
            recorded_paths: set[Path] = set()
            _ACTIVE_RECORDERS.append(recorded_paths)
            try:
                result = func(*args, **kwargs)
            finally:
                _ACTIVE_RECORDERS.pop()

            outputs_meta: dict[str, dict[str, Any]] = {}
            for p in sorted(recorded_paths):
                if p.exists():
                    rel = p.relative_to(PROJECT_ROOT).as_posix()
                    outputs_meta[rel] = {
                        "size": p.stat().st_size,
                        "sha256": _sha256_file(p),
                    }

            if outputs_meta:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                payload = {
                    "step": step_name,
                    "code_sha256": code_hash,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "outputs": outputs_meta,
                }
                manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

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
