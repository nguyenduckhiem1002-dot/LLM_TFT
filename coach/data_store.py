"""Atomic JSON persistence, schema-guarded writes, rollback, and mtime-cached HotJSON."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple


class SchemaError(ValueError):
    """Raised when JSON payload fails finite-number or schema validation."""


def find_non_finite(obj: Any, prefix: str = "") -> List[str]:
    """Recursively detect NaN or +/-Inf floats in JSON-like structures."""
    errors: List[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errors.append(f"Non-finite float at {prefix or '<root>'}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            key_path = f"{prefix}.{k}" if prefix else str(k)
            errors.extend(find_non_finite(v, key_path))
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            idx_path = f"{prefix}[{idx}]"
            errors.extend(find_non_finite(v, idx_path))
    return errors


def atomic_write_json(
    path: Path,
    data: Any,
    validate: Optional[Callable[[Any], List[str]]] = None,
    backup: bool = True,
    indent: Optional[int] = 2,
) -> None:
    """Validate, fsync to a temp file, backup existing target, and atomically replace."""
    errors = find_non_finite(data)
    if errors:
        raise SchemaError("; ".join(errors[:10]))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")

    try:
        payload = json.dumps(data, ensure_ascii=False, indent=indent, allow_nan=False)
        with tmp.open("w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())

        parsed = json.loads(tmp.read_text(encoding="utf-8"))
        val_errors = find_non_finite(parsed)
        if validate is not None:
            val_errors.extend(validate(parsed) or [])
        if val_errors:
            raise SchemaError("; ".join(val_errors[:10]))

        if backup and path.exists():
            bak = path.with_name(path.name + ".bak")
            shutil.copy2(path, bak)

        os.replace(tmp, path)
    except Exception as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        if isinstance(exc, SchemaError):
            raise
        raise SchemaError(f"Failed atomic write to {path}: {exc}") from exc


def rollback(path: Path) -> bool:
    """Restore `path` from `<name>.bak` if available."""
    path = Path(path)
    bak = path.with_name(path.name + ".bak")
    if not bak.is_file():
        return False
    tmp = path.with_name(path.name + ".rollback.tmp")
    try:
        shutil.copy2(bak, tmp)
        os.replace(tmp, path)
        return True
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False


class HotJSON:
    """Thread-safe mtime/size-cached JSON reader that preserves last-good value on parse error."""

    def __init__(self, path: Path, default: Any = None) -> None:
        self.path = Path(path)
        self._default = default
        self._lock = threading.Lock()
        self._sig: Optional[Tuple[int, int]] = None
        self._value: Any = default
        self._has_good = False

    def get(self) -> Any:
        try:
            st = self.path.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            with self._lock:
                return self._value if self._has_good else self._default

        with self._lock:
            if self._has_good and self._sig == sig:
                return self._value
            try:
                raw = self.path.read_text(encoding="utf-8")
                parsed = json.loads(raw)
                if find_non_finite(parsed):
                    return self._value if self._has_good else self._default
                self._value = parsed
                self._sig = sig
                self._has_good = True
                return self._value
            except (OSError, ValueError, TypeError):
                return self._value if self._has_good else self._default

    def invalidate(self) -> None:
        with self._lock:
            self._sig = None


_REGISTRY_LOCK = threading.Lock()
_HOT_REGISTRY: Dict[Path, HotJSON] = {}


def load_cached(path: Path, default: Any = None) -> Any:
    """Load JSON using a module-level HotJSON instance keyed by resolved path."""
    resolved = Path(path).resolve()
    with _REGISTRY_LOCK:
        entry = _HOT_REGISTRY.get(resolved)
        if entry is None:
            entry = HotJSON(resolved, default=default)
            _HOT_REGISTRY[resolved] = entry
    return entry.get()
