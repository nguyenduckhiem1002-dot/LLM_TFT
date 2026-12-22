"""Append live decision samples from scans to .runtime/finetune_log.jsonl for LoRA training."""

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Set

from coach.config import SCRATCH_DIR

LOG_PATH = SCRATCH_DIR / "finetune_log.jsonl"
_LOCK = threading.Lock()
_SEEN: Set[str] = set()
_MAX_BYTES = 5 * 1024 * 1024


def log_sample(system: str, user: str, assistant: str) -> None:
    if not user.strip() or not assistant.strip():
        return
    key = hashlib.sha1(f"{user}\x00{assistant}".encode("utf-8")).hexdigest()
    with _LOCK:
        if key in _SEEN:
            return
        _SEEN.add(key)
        try:
            if LOG_PATH.exists() and LOG_PATH.stat().st_size > _MAX_BYTES:
                # Archive complete older records and retain the newest half for training.
                data = LOG_PATH.read_bytes()
                cut = data.find(b"\n", len(data)//2) + 1
                if cut:
                    archive = LOG_PATH.with_name(f"{LOG_PATH.stem}.{time.time_ns()}.jsonl")
                    archive.write_bytes(data[:cut])
                    temp = LOG_PATH.with_suffix(".tmp")
                    temp.write_bytes(data[cut:])
                    temp.replace(LOG_PATH)
            row = {
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ]
            }
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass


OBSERVED_PATH = SCRATCH_DIR / "observed_units.json"


def observe_units(stage, purchases):
    """Only keep unit identifiers and phases. Labels come from the strategy tables."""
    if not purchases or not stage or stage[0] not in "12345678":
        return
    phase = max(2, min(4, int(stage[0])))
    with _LOCK:
        try:
            data = json.loads(OBSERVED_PATH.read_text()) if OBSERVED_PATH.exists() else {}
            existing = set(data.get(str(phase), []))
            if existing.issuperset(purchases):
                return
            data[str(phase)] = sorted(existing.union(purchases))
            tmp = OBSERVED_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False))
            tmp.replace(OBSERVED_PATH)
        except (OSError, ValueError):
            return
