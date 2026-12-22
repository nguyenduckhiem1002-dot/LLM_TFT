"""Local training watcher and serving adapter are independent."""
import fcntl
import json
import os
from pathlib import Path
import re


def training_status(runtime=Path(__file__).resolve().parents[1] / ".runtime"):
    runs = runtime / "training"
    result = {"phase": "off", "serving": os.getenv("TFT_SERVING_ADAPTER", "")}
    try:
        latest_data = json.loads((runs / "latest.json").read_text())
        result["latest"] = latest_data["adapter"]
        for key in ("val_loss", "baseline_val_loss", "best_iter"):
            if key in latest_data:
                result[key] = latest_data[key]
    except (OSError, KeyError, ValueError):
        pass
    result["stale"] = bool(result["serving"] and result.get("latest") and result["serving"] != result["latest"])
    try:
        with (runs / "lock").open() as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                return result
            except BlockingIOError:
                result["phase"] = "checking"
        status = json.loads((runs / "status.json").read_text())
        result.update(status)
        if result["phase"] == "training":
            with (runtime / "continuous.log").open("rb") as log:
                log.seek(max(status["log_start"], log.seek(0, 2)-8192))
                data = re.sub(rb"\x1b\[[0-9;]*m", b"", log.read())
                steps = re.findall(rb"(?m)^[ \t]*(?:Iter )?(\d+)(?::|[ \t]+(?:val|[0-9]+\.))", data)
                result["step"] = int(steps[-1]) if steps else 0
    except (OSError, ValueError, KeyError):
        pass
    return result
