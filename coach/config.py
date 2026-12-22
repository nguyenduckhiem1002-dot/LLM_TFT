"""Centralized configuration and path helpers for TFT Coach."""

from pathlib import Path
import json
import os
from typing import Dict, Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
BIN_DIR = ROOT_DIR / "bin"
SCRATCH_DIR = ROOT_DIR / ".runtime"
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

VISION_BIN = BIN_DIR / "tft-vision"
HUD_BIN = BIN_DIR / "tft-hud"

ROIS_PATH = DATA_DIR / "rois.json"
MAPPING_PATH = DATA_DIR / "vi_en_mapping.json"
META_COMPS_PATH = DATA_DIR / "meta_comps.json"
CHAMPION_COSTS_PATH = DATA_DIR / "champion_costs.json"
AUGMENT_TIERS_PATH = DATA_DIR / "augment_tiers.json"

LATEST_CAPTURE_PATH = SCRATCH_DIR / "latest_capture.png"
LATEST_PREVIEW_PATH = SCRATCH_DIR / "latest_rois_preview.png"

LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080")
COACH_HOST = os.environ.get("COACH_HOST", "127.0.0.1")
COACH_PORT = int(os.environ.get("COACH_PORT", "8765"))


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_rois() -> Dict[str, Dict[str, float]]:
    return load_json(ROIS_PATH, {})


def save_rois(rois: Dict[str, Dict[str, float]]) -> None:
    save_json(ROIS_PATH, rois)
