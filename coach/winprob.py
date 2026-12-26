"""Lightweight anti-symmetric combat win-probability estimator (NumPy, <0.2ms)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from coach.config import SCRATCH_DIR

FEATURE_NAMES = (
    "gold_value",
    "n_2star",
    "n_3star",
    "completed_items",
    "level",
    "active_breakpoints",
    "carry_items",
    "front_count",
)
MODEL_PATH = SCRATCH_DIR / "models" / "winprob.npz"

DEFAULT_WEIGHTS = np.array([2.2, 0.85, 1.8, 0.9, 0.8, 0.6, 1.1, 0.45], dtype=np.float64)


def board_features(board: Dict[str, Any]) -> np.ndarray:
    """Extract normalized 8-D combat feature vector from a board state dict."""
    units = board.get("units") or []
    gold_val = 0.0
    n_2 = 0
    n_3 = 0
    front_cnt = 0
    completed_items = int(board.get("completed_items") or 0)

    if isinstance(units, list) and units and isinstance(units[0], dict):
        for u in units:
            cost = max(1, min(5, int(u.get("cost") or 1)))
            star = max(1, min(3, int(u.get("star") or 1)))
            mult = {1: 1, 2: 3, 3: 9}[star]
            gold_val += cost * mult
            if star == 2:
                n_2 += 1
            elif star >= 3:
                n_3 += 1
            if u.get("role") == "front":
                front_cnt += 1
            completed_items += int(u.get("items") or 0)
    else:
        gold_val = float(board.get("gold_value") or 0.0)
        n_2 = int(board.get("n_2star") or 0)
        n_3 = int(board.get("n_3star") or 0)
        front_cnt = int(board.get("front_count") or 0)

    level = float(board.get("level") or 6)
    breakpoints = float(board.get("active_breakpoints") or 0.0)
    carry_items = float(board.get("carry_items") or 0.0)

    return np.array([
        gold_val / 60.0,
        n_2 / 6.0,
        n_3 / 3.0,
        completed_items / 8.0,
        level / 9.0,
        breakpoints / 6.0,
        carry_items / 3.0,
        front_cnt / 4.0,
    ], dtype=np.float64)


class WinProbModel:
    """Anti-symmetric logistic combat model P(A beats B) = sigmoid(w . (fa - fb))."""

    def __init__(self, weights: Optional[np.ndarray] = None) -> None:
        self.weights = np.asarray(DEFAULT_WEIGHTS if weights is None else weights, dtype=np.float64)

    def predict(self, fa: np.ndarray, fb: np.ndarray) -> float:
        diff = np.asarray(fa, dtype=np.float64) - np.asarray(fb, dtype=np.float64)
        z = float(np.clip(np.dot(self.weights, diff), -30.0, 30.0))
        return 1.0 / (1.0 + math.exp(-z))

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, weights=self.weights)

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "WinProbModel":
        if path.is_file():
            try:
                data = np.load(path)
                w = np.asarray(data["weights"], dtype=np.float64)
                if w.shape == (len(FEATURE_NAMES),):
                    return cls(weights=w)
            except Exception:
                pass
        return cls()


_CACHED_MODEL: Optional[WinProbModel] = None


def predict(fa: np.ndarray, fb: np.ndarray) -> float:
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        _CACHED_MODEL = WinProbModel.load()
    return _CACHED_MODEL.predict(fa, fb)
