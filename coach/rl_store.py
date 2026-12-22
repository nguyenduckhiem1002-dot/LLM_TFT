"""Lightweight reinforcement learning from real game results (reward-weighted bandit over comps)."""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from coach.config import SCRATCH_DIR

PARAMS_PATH = SCRATCH_DIR / "rl_params.json"
GAMES_PATH = SCRATCH_DIR / "rl_games.jsonl"
ALPHA = 0.35


def _load_params() -> Dict[str, Any]:
    if not PARAMS_PATH.exists():
        return {"comp_bonus": {}, "games": 0}
    try:
        return json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"comp_bonus": {}, "games": 0}


def load_comp_bonus() -> Dict[str, float]:
    raw = _load_params().get("comp_bonus", {})
    return {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}


def record_game(comp: Optional[str], placement: int, ops: List[str]) -> Dict[str, Any]:
    """Reward = 9 - placement (win=8 .. 8th=1), normalized to [-1, 1] and EMA'd into the comp bonus."""
    placement = max(1, min(8, int(placement)))
    if GAMES_PATH.exists():
        try:
            last = json.loads(GAMES_PATH.read_text(encoding="utf-8").splitlines()[-1])
            if last.get("comp", "") == (comp or "") and int(last.get("placement", 0)) == placement and (time.time() - float(last.get("ts", 0))) < 300:
                return last
        except Exception:
            pass
    reward = 9 - placement
    norm = (reward - 4.5) / 3.5
    params = _load_params()
    bonus = params.setdefault("comp_bonus", {})
    params["games"] = int(params.get("games", 0)) + 1
    if comp:
        old = float(bonus.get(comp, 0.0))
        bonus[comp] = round(max(-1.5, min(1.5, old * (1 - ALPHA) + norm * ALPHA)), 4)
    row = {
        "ts": round(time.time(), 1),
        "comp": comp or "",
        "placement": placement,
        "reward": reward,
        "ops": ops[-40:],
        "comp_bonus": bonus.get(comp or "", 0.0),
    }
    try:
        GAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
        with GAMES_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        PARAMS_PATH.write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass
    return row


def status() -> Dict[str, Any]:
    return {**_load_params(), "games_file": str(GAMES_PATH)}
