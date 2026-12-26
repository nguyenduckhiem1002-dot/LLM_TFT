"""Round-Level Credit Assignment for TFT offline RL / DPO pair generation."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

EXPECTED_HP_LOSS: Dict[int, float] = {
    1: 0.0,
    2: -3.0,
    3: -5.0,
    4: -8.0,
    5: -10.0,
    6: -12.0,
    7: -14.0,
}


def _phase_from_stage(stage: str) -> int:
    m = re.match(r"^([1-8])-", str(stage or "").strip())
    return int(m.group(1)) if m else 3


def _count_unspent_components(row: Dict[str, Any]) -> int:
    loose = row.get("loose")
    if isinstance(loose, list):
        return len(loose)
    items = row.get("items")
    if isinstance(items, list):
        return len(items)
    # If `items` is a dict {unit: [...]}, those are already equipped.
    return 0


def round_rewards(game: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Report observed per-round shaping separately from the final placement signal."""
    results: List[Dict[str, Any]] = []
    streak_dir: Optional[str] = None  # "win" or "loss"
    streak_len = 0

    rows = game.get("rounds", []) or []
    placement = game.get("placement")
    for index, row in enumerate(rows):
        stage = str(row.get("stage") or "")
        phase = _phase_from_stage(stage)
        hp0 = row.get("hp0")
        hp = row.get("hp")
        gold = int(row.get("gold") or 0)
        blocked = int(row.get("blocked") or 0)

        if isinstance(hp0, (int, float)) and isinstance(hp, (int, float)):
            hp_diff = float(hp) - float(hp0)
            observed_lobby = row.get("lobby_hp_loss")
            hp_reference = "lobby" if isinstance(observed_lobby, (int, float)) else "stage"
            expected = float(observed_lobby) if hp_reference == "lobby" else EXPECTED_HP_LOSS.get(phase, -10.0)
            delta_hp_vs_reference = (hp_diff - expected) / 20.0
            won = hp >= hp0
            cur_dir = "win" if won else "loss"
            if streak_dir is None:
                streak_dir = cur_dir
                streak_len = 1
                streak_integrity = 0.0
            elif cur_dir == streak_dir:
                streak_integrity = 1.0 if streak_len >= 2 else 0.0
                streak_len += 1
            else:
                streak_integrity = -1.0 if streak_len >= 3 else 0.0
                streak_dir = cur_dir
                streak_len = 1
        else:
            delta_hp_vs_reference = 0.0
            hp_reference = "unavailable"
            streak_integrity = 0.0

        econ_efficiency = (min(max(0, gold), 50) // 10) / 5.0
        if gold > 60 and phase >= 4 and isinstance(hp, (int, float)) and hp < 50:
            econ_efficiency -= 0.3

        n_comp = _count_unspent_components(row)
        unspent_penalty = 0.1 * max(0, n_comp - 2) if phase >= 3 else 0.0
        invalid_penalty = 0.2 * max(0, blocked)

        shaped = (
            1.0 * delta_hp_vs_reference
            + 0.5 * streak_integrity
            + 0.5 * econ_efficiency
            - unspent_penalty
            - invalid_penalty
        )

        # Keep this small so intermediate heuristics cannot dominate final placement.
        shaped_reward = 0.1 * max(-1.0, min(1.0, shaped)) / max(1, len(rows))
        terminal = ((4.5 - placement) / 3.5
                    if index == len(rows) - 1 and type(placement) is int and 1 <= placement <= 8 else 0.0)
        results.append({
            "stage": stage,
            "reward": round(shaped_reward + terminal, 4),
            "shaped_reward": round(shaped_reward, 4),
            "terminal_reward": round(terminal, 4),
            "hp_reference": hp_reference,
            "delta_hp_vs_reference": round(float(delta_hp_vs_reference), 4),
            "streak_integrity": round(float(streak_integrity), 4),
            "econ_efficiency": round(float(econ_efficiency), 4),
            "unspent_component_penalty": round(float(unspent_penalty), 4),
            "invalid_action_penalty": round(float(invalid_penalty), 4),
        })
    return results
