"""Fast 8-player TFT Macro Simulator for offline GRPO rollouts and DPO credit."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from coach.pool_math import DEFAULT_DISTINCT_CHAMPS, DEFAULT_POOL_COPIES, DEFAULT_SHOP_ODDS
from coach.winprob import DEFAULT_WEIGHTS

XP_NEED: Dict[int, int] = {1: 2, 2: 2, 3: 6, 4: 10, 5: 20, 6: 36, 7: 48, 8: 68, 9: 84, 10: 999}
STAGE_DAMAGE: Dict[int, int] = {1: 0, 2: 2, 3: 5, 4: 8, 5: 10, 6: 12, 7: 15}
PVE_ROUNDS = {(1, 2), (1, 3), (1, 4), (2, 7), (3, 7), (4, 7)}

ACTION_SUFFIX = (
    'Chọn cho vòng chuẩn bị này: save (giữ vàng lấy lãi), level (mua XP), '
    'roll (đổi shop tìm tướng). Nghĩ ngắn rồi trả JSON: {"action": "save|level|roll"}'
)


class Policy:
    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError


class RandomPolicy(Policy):
    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        del obs
        return {"action": self.rng.choice(("save", "level", "roll"))}


class EnginePolicy(Policy):
    """Fast deterministic economy policy mirroring coach.decision_engine.econ_decision."""

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        phase, rnd = obs["phase"], obs["round"]
        gold = obs["gold"]
        level = obs["level"]
        hp = obs["hp"]
        xp_need = max(0, XP_NEED.get(level, 999) - obs["xp"])
        xp_cost = math.ceil(xp_need / 4.0) * 4 if xp_need > 0 else 0

        desired = level
        for (cp, cr), cl in (((2, 1), 4), ((2, 5), 5), ((3, 2), 6), ((4, 1), 7), ((4, 2), 8)):
            if (phase, rnd) >= (cp, cr):
                desired = max(desired, cl)

        if phase == 1:
            return {"action": "save", "reserve": 0}
        if hp <= 35:
            return {"action": "roll", "reserve": 0} if gold >= 2 else {"action": "save", "reserve": 0}
        if level < desired and 0 < xp_cost <= gold and gold >= 4:
            return {"action": "level", "reserve": gold - xp_cost}
        if level >= 8 and (phase, rnd) >= (4, 2) and gold >= 2:
            return {"action": "roll", "reserve": 20 if hp >= 70 else 10}
        if hp <= 40 and gold > 20:
            return {"action": "roll", "reserve": 20}
        if gold > 60 and level >= desired:
            return {"action": "roll", "reserve": 50}
        return {"action": "save", "reserve": min(50, (gold // 10 + 1) * 10)}


def obs_to_prompt(obs: Dict[str, Any]) -> str:
    """Format simulator observation into the exact action-decision prompt."""
    stage = obs.get("stage") or f"{obs['phase']}-{obs['round']}"
    level = int(obs["level"])
    xp = int(obs.get("xp", 0))
    xp_cap = XP_NEED.get(level, 84)
    gold = int(obs["gold"])
    hp = int(obs["hp"])
    streak = int(obs.get("streak", 0))
    streak_txt = f" Chuỗi: thắng {streak}." if streak > 0 else (f" Chuỗi: thua {-streak}." if streak < 0 else "")
    return (
        f"Vòng {stage}. Level {level} (XP {xp}/{xp_cap}), vàng {gold}, máu {hp}.{streak_txt}\n"
        f"{ACTION_SUFFIX}"
    )


def _fast_winprob(p_a: Dict[str, Any], p_b: Dict[str, Any]) -> float:
    w = DEFAULT_WEIGHTS
    d0 = (p_a["board_val"] - p_b["board_val"]) / 60.0
    d1 = (p_a["n2"] - p_b["n2"]) / 6.0
    d2 = (p_a["n3"] - p_b["n3"]) / 3.0
    d3 = (p_a["items"] - p_b["items"]) / 8.0
    d4 = (p_a["level"] - p_b["level"]) / 9.0
    d6 = (min(3, p_a["items"]) - min(3, p_b["items"])) / 3.0
    d7 = (min(4, p_a["level"] // 2) - min(4, p_b["level"] // 2)) / 4.0
    z = w[0] * d0 + w[1] * d1 + w[2] * d2 + w[3] * d3 + w[4] * d4 + w[6] * d6 + w[7] * d7
    if z > 30.0:
        z = 30.0
    elif z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + math.exp(-z))


def _sample_shop(rng: random.Random, level: int, pool: List[int]) -> List[int]:
    odds = DEFAULT_SHOP_ODDS[max(1, min(10, level))]
    c1 = odds[0]
    c2 = c1 + odds[1]
    c3 = c2 + odds[2]
    c4 = c3 + odds[3]
    shop: List[int] = []
    for _ in range(5):
        r = rng.randrange(100)
        cost = 1 if r < c1 else (2 if r < c2 else (3 if r < c3 else (4 if r < c4 else 5)))
        while cost > 1 and pool[cost] <= 0:
            cost -= 1
        if pool[cost] > 0:
            pool[cost] -= 1
            shop.append(cost)
    return shop


def _apply_action(
    p: Dict[str, Any],
    action: str,
    reserve: int,
    rng: random.Random,
    pool: List[int],
) -> None:
    if action == "level":
        while p["gold"] >= 4 and p["level"] < 10 and p["gold"] - 4 >= reserve:
            p["gold"] -= 4
            p["xp"] += 4
            need = XP_NEED.get(p["level"], 999)
            if p["xp"] >= need and p["level"] < 10:
                p["xp"] -= need
                p["level"] += 1
            break
    elif action == "roll":
        rolls = 0
        while p["gold"] >= 2 and p["gold"] - 2 >= reserve and rolls < 12:
            p["gold"] -= 2
            rolls += 1
            shop = _sample_shop(rng, p["level"], pool)
            for cost in shop:
                if p["gold"] >= cost and rng.random() < 0.35:
                    p["gold"] -= cost
                    p["copies"] += 1
                    p["board_val"] += cost
                    if p["copies"] % 3 == 0:
                        p["n2"] += 1
                        p["board_val"] += cost * 2
                    if p["copies"] % 9 == 0:
                        p["n3"] += 1
                        p["board_val"] += cost * 6
                else:
                    pool[cost] += 1


def _new_player(idx: int) -> Dict[str, Any]:
    return {
        "id": idx,
        "hp": 100,
        "gold": 2,
        "level": 3,
        "xp": 0,
        "streak": 0,
        "components": 1,
        "items": 0,
        "copies": 1,
        "board_val": 3.0,
        "n2": 0,
        "n3": 0,
        "alive": True,
        "elim_round": 999,
        "recent": [],
    }


def _init_pool() -> List[int]:
    return [
        0,
        DEFAULT_POOL_COPIES[1] * DEFAULT_DISTINCT_CHAMPS[1],
        DEFAULT_POOL_COPIES[2] * DEFAULT_DISTINCT_CHAMPS[2],
        DEFAULT_POOL_COPIES[3] * DEFAULT_DISTINCT_CHAMPS[3],
        DEFAULT_POOL_COPIES[4] * DEFAULT_DISTINCT_CHAMPS[4],
        DEFAULT_POOL_COPIES[5] * DEFAULT_DISTINCT_CHAMPS[5],
    ]


def simulate_game(
    policies: Sequence[Policy],
    seed: int = 0,
    max_phase: int = 7,
) -> Dict[str, Any]:
    """Simulate a full 8-player TFT match and return placements[0..7] and round count."""
    rng = random.Random(seed)
    pool = _init_pool()
    players = [_new_player(i) for i in range(8)]
    round_num = 0

    for phase in range(1, max_phase + 1):
        max_r = 4 if phase == 1 else 7
        for rnd in range(1, max_r + 1):
            alive = [p for p in players if p["alive"]]
            if len(alive) <= 1:
                break
            round_num += 1
            is_pve = (phase, rnd) in PVE_ROUNDS

            for p in alive:
                # Income + interest + streak + passive XP
                if phase >= 2:
                    interest = min(p["gold"] // 10, 5)
                    st_abs = abs(p["streak"])
                    st_gold = 3 if st_abs >= 5 else (2 if st_abs >= 4 else (1 if st_abs >= 2 else 0))
                    p["gold"] += 5 + interest + st_gold
                else:
                    p["gold"] += 2
                p["xp"] += 2
                need = XP_NEED.get(p["level"], 999)
                if p["xp"] >= need and p["level"] < 10:
                    p["xp"] -= need
                    p["level"] += 1

                if is_pve:
                    p["components"] += 1
                    if p["components"] >= 2:
                        p["components"] -= 2
                        p["items"] += 1

                obs = {
                    "phase": phase,
                    "round": rnd,
                    "stage": f"{phase}-{rnd}",
                    "gold": p["gold"],
                    "level": p["level"],
                    "xp": p["xp"],
                    "hp": p["hp"],
                    "streak": p["streak"],
                }
                dec = policies[p["id"]].act(obs)
                _apply_action(p, dec.get("action", "save"), int(dec.get("reserve", 0)), rng, pool)

            if not is_pve:
                # Pair alive players using recent-opponent exclusion
                unpaired = list(alive)
                rng.shuffle(unpaired)
                pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
                while len(unpaired) >= 2:
                    a = unpaired.pop()
                    exclude_n = max(0, min(4, len(alive) - 3))
                    recent_set = set(a["recent"][-exclude_n:]) if exclude_n > 0 else set()
                    cand_idx = next((i for i, b in enumerate(unpaired) if b["id"] not in recent_set), 0)
                    b = unpaired.pop(cand_idx)
                    pairs.append((a, b))
                if unpaired:
                    ghost_opp = rng.choice([p for p in alive if p["id"] != unpaired[0]["id"]])
                    pairs.append((unpaired[0], ghost_opp))

                base_dmg = STAGE_DAMAGE.get(phase, 10)
                for a, b in pairs:
                    a["recent"].append(b["id"])
                    b["recent"].append(a["id"])
                    prob_a = _fast_winprob(a, b)
                    if rng.random() < prob_a:
                        winner, loser = a, b
                    else:
                        winner, loser = b, a
                    winner["streak"] = winner["streak"] + 1 if winner["streak"] > 0 else 1
                    loser["streak"] = loser["streak"] - 1 if loser["streak"] < 0 else -1
                    surviving = rng.randint(1, max(1, winner["level"] // 2))
                    loser["hp"] -= base_dmg + surviving * 2
                    if loser["hp"] <= 0 and loser["alive"]:
                        loser["alive"] = False
                        loser["elim_round"] = round_num

    ranked = sorted(players, key=lambda p: (p["alive"], p["hp"], p["elim_round"]), reverse=True)
    placements = [0] * 8
    for place, p in enumerate(ranked, start=1):
        placements[p["id"]] = place
    return {"placements": placements, "rounds": round_num, "pool": pool}


def rollout_value(
    state_dict: Dict[str, Any],
    action: str,
    n: int = 16,
    seed: int = 0,
) -> float:
    """Estimate expected value of taking `action` from `state_dict` over 4 simulated rounds."""
    stage = str(state_dict.get("stage") or "3-2")
    parts = stage.split("-")
    phase = int(parts[0]) if len(parts) == 2 and parts[0].isdigit() else 3
    rnd = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 2

    total = 0.0
    policy = EnginePolicy()
    for i in range(max(1, n)):
        rng = random.Random(seed + i)
        pool = _init_pool()
        p = _new_player(0)
        p["hp"] = int(state_dict.get("hp") or 60)
        p["gold"] = int(state_dict.get("gold") or 30)
        p["level"] = int(state_dict.get("level") or 6)
        p["board_val"] = float(p["level"] * 4.5)
        p["items"] = max(0, p["level"] - 3)

        reserve = 0 if action == "roll" and p["hp"] <= 35 else (20 if action == "roll" else 0)
        _apply_action(p, action, reserve, rng, pool)

        opp = _new_player(1)
        opp["level"] = p["level"]
        opp["board_val"] = float(p["level"] * 4.5)
        opp["items"] = max(0, p["level"] - 3)

        for step in range(4):
            cur_phase = min(7, phase + (rnd + step - 1) // 7)
            p["gold"] += 5 + min(p["gold"] // 10, 5)
            opp["gold"] += 5 + min(opp["gold"] // 10, 5)
            dec = policy.act({"phase": cur_phase, "round": 1, "gold": p["gold"], "level": p["level"], "xp": p["xp"], "hp": p["hp"]})
            _apply_action(p, dec["action"], int(dec.get("reserve", 0)), rng, pool)
            _apply_action(opp, "save", 0, rng, pool)
            if rng.random() < _fast_winprob(p, opp):
                p["hp"] += 0
            else:
                p["hp"] -= STAGE_DAMAGE.get(cur_phase, 8) + 3

        val = (p["hp"] - int(state_dict.get("hp") or 60)) / 20.0 + (p["board_val"] - p["level"] * 4.5) / 30.0 + min(p["gold"], 50) / 100.0
        total += val
    return round(total / max(1, n), 4)
