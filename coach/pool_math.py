"""Hypergeometric shop pool calculator & Expected Gold to Hit."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Dict, List, Optional, Tuple

from coach.config import DATA_DIR
from coach.data_store import load_cached

DEFAULT_POOL_COPIES: Dict[int, int] = {1: 30, 2: 25, 3: 18, 4: 10, 5: 9}
DEFAULT_SHOP_ODDS: Dict[int, Tuple[int, int, int, int, int]] = {
    1: (100, 0, 0, 0, 0),
    2: (100, 0, 0, 0, 0),
    3: (75, 25, 0, 0, 0),
    4: (55, 30, 15, 0, 0),
    5: (45, 33, 20, 2, 0),
    6: (30, 40, 25, 5, 0),
    7: (16, 30, 43, 10, 1),
    8: (15, 20, 32, 30, 3),
    9: (10, 17, 25, 33, 15),
    10: (5, 10, 20, 40, 25),
}
# Base pool only; champions unlocked during a game are not counted.
DEFAULT_DISTINCT_CHAMPS: Dict[int, int] = {1: 14, 2: 13, 3: 14, 4: 13, 5: 8}
# XP needed to leave each level. Must match data/game_rules.json (tested).
XP_TO_NEXT: Dict[int, int] = {1: 2, 2: 2, 3: 6, 4: 10, 5: 20, 6: 36, 7: 60, 8: 68, 9: 68}


def load_game_rules() -> Dict[str, object]:
    return load_cached(DATA_DIR / "game_rules.json", {}) or {}


def pool_size_for_cost(cost: int) -> int:
    rules = load_game_rules()
    raw = rules.get("pool_copies") if isinstance(rules, dict) else None
    if isinstance(raw, dict):
        val = raw.get(str(cost), raw.get(cost))
        if isinstance(val, int) and val > 0:
            return val
    return DEFAULT_POOL_COPIES.get(max(1, min(5, int(cost))), 18)


def shop_odds_for_level(level: int) -> Tuple[int, int, int, int, int]:
    lvl = max(1, min(10, int(level)))
    rules = load_game_rules()
    raw = rules.get("shop_odds") if isinstance(rules, dict) else None
    if isinstance(raw, dict):
        val = raw.get(str(lvl), raw.get(lvl))
        if isinstance(val, list) and len(val) == 5:
            return tuple(int(x) for x in val)  # type: ignore[return-value]
    return DEFAULT_SHOP_ODDS[lvl]


def remaining_copies(
    cost: int,
    owned_self: int,
    scouted: int,
    pool_copies: Optional[Dict[int, int]] = None,
) -> int:
    pool = (pool_copies or {}).get(cost) or pool_size_for_cost(cost)
    return max(0, int(pool) - max(0, int(owned_self)) - max(0, int(scouted)))


def tier_remaining(
    cost: int,
    distinct: Optional[int] = None,
    removed_total: int = 0,
    pool_copies: Optional[Dict[int, int]] = None,
) -> int:
    pool = (pool_copies or {}).get(cost) or pool_size_for_cost(cost)
    n_distinct = distinct if distinct is not None else DEFAULT_DISTINCT_CHAMPS.get(cost, 13)
    return max(1, int(n_distinct) * int(pool) - max(0, int(removed_total)))


@lru_cache(maxsize=4096)
def _hit_distribution_cached(
    q_pct: int,
    r: int,
    R: int,
    slots: int,
) -> Tuple[float, ...]:
    q = max(0.0, min(1.0, q_pct / 100.0))
    if q <= 0.0 or r <= 0 or R <= 0:
        return (1.0,) + (0.0,) * slots

    r = min(r, R)
    probs = [0.0] * (slots + 1)
    for n in range(slots + 1):
        p_n = math.comb(slots, n) * (q ** n) * ((1.0 - q) ** (slots - n))
        if p_n <= 0.0:
            continue
        if n > R:
            continue
        denom = math.comb(R, n)
        if denom == 0:
            continue
        max_h = min(n, r)
        for h in range(max_h + 1):
            if n - h <= R - r:
                p_h = (math.comb(r, h) * math.comb(R - r, n - h)) / denom
                probs[h] += p_n * p_h
    total = sum(probs)
    if total > 0.0:
        probs = [p / total for p in probs]
    else:
        probs[0] = 1.0
    return tuple(probs)


def hit_distribution(
    level: int,
    cost: int,
    r: int,
    R: int,
    slots: int = 5,
) -> List[float]:
    """Exact probability distribution of hitting h in 0..slots copies in one shop."""
    c = max(1, min(5, int(cost)))
    q_pct = shop_odds_for_level(level)[c - 1]
    return list(_hit_distribution_cached(q_pct, max(0, int(r)), max(0, int(R)), max(1, int(slots))))


@lru_cache(maxsize=8192)
def _expected_shops_cached(
    q_pct: int,
    r: int,
    R: int,
    need: int,
    slots: int,
    cap: int,
) -> float:
    if need <= 0:
        return 0.0
    if r < need or q_pct <= 0 or R <= 0:
        return math.inf

    dist = _hit_distribution_cached(q_pct, r, R, slots)
    p0 = dist[0]
    if p0 >= 1.0 - 1e-12:
        return math.inf

    rhs = 1.0
    for h in range(1, len(dist)):
        p_h = dist[h]
        if p_h <= 0.0:
            continue
        rem_need = max(0, need - h)
        if rem_need > 0:
            sub = _expected_shops_cached(q_pct, max(0, r - h), max(1, R - h), rem_need, slots, cap)
            if math.isinf(sub):
                return math.inf
            rhs += p_h * sub
    val = rhs / (1.0 - p0)
    return min(val, float(cap))


def expected_shops_to_hit(
    level: int,
    cost: int,
    r: int,
    R: int,
    need: int,
    slots: int = 5,
    cap: int = 200,
) -> float:
    c = max(1, min(5, int(cost)))
    q_pct = shop_odds_for_level(level)[c - 1]
    return _expected_shops_cached(q_pct, max(0, int(r)), max(0, int(R)), int(need), int(slots), int(cap))


def expected_gold_to_hit(
    level: int,
    cost: int,
    r: int,
    R: int,
    need: int,
    slots: int = 5,
    cap: int = 200,
) -> float:
    if need <= 0:
        return 0.0
    e_shops = expected_shops_to_hit(level, cost, r, R, need, slots=slots, cap=cap)
    if math.isinf(e_shops):
        return math.inf
    return 2.0 * e_shops + int(need) * int(cost)


def contested_level(
    rivals: int,
    scouted: int,
    pool: int,
    remaining: int,
    need: int,
) -> str:
    if remaining < need:
        return "dead"
    ratio = (scouted / pool) if pool > 0 else 0.0
    if rivals >= 2 or ratio >= 0.33:
        return "heavy"
    if rivals == 1 or ratio >= 0.15:
        return "light"
    return "open"
