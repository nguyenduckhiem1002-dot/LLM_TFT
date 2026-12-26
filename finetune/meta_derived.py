"""Derived meta matrices: flex item matrix and early-slam priority scores."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set


def _tier_from_avp(avp: float) -> str:
    return "S" if avp <= 4.1 else ("A" if avp <= 4.5 else "B")


def flex_matrix(
    meta_stats: Dict[str, Any],
    game_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Score each completed item by total pick_rate across S/A-tier comps, normalized to [0, 1]."""
    del game_data  # reserved for future component/recipe filtering
    comps = (meta_stats or {}).get("comps") or {}
    item_pick: Dict[str, float] = {}
    item_comps: Dict[str, List[str]] = {}

    for comp_name, row in comps.items():
        if not isinstance(row, dict):
            continue
        avp = float(row.get("avp") or 4.5)
        if _tier_from_avp(avp) not in ("S", "A"):
            continue
        pick_rate = float(row.get("pick_rate") or 0.0)
        seen_items: Set[str] = set()
        for items in (row.get("bis") or {}).values():
            for item in items or []:
                if item and item not in seen_items:
                    seen_items.add(item)
                    item_pick[item] = item_pick.get(item, 0.0) + pick_rate
                    item_comps.setdefault(item, []).append(comp_name)

    max_pick = max(item_pick.values(), default=0.0)
    out: Dict[str, Dict[str, Any]] = {}
    for item, total in sorted(item_pick.items(), key=lambda kv: -kv[1]):
        score = round(total / max_pick, 4) if max_pick > 0 else 0.0
        out[item] = {
            "comps": sorted(item_comps[item]),
            "score": score,
        }
    return out


def early_slam_scores(
    meta_stats: Dict[str, Any],
    game_data: Optional[Dict[str, Any]],
    costs: Dict[str, int],
) -> Dict[str, float]:
    """Compute early slam priority: 0.6 * flex_score + 0.4 * low_cost_holder_breadth.

    `low_cost_holder_breadth` is the fraction of distinct cost <= 3 units in S/A comps
    that carry the item in `bis`, normalized by total distinct cost <= 3 units in S/A comps.
    """
    flex = flex_matrix(meta_stats, game_data)
    comps = (meta_stats or {}).get("comps") or {}

    low_cost_units: Set[str] = set()
    item_holders: Dict[str, Set[str]] = {}
    for row in comps.values():
        if not isinstance(row, dict):
            continue
        avp = float(row.get("avp") or 4.5)
        if _tier_from_avp(avp) not in ("S", "A"):
            continue
        for unit, items in (row.get("bis") or {}).items():
            if costs.get(unit, 4) <= 3:
                low_cost_units.add(unit)
                for item in items or []:
                    if item:
                        item_holders.setdefault(item, set()).add(unit)

    denom = len(low_cost_units) or 1
    scores: Dict[str, float] = {}
    for item, info in flex.items():
        breadth = len(item_holders.get(item, set())) / denom
        scores[item] = round(0.6 * float(info["score"]) + 0.4 * breadth, 4)
    return dict(sorted(scores.items(), key=lambda kv: -kv[1]))


def build_meta_derived(
    meta_stats: Dict[str, Any],
    game_data: Optional[Dict[str, Any]],
    costs: Dict[str, int],
    now: Optional[float] = None,
) -> Dict[str, Any]:
    return {
        "updated": float(now if now is not None else time.time()),
        "flex_matrix": flex_matrix(meta_stats, game_data),
        "early_slam_scores": early_slam_scores(meta_stats, game_data, costs),
    }
