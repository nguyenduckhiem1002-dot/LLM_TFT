"""Coherent per-comp proposals from observed resources; no speculative clicks."""

from collections import Counter
import re
from typing import Any, Dict, List, Sequence

from coach.decision_engine import econ_decision, legal_econ_actions
from coach.item_advisor import recommend_items
from coach.parser import GameState
from coach.vi_en_map import mapper, strip_accents


def _unit_name(raw: str) -> str:
    return re.sub(r"\s+\d+★.*$", "", re.sub(r"\[[^]]*]", "", raw)).strip()


def candidate_plans(
    state: GameState,
    comps: Sequence[Dict[str, Any]],
    held_items: List[str],
) -> List[Dict[str, Any]]:
    """Keep the meta scorer's locked/hysteresis ranking and ground each plan independently."""
    board = {strip_accents(_unit_name(u)) for u in state.board}
    bench = {strip_accents(_unit_name(u)) for u in state.bench}
    seen = board | bench
    actions = legal_econ_actions(state)
    plans = []
    for comp in comps[:3]:
        econ = econ_decision(state, comp)
        if econ["action"] not in actions:
            econ = {**econ, "action": "save", "rolls": 0}
        owned = Counter(map(strip_accents, (mapper.translate_item(i) for i in held_items)))
        if state.ocr_confidence == "low":
            owned.clear()
        item_advice = recommend_items(held_items, [comp])
        item_plan = []
        for option in item_advice.get("craftable", []):
            if not option.get("is_bis"):
                continue
            holder = next((h for h in option.get("holders", [])
                           if strip_accents(h) in board), None)
            if holder is None:
                continue
            original = next((u for u in state.board if strip_accents(_unit_name(u)) == strip_accents(holder)), "")
            worn = [it.strip() for it in re.findall(r"\[([^]]+)\]", original) for it in it.split(",")]
            already = {strip_accents(mapper.translate_item(it)) for it in worn}
            assigned = sum(row["holder"] == holder for row in item_plan)
            if len(worn) + assigned >= 3 or strip_accents(option["name"]) in already:
                continue
            recipe = option["recipe"]
            cost = Counter(map(strip_accents, recipe))
            if not (cost <= owned):
                continue
            owned.subtract(cost)
            item_plan.append({"name": option["name"], "holder": holder, "recipe": recipe})
        budget = state.gold if state.gold_fresh and state.shop_fresh and state.ocr_confidence != "low" else 0
        capacity = max(0, 9 - len(state.bench))
        buy = []
        comp_units = {strip_accents(u) for u in comp.get("units", [])}
        for slot in state.shop:
            cost = slot.cost
            if (capacity and cost is not None and cost > 0 and cost <= budget
                    and strip_accents(slot.name) in comp_units):
                buy.append(slot.name)
                budget -= cost
                capacity -= 1
        cells = {u: cell for u, cell in (comp.get("cells") or {}).items()
                 if strip_accents(u) in board and type(cell) is int and 1 <= cell <= 28}
        plans.append({
            "comp": comp["name"], "score": comp.get("score", 0),
            "action": econ["action"], "legal_actions": list(actions),
            "reserve": econ["reserve"], "buy": buy,
            "items": item_plan, "cells": cells,
            "carry_owned": strip_accents(comp.get("carry", "")) in seen,
        })
    return plans
