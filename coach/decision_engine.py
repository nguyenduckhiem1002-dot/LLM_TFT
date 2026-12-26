"""Deterministic real-time decision engine for TFT Coach (0ms, no LLM blocking)."""

from collections import Counter
import math
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from coach.parser import GameState
from coach.pool_math import (
    contested_level as calc_contested_level,
    expected_gold_to_hit as calc_expected_gold,
    hit_distribution,
    pool_size_for_cost,
    remaining_copies,
    tier_remaining,
)
from coach.vi_en_map import strip_accents

SHOP_ODDS: Dict[int, Tuple[int, int, int, int, int]] = {
    1: (100, 0, 0, 0, 0),
    2: (100, 0, 0, 0, 0),
    3: (75, 25, 0, 0, 0),
    4: (55, 30, 15, 0, 0),
    5: (45, 33, 20, 2, 0),
    6: (30, 40, 25, 5, 0),
    7: (19, 30, 35, 15, 1),
    8: (18, 25, 32, 22, 3),
    9: (15, 20, 25, 30, 10),
    10: (5, 10, 20, 40, 25),
}

CHAMPS_PER_COST: Dict[int, int] = {1: 14, 2: 13, 3: 13, 4: 12, 5: 8}

LEVEL_CURVE: List[Tuple[Tuple[int, int], int]] = [
    ((2, 1), 4),
    ((2, 5), 5),
    ((3, 2), 6),
    ((4, 1), 7),
    ((4, 2), 8),
    ((5, 2), 9),
]


def _parse_stage_tuple(stage: Optional[str]) -> Tuple[int, int]:
    if not stage:
        return (1, 1)
    m = re.search(r"([1-8])-(\d+)", stage.strip())
    if not m:
        return (1, 1)
    return (int(m.group(1)), int(m.group(2)))


def _parse_xp_cost(xp_str: Optional[str]) -> Optional[int]:
    if not xp_str:
        return None
    m = re.search(r"(\d+)\s*/\s*(\d+)", xp_str)
    if not m:
        return None
    cur = int(m.group(1))
    need = int(m.group(2))
    if need <= cur:
        return 0
    return math.ceil((need - cur) / 4.0) * 4


def legal_econ_actions(state: GameState) -> tuple[str, ...]:
    """Allowed macro actions under the current observed resources."""
    allowed = ["save"]
    if not state.gold_fresh or not state.hp_fresh or state.ocr_confidence == "low":
        return tuple(allowed)
    if state.xp_fresh and state.gold >= 4 and state.level < 10 and not state.stage.startswith("1-"):
        allowed.append("level")
    if state.shop_fresh and state.shop and state.gold >= 2 and not state.stage.startswith("1-"):
        allowed.append("roll")
    return tuple(allowed)


def plan_type(comp: Optional[Dict[str, Any]]) -> Tuple[str, int]:
    """Classify comp playstyle into (kind, target_level)."""
    if not comp or comp.get("fit_level") == "low":
        return ("standard", 8)
    ps = strip_accents(str(comp.get("playstyle", "")))
    m = re.search(r"lvl\s*(\d+)", ps)
    if m:
        return ("reroll", int(m.group(1)))
    if "fast 9" in ps:
        return ("fast9", 9)
    if "fast 8" in ps:
        return ("fast8", 8)
    return ("standard", 8)


def econ_decision(state: GameState, comp: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute deterministic econ action: save / level / roll, reserve, rolls, target level."""
    stg = _parse_stage_tuple(state.stage)
    gold = max(0, int(state.gold or 0))
    level = max(1, int(state.level or 1))
    hp = int(state.hp if state.hp is not None else 100)
    xp_cost = _parse_xp_cost(state.xp)
    kind, target_lvl = plan_type(comp)

    desired = level
    for curve_stg, curve_lvl in LEVEL_CURVE:
        if curve_lvl == 9 and kind != "fast9":
            continue
        if stg >= curve_stg:
            desired = curve_lvl
    if kind == "reroll":
        desired = min(desired, target_lvl)

    action = "save"
    reserve = min(50, (gold // 10 + 1) * 10)
    level_target = desired
    reason = ""

    # 1. Stage 1: never roll
    if stg[0] == 1:
        action = "save"
        reserve = 0
        reason = "Giai đoạn 1: mua cặp/tướng mạnh, không roll."
    # Buy an immediate board slot before rolling down. Don't sink gold
    # into a partial level or rely on the initial placeholder XP bar.
    elif (0 < hp <= 35 and stg >= (3, 2) and 5 <= level < (8 if stg >= (4, 1) else 7)
          and state.xp_fresh and state.hp_fresh and state.gold_fresh
          and xp_cost and xp_cost > 0 and state.xp != "0/2"
          and gold >= xp_cost + (16 if hp <= 20 else 24)):
        action = "level"
        level_target = level + 1
        reserve = gold - xp_cost
        reason = f"Còn {hp} máu, lên cấp {level_target} ngay để thêm tướng rồi roll với {reserve} vàng."
    elif hp <= 35:
        action = "roll"
        reserve = 0
        reason = f"Máu nguy hiểm ({hp} ♥) — roll hết giữ máu."
    elif (stg >= (3, 5) and hp <= 40 and level < 7 and xp_cost and gold >= xp_cost + 30
          and kind == "reroll" and level >= target_lvl):
        action = "level"
        level_target = level + 1
        reserve = gold - xp_cost
        reason = f"Giữ máu, thêm một tướng và còn {reserve}v tìm chủ lực."
    # 3. Level up on curve
    elif level < desired and xp_cost is not None and xp_cost > 0 and gold >= xp_cost and gold >= 4:
        action = "level"
        reserve = max(0, gold - xp_cost)
        level_target = desired
        reason = f"Đủ {xp_cost}v lên cấp {desired} đúng nhịp vòng {state.stage}."
    elif ((2, 3) <= stg < (3, 2) and hp <= 75 and level in (4, 5)
          and xp_cost and xp_cost <= 8 and gold >= xp_cost + 4
          and (kind != "reroll" or level < target_lvl)):
        action = "level"
        level_target = level + 1
        reserve = gold - xp_cost
        reason = f"Giữ máu ({hp} ♥), lên cấp {level_target} sớm để thêm tướng."
    # 4. Reroll comp at target level
    elif kind == "reroll" and level >= target_lvl and (
        (target_lvl <= 6 and stg >= (3, 1)) or (target_lvl >= 7 and stg >= (3, 5))
    ):
        if gold >= 50 or (stg >= (4, 1) and gold >= 30):
            reserve = 20 if hp <= 40 else (30 if stg >= (4, 1) else 50)
            action = "roll"
            reason = f"Bài reroll Lv {target_lvl}: roll giữ mốc {reserve}v để hoàn thiện 3★."
        else:
            action = "save"
            reserve = 50
            reason = f"Bài reroll Lv {target_lvl}: tích lũy lên 50v để slow-roll."
    # 5. Fast 8 / Standard at Lv 8 (4-2+), or Fast 9 at Lv 9 (5-1+)
    elif (
        (kind in ("fast8", "standard") and level >= 8 and stg >= (4, 2))
        or (kind == "fast9" and level >= 9 and stg >= (5, 1))
    ):
        if gold >= 2:
            action = "roll"
            reserve = 20 if hp >= 70 else 10
            reason = f"Đã đạt Lv {level} — roll hoàn thiện đội hình (giữ {reserve}v)."
        else:
            action = "save"
            reserve = 0
            reason = "Không đủ vàng roll — tích lũy lại."
    # 6. Standard mid-late stabilization at Lv 7 (4-1 / 4-2)
    elif kind == "standard" and stg in ((4, 1), (4, 2)) and level >= 7:
        if gold >= 2:
            action = "roll"
            reserve = 30 if hp >= 60 else 20
            reason = f"Vòng {state.stage} Lv {level} — roll ổn định khung bài (giữ {reserve}v)."
        else:
            action = "save"
            reserve = 0
            reason = "Không đủ vàng roll — tích lũy lại."
    # 7. Low HP stabilize
    elif hp <= 40 and gold > 20:
        action = "roll"
        reserve = 20
        reason = "Máu thấp — roll giữ máu."
    # 8. Excess gold above 60 at/above curve
    elif gold > 60 and level >= desired:
        action = "roll"
        reserve = 50
        reason = "Vàng dư trên 60v — roll phần dư, giữ mốc lợi tức 50v."
    # 9. Default save for interest
    else:
        action = "save"
        next_milestone = min(50, (gold // 10 + 1) * 10)
        reserve = next_milestone
        if gold >= 50:
            reason = "Giữ 50v tối đa lợi tức, chờ lên cấp hoặc roll đúng nhịp."
        else:
            reason = f"Tích lũy hướng tới mốc lợi tức {next_milestone}v."

    # Safety guards
    if action == "level" and gold < 4:
        action = "save"
        reason = "Không đủ 4v để lên cấp — giữ vàng."
    elif action == "roll" and gold < 2:
        action = "save"
        reason = "Không đủ 2v để roll — giữ vàng."

    rolls = max(0, (gold - reserve) // 2) if action == "roll" else 0
    return {
        "action": action,
        "reserve": reserve,
        "rolls": rolls,
        "level_target": level_target,
        "xp_cost": xp_cost,
        "reason": reason,
    }


def _unit_role_and_priority(name: str, comp: Optional[Dict[str, Any]]) -> Tuple[str, int]:
    if not comp:
        return ("Khung bài", 1)
    norm_u = strip_accents(name)
    carry = strip_accents(comp.get("carry", ""))
    three_star = {strip_accents(u) for u in comp.get("three_star", [])}
    front = {strip_accents(u) for u in comp.get("front", [])}
    if norm_u == carry or norm_u in three_star:
        return ("Carry" if norm_u == carry else "3★", 3)
    if norm_u in front:
        return ("Hàng trước", 2)
    return ("Khung bài", 1)


def shop_marks(
    state: GameState,
    top_comps: List[Dict[str, Any]],
    owned: Counter,
    cost_of: Callable[[str], Optional[int]],
) -> List[Dict[str, Any]]:
    """Compute per-slot buy/flex/pair/skip recommendations with gold budget."""
    stg = _parse_stage_tuple(state.stage)
    comp1 = None
    if top_comps and (top_comps[0].get("is_locked") or top_comps[0].get("fit_level") != "low"):
        comp1 = top_comps[0]

    comp1_units = {strip_accents(u) for u in comp1.get("units", [])} if comp1 else set()
    comp1_3star = {strip_accents(u) for u in comp1.get("three_star", [])} if comp1 else set()

    flex_comps: List[Tuple[int, Dict[str, Any], set]] = []
    for idx, c in enumerate(top_comps[1:3], start=2):
        flex_comps.append((idx, c, {strip_accents(u) for u in c.get("units", [])}))

    owned_norm: Dict[str, int] = {}
    for k, v in owned.items():
        nk = strip_accents(k)
        owned_norm[nk] = owned_norm.get(nk, 0) + v

    offered = Counter(strip_accents(s.name) for s in state.shop if s.name)
    marks: List[Dict[str, Any]] = []
    for idx, slot_obj in enumerate(state.shop, start=1):
        slot_idx = slot_obj.slot if slot_obj.slot is not None else idx
        name = slot_obj.name
        norm_name = strip_accents(name)
        cost = slot_obj.cost or cost_of(name) or 1
        owned_cnt = owned_norm.get(norm_name, 0)

        mark = "skip"
        label = "BỎ"
        reason = ""
        priority = 1
        in_three_star = norm_name in comp1_3star

        if norm_name in comp1_units:
            role, priority = _unit_role_and_priority(name, comp1)
            mark = "buy"
            label = "MUA"
            reason = f"Đội #1 · {role}"
        else:
            matched_flex = None
            for comp_rank, flex_c, flex_units in flex_comps:
                if norm_name in flex_units:
                    matched_flex = (comp_rank, flex_c)
                    break
            if matched_flex is not None:
                comp_rank, flex_c = matched_flex
                role, priority = _unit_role_and_priority(name, flex_c)
                in_three_star = in_three_star or (
                    norm_name in {strip_accents(u) for u in flex_c.get("three_star", [])}
                )
                mark = "flex"
                label = f"MUA #{comp_rank}"
                reason = f"Đội #{comp_rank} · {role}"
            elif owned_cnt >= 1 and stg < (4, 1):
                mark = "pair"
                label = "CẶP"
                reason = f"Có {owned_cnt} bản — lên 2★"
                priority = 1

        early = stg < (3,1)
        can_finish = (early and owned_cnt < 3 and offered[norm_name]+owned_cnt >= 3
                      and cost*(3-owned_cnt) <= int(state.gold or 0))
        survival = state.hp_fresh and 0 < (state.hp or 0) <= 35
        if can_finish or (owned_cnt == 2 and (stg < (4, 1) or norm_name in comp1_units or survival)):
            mark, label, priority = "buy", "LÊN 2★", 10
            priority += 3 * (norm_name in comp1_units) + owned_cnt
            reason = "Hoàn thành 2★ giữ máu"
        elif (early and cost <= 2 and owned_cnt+offered[norm_name]>=2 and owned_cnt<2
              and cost*(2-owned_cnt)<=int(state.gold or 0)):
            if mark != "buy":
                mark, label = "pair", "CẶP"
            priority = 5
            reason = "Giữ cặp giá rẻ để lên 2★"
        elif (stg < (3, 1) and cost <= min(2, int(state.gold or 0)) and name and not owned_cnt
              and sum(owned_norm.values()) < int(state.level or 1) and mark != "buy"):
            mark, label, priority = "buy", "GIỮ MÁU", 2
            reason = "Bổ sung tướng rẻ khi thiếu quân"
        if comp1 and comp1.get("is_locked") and norm_name not in comp1_units:
            mark, label, reason = "skip", "BỎ", "Ngoài đội hình đã chốt"
        if owned_cnt >= 9:
            mark = "skip"
            label = "BỎ"
            reason = "Đã đủ 3★"
        elif owned_cnt >= 3 and not in_three_star:
            mark = "skip"
            label = "BỎ"
            reason = "Đã 2★"

        marks.append({
            "slot": slot_idx,
            "name": name,
            "cost": cost,
            "mark": mark,
            "label": label,
            "reason": reason,
            "affordable": True,
            "_priority": priority,
        })

    # Gold budget allocation sorted by mark rank then role priority
    mark_order = {"buy": 0, "flex": 1, "pair": 2}
    non_skip = [m for m in marks if m["mark"] != "skip"]
    # Keep the two or three purchases required by a merge together.
    first_slot = {}
    for m in non_skip:
        first_slot.setdefault(m["name"], m["slot"])
    non_skip.sort(key=lambda m: (0 if m["_priority"]>=5 else mark_order.get(m["mark"],9),
                                 -m["_priority"], first_slot[m["name"]]))
    available = max(0, int(state.gold or 0))
    fillers = max(0, int(state.level or 1) - sum(owned_norm.values()))
    projected = Counter(owned_norm)
    blocked = set()
    for rank, m in enumerate(non_skip):
        m["buy_order"] = rank
        unit = strip_accents(m["name"])
        if m["label"] == "LÊN 2★" and projected[unit] < 3:
            if (3-projected[unit])*m["cost"] > available:
                blocked.add(unit)
            if unit in blocked:
                m["affordable"] = False
                continue
        if (m["label"] == "GIỮ MÁU" and (not fillers or projected[unit])) or (
            projected[unit] >= (9 if unit in comp1_3star else 3)
        ):
            m.update(mark="skip", label="BỎ", reason="Đủ quân")
            continue
        if m["cost"] <= available:
            m["affordable"] = True
            available -= m["cost"]
            if not projected[unit]:
                fillers = max(0, fillers - 1)
            projected[unit] += 1
        else:
            m["affordable"] = False
            m["label"] = f"{m['label']} (thiếu vàng)"

    for m in marks:
        m.pop("_priority", None)
    return marks


def pool_plan(
    comp: Optional[Dict[str, Any]],
    owned: Counter,
    flow: Dict[str, Dict[str, Any]],
    cost_of: Callable[[str], Optional[int]],
) -> List[Dict[str, Any]]:
    """Build target champion pool checklist for the current comp."""
    if not comp:
        return []
    three_star = {strip_accents(u) for u in comp.get("three_star", [])}
    owned_norm = {strip_accents(k): v for k, v in owned.items()}
    flow_norm = {strip_accents(k): v for k, v in flow.items()}

    rows: List[Tuple[int, int, Dict[str, Any]]] = []
    for unit in comp.get("units", []):
        norm_u = strip_accents(unit)
        role, priority = _unit_role_and_priority(unit, comp)
        own_cnt = owned_norm.get(norm_u, 0)
        need = 9 if norm_u in three_star else 3
        fl = flow_norm.get(norm_u, {})
        missing = max(0, need - own_cnt)
        rows.append((
            priority,
            missing,
            {
                "name": unit,
                "cost": cost_of(unit),
                "role": role,
                "owned": own_cnt,
                "need": need,
                "seen": fl.get("seen", 0),
                "ratio": fl.get("ratio"),
                "flow": fl.get("flow", "bt"),
            },
        ))

    rows.sort(key=lambda r: (-r[0], -r[1]))
    return [r[2] for r in rows]


def pool_report(
    state: GameState,
    comp: Optional[Dict[str, Any]],
    owned: Counter,
    scouted: Counter,
    rivals: Counter,
    cost_of: Callable[[str], Optional[int]],
) -> Dict[str, Any]:
    """Compute Hypergeometric hit probability and expected gold to hit for comp targets."""
    if not comp:
        return {"targets": [], "contested_level": "open", "expected_gold_to_hit": None}

    level = max(1, min(10, int(state.level or 1)))
    three_star = {strip_accents(u) for u in comp.get("three_star", [])}
    carry_norm = strip_accents(comp.get("carry", ""))
    owned_norm = {strip_accents(k): int(v) for k, v in owned.items()}
    scout_norm = {strip_accents(k): int(v) for k, v in scouted.items()}
    rival_norm = {strip_accents(k): int(v) for k, v in rivals.items()}

    raw_targets: List[str] = []
    for u in [comp.get("carry", ""), *comp.get("three_star", []), *comp.get("front", [])]:
        if u and u not in raw_targets:
            raw_targets.append(u)

    total_removed_by_cost: Dict[int, int] = {}
    for u_name, cnt in owned_norm.items():
        c = max(1, min(5, int(cost_of(u_name) or 3)))
        total_removed_by_cost[c] = total_removed_by_cost.get(c, 0) + cnt
    for u_name, cnt in scout_norm.items():
        c = max(1, min(5, int(cost_of(u_name) or 3)))
        total_removed_by_cost[c] = total_removed_by_cost.get(c, 0) + cnt

    severity = {"open": 0, "light": 1, "heavy": 2, "dead": 3}
    worst_level = "open"
    primary_eg: Optional[float] = None
    targets_out: List[Dict[str, Any]] = []
    kind = plan_type(comp)[0]

    for unit in raw_targets:
        norm_u = strip_accents(unit)
        cost = max(1, min(5, int(cost_of(unit) or 3)))
        own_cnt = owned_norm.get(norm_u, 0)
        sc_cnt = scout_norm.get(norm_u, 0)
        rv_cnt = rival_norm.get(norm_u, 0)
        target_copies = 9 if norm_u in three_star else 3
        if own_cnt < 3:
            need = 3 - own_cnt
        elif norm_u in three_star and own_cnt < 9:
            need = 9 - own_cnt
        else:
            need = 0

        pool = pool_size_for_cost(cost)
        rem = remaining_copies(cost, own_cnt, sc_cnt)
        R = tier_remaining(cost, removed_total=total_removed_by_cost.get(cost, 0))
        dist = hit_distribution(level, cost, rem, R)
        p_hit_shop = round(1.0 - dist[0], 4)
        eg = calc_expected_gold(level, cost, rem, R, need) if need > 0 else 0.0
        impossible = math.isinf(eg)
        eg_json = None if impossible else round(eg, 1)
        c_lvl = calc_contested_level(rv_cnt, sc_cnt, pool, rem, max(1, need) if own_cnt < target_copies else 0)

        entry: Dict[str, Any] = {
            "name": unit,
            "cost": cost,
            "owned": own_cnt,
            "need": need,
            "remaining": rem,
            "p_hit_shop": p_hit_shop,
            "expected_gold": eg_json,
            "contested": c_lvl,
        }
        if impossible:
            entry["impossible"] = True
        targets_out.append(entry)

        if norm_u == carry_norm or norm_u in three_star:
            if severity[c_lvl] > severity[worst_level]:
                worst_level = c_lvl
        if (kind == "reroll" and norm_u in three_star and primary_eg is None) or (
            norm_u == carry_norm and primary_eg is None
        ):
            primary_eg = eg_json

    return {
        "targets": targets_out,
        "contested_level": worst_level,
        "expected_gold_to_hit": primary_eg,
    }


def build_engine_advice(
    state: GameState,
    top_comps: List[Dict[str, Any]],
    tracker: Any,
    item_advice: Optional[Dict[str, Any]] = None,
    scout_counts: Optional[Tuple[Counter, Counter]] = None,
    joint_plans: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Assemble full deterministic round advice in the existing advice shape."""
    comp1 = None
    if top_comps:
        if state.locked_comp:
            comp1 = next((c for c in top_comps if c["name"] == state.locked_comp), top_comps[0])
        elif top_comps[0].get("fit_level") != "low":
            comp1 = top_comps[0]

    econ = econ_decision(state, comp1)
    scouted, rivals = scout_counts if scout_counts is not None else (Counter(), Counter())
    pool = pool_report(state, comp1, tracker.owned, scouted, rivals, tracker.cost_of)
    pivot_hint = False
    if comp1 and plan_type(comp1)[0] == "reroll" and pool["contested_level"] == "dead" and econ["action"] == "roll":
        econ["action"] = "save"
        econ["rolls"] = 0
        econ["reason"] = "Pool cạn – cân nhắc pivot."
        pivot_hint = True

    marks = shop_marks(state, top_comps, tracker.owned, tracker.cost_of)
    buy_list = [m["name"] for m in marks if m["mark"] in ("buy", "flex", "pair") and m["affordable"]]

    carry = state.locked_carry or (comp1.get("carry", "") if comp1 else "")
    front = list(comp1.get("front", []))[:4] if comp1 else []

    items_map: Dict[str, str] = {}
    for cr in (item_advice or {}).get("craftable", []):
        if cr.get("is_bis") and cr.get("holders"):
            holder = cr["holders"][0]
            if holder not in items_map:
                items_map[holder] = cr["name"]
            if len(items_map) >= 2:
                break
    selected = next((p for p in (joint_plans or []) if comp1 and p["comp"] == comp1["name"]), None)
    if selected and selected["items"]:
        items_map = {}
        for row in selected["items"]:
            items_map.setdefault(row["holder"], row["name"])
            if len(items_map) >= 2:
                break
    if not items_map:
        # No held components entered: still suggest the comp's BIS slam order.
        for g in (item_advice or {}).get("auto_slam_guide", []):
            its = g.get("items") or []
            if its and g.get("holder"):
                items_map[g["holder"]] = f"{its[0]['name']} ({its[0]['short_recipe']})"
            if len(items_map) >= 2:
                break

    notes: List[str] = []
    if state.hp <= 25 and state.gold >= 16 and econ["action"] == "save":
        notes.append("Máu thấp (≤25) nhưng vẫn còn vàng — cân nhắc roll giữ máu.")
    if (
        pool["expected_gold_to_hit"] is not None
        and pool["expected_gold_to_hit"] > (state.gold or 0) + 30
        and pool["contested_level"] == "heavy"
    ):
        notes.append(f"Pool bị tranh mạnh — cần ~{pool['expected_gold_to_hit']}v để hoàn thành.")
    tracker_events = tracker.to_dict().get("events", [])
    notes.extend(tracker_events[-3:])

    plan_dict: Dict[str, Any] = {
        "action": econ["action"],
        "reserve": econ["reserve"],
        "rolls": econ["rolls"],
        "level_target": econ["level_target"],
        "buy": buy_list,
        "sell": [],
        "in": [],
        "out": [],
        "carry": carry,
        "items": items_map,
        "front": front,
    }
    if pivot_hint:
        plan_dict["pivot_hint"] = True

    return {
        "plan": plan_dict,
        "think": econ["reason"],
        "notes": notes,
        "pool": pool,
        "source": "engine",
        "is_fallback": False,
        "llm_ms": 0.0,
        "tokens_per_sec": None,
    }


def stage_lineup(state, comp, owned):
    """Pick a playable roster from known units, with a front/back split."""
    from coach.item_advisor import load_champion_bis
    bis = load_champion_bis()
    comp = comp or {}
    pool = Counter(owned)
    board = set()
    for entry in state.board + state.bench:
        name = re.split(r"\s*\[|\s+\d+★", entry)[0].strip()
        if not name:
            continue
        if entry in state.board:
            board.add(name)
        count = 9 if "3★" in entry else 3 if "2★" in entry else 1
        pool[name] = max(pool[name], count)
    phase = _parse_stage_tuple(state.stage)[0]
    size = max(1, state.max_board or state.level or 1)
    def strength(name):
        stars = int(pool[name] >= 3) + int(pool[name] >= 9)
        core = 2 * (name == comp.get("carry")) + (name in comp.get("units", []))
        return stars * (6 if phase <= 2 else 4) + core * min(phase, 4), name in board
    ranked = sorted(pool, key=strength, reverse=True)
    tanks = [n for n in ranked if n in comp.get("front", []) or (
        n != comp.get("carry") and bis.get(n, {}).get("role") == "front")]
    chosen = tanks[:size // 2]
    back = [n for n in ranked if n not in tanks]
    if size > 1 and back:
        chosen.append(back[0])
    chosen.extend([n for n in ranked if n not in chosen][:size-len(chosen)])
    return {"front": [n for n in chosen if n in tanks],
            "back": [n for n in chosen if n not in tanks]}
