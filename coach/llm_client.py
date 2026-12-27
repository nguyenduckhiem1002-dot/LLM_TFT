"""Client for local llama-server running TFT-Qwen3-0.6B with grounding & fallback."""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import requests

from contextlib import nullcontext
from coach.config import LLAMA_SERVER_URL
from coach.lazy_mlx import configured_server
from coach.parser import GameState
from coach.vi_en_map import strip_accents

SYSTEM_DECISION = (
    "Bạn là huấn luyện viên TFT Set 19 cấp Thách Đấu, điều khiển tool tự chơi. "
    "Đọc trạng thái và chỉ trả lời đúng một object JSON theo yêu cầu."
)
SYSTEM_KNOWLEDGE = "Bạn là chuyên gia TFT Set 19. Trả lời ngắn gọn, chính xác bằng tiếng Việt."
HTTP_SESSION = requests.Session()


def build_round_plan_prompt(state: GameState) -> str:
    max_board = state.max_board or state.level
    lines = [
        'Kế hoạch vòng chuẩn bị: tiết kiệm/lên cấp/roll, mua tướng nào trong shop, bán tướng nào ở hàng chờ, '
        'tướng nào vào sân (in), tướng nào ra hàng chờ (out), ai là carry, ghép đồ gì cho ai (items), ai đứng hàng trước (front). '
        'Nghĩ ngắn rồi trả JSON {"action": "save|level|roll", "buy": [], "sell": [], "in": [], "out": [], "carry": "", "items": {}, "front": []}.',
        f"Vòng {state.stage}. Level {state.level} (XP {state.xp}), vàng {state.gold}, máu {state.hp}, ra sân tối đa {max_board}."
        + (f" Chuỗi: {state.streak}." if state.streak else ""),
    ]
    if state.target_comp:
        units_str = ", ".join(state.target_comp_units) if state.target_comp_units else ""
        lines.append(f"Đội meta: {state.target_comp}" + (f" ({units_str})." if units_str else "."))
    else:
        lines.append("Đội: chưa rõ, carry chính chưa rõ.")

    lines.append("Trên sàn: " + (", ".join(state.board) if state.board else "chưa rõ") + ".")
    lines.append("Hàng chờ: " + (", ".join(state.bench) if state.bench else "trống") + ".")
    lines.append("Đồ chờ: " + (", ".join(state.items) if state.items else "không có") + ".")

    if state.shop:
        shop_str = ", ".join(
            f"{s.name} {s.cost}v" if s.cost else s.name for s in state.shop
        )
        lines.append(f"Shop: {shop_str}.")
    else:
        lines.append("Shop: trống.")

    if state.traits:
        traits_str = ", ".join(f"{k} {v}" for k, v in state.traits.items())
        lines.append(f"Tộc/hệ: {traits_str}.")

    if os.getenv("TFT_PROMPT_POOL") == "1" and state.pool_hint:
        lines.append(f"Pool: {state.pool_hint}")

    return "\n".join(lines)


def build_augment_prompt(state: GameState, augments: List[str]) -> str:
    lines = [f"Vòng {state.stage}."]
    if state.target_comp:
        units_str = ", ".join(state.target_comp_units) if state.target_comp_units else ""
        lines.append(f"Đội hình đang theo: {state.target_comp}" + (f" ({units_str})." if units_str else "."))
    lines.append("Lõi được chọn:")
    for idx, aug in enumerate(augments[:3], start=1):
        lines.append(f"{idx}) {aug}")
    lines.append('Chọn 1 lõi. Nghĩ ngắn rồi trả JSON: {"pick": 1|2|3}')
    return "\n".join(lines)


def build_item_holder_prompt(item_name: str, units: List[str]) -> str:
    units_str = ", ".join(units) if units else "chưa rõ"
    return (
        f"Đồ cần lắp: {item_name}.\n"
        f"Tướng trên sân: {units_str}.\n"
        'Ai nên cầm? Nghĩ ngắn rồi trả JSON: {"holder": "tên tướng"}'
    )


def _extract_think_and_json(text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Extract <think> block and last valid balanced JSON object from model output."""
    think = ""
    body = text
    if "</think>" in text:
        parts = text.split("</think>", 1)
        think = parts[0].replace("<think>", "").strip()
        body = parts[1].strip()
    elif "<think>" in text:
        think = text.replace("<think>", "").strip()
        body = ""

    parsed = None
    depth = 0
    start_idx = None
    in_string = False
    escape = False
    for idx, ch in enumerate(body):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start_idx is not None:
                candidate = body[start_idx:idx + 1]
                cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
                try:
                    obj = json.loads(cleaned)
                    if isinstance(obj, dict):
                        parsed = obj
                except json.JSONDecodeError:
                    pass
                start_idx = None
    return think, parsed


def _unit_base_name(entry: str) -> str:
    base = re.sub(r"\[[^\]]*\]", "", entry)
    base = re.sub(r"\s+\d+★.*$", "", base).strip()
    return base


def build_fallback_round_plan(
    state: GameState,
    top_comps: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Deterministic safe round plan when LLM output is unavailable or malformed."""
    if state.hp <= 30 and state.gold >= 10:
        action = "roll"
    elif state.gold >= 50 and state.level < 8:
        action = "level"
    else:
        action = "save"

    target_units = list(state.target_comp_units)
    carry = state.locked_carry or ""
    front: List[str] = []

    if top_comps and top_comps[0].get("fit_level") != "low":
        c0 = top_comps[0]
        if not target_units:
            target_units = list(c0.get("units", []))
        if not carry:
            carry = c0.get("carry", "")
        front = list(c0.get("front", []))[:4]

    target_norm = {strip_accents(u) for u in target_units}
    buy: List[str] = []
    remaining_gold = state.gold
    for slot in state.shop:
        if strip_accents(slot.name) in target_norm:
            cost = slot.cost or 1
            if remaining_gold >= cost:
                buy.append(slot.name)
                remaining_gold -= cost

    return {
        "action": action,
        "buy": buy,
        "sell": [],
        "in": [],
        "out": [],
        "carry": carry,
        "items": {},
        "front": front,
    }


def sanitize_round_plan(
    plan: Optional[Dict[str, Any]],
    state: GameState,
    top_comps: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], bool, List[str]]:
    """Validate and ground LLM round plan against actual observed state."""
    if not isinstance(plan, dict):
        return (
            build_fallback_round_plan(state, top_comps),
            True,
            ["Dùng gợi ý dự phòng (Rule) do AI trả JSON không hợp lệ hoặc đang bận."],
        )

    notes: List[str] = []
    clean = dict(plan)

    from coach.decision_engine import legal_econ_actions
    action = str(clean.get("action", "save")).strip().lower()
    if action not in legal_econ_actions(state):
        if action == "level" and state.gold < 4:
            notes.append("Không đủ 4 vàng để lên cấp — chuyển sang giữ vàng (save).")
        elif action == "roll" and state.gold < 2:
            notes.append("Không đủ 2 vàng để roll — chuyển sang giữ vàng (save).")
        else:
            notes.append("Trạng thái chưa xác nhận hoặc hành động không hợp lệ — giữ vàng.")
        action = "save"
    if state.hp <= 25 and state.gold >= 16 and action == "save":
        notes.append("Máu thấp (≤25) nhưng vẫn còn vàng — cân nhắc roll giữ máu.")
    clean["action"] = action

    # Ground buy list strictly to units present in current shop
    shop_by_norm = {strip_accents(s.name): s for s in state.shop}
    raw_buy = clean.get("buy") if isinstance(clean.get("buy"), list) else []
    grounded_buy: List[str] = []
    seen_buy = set()
    for u in raw_buy:
        u_norm = strip_accents(str(u))
        if u_norm in shop_by_norm and u_norm not in seen_buy:
            grounded_buy.append(shop_by_norm[u_norm].name)
            seen_buy.add(u_norm)
    clean["buy"] = grounded_buy

    # Hint affordable target-comp units in shop if missed by LLM
    if state.target_comp_units and state.shop:
        target_norm = {strip_accents(u) for u in state.target_comp_units}
        missed = [
            s.name for s in state.shop
            if strip_accents(s.name) in target_norm
            and strip_accents(s.name) not in seen_buy
            and (s.cost or 1) <= state.gold
        ]
        if missed:
            notes.append(f"Shop có tướng hợp bài mục tiêu: {', '.join(missed)}.")

    # Ground sell / in against bench, out against board
    bench_norm = {strip_accents(_unit_base_name(u)) for u in state.bench}
    board_norm = {strip_accents(_unit_base_name(u)) for u in state.board}

    for key in ("sell", "in"):
        vals = clean.get(key) if isinstance(clean.get(key), list) else []
        clean[key] = [
            str(u) for u in vals
            if bench_norm and strip_accents(_unit_base_name(str(u))) in bench_norm
        ]

    raw_out = clean.get("out") if isinstance(clean.get("out"), list) else []
    clean["out"] = [
        str(u) for u in raw_out
        if board_norm and strip_accents(_unit_base_name(str(u))) in board_norm
    ]

    if state.locked_carry:
        clean["carry"] = state.locked_carry

    return clean, False, notes


def check_llama_health() -> bool:
    try:
        r = requests.get(f"{LLAMA_SERVER_URL}/health", timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False


_managed_mlx = configured_server(LLAMA_SERVER_URL, check_llama_health)


def call_chat(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 280,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with _managed_mlx.request() if _managed_mlx else nullcontext():
        resp = HTTP_SESSION.post(
            f"{LLAMA_SERVER_URL}/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=30,
        )
    resp.raise_for_status()
    data = resp.json()
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    completion_tokens = usage.get("completion_tokens", 0)
    timings = data.get("timings", {})
    tok_per_sec = timings.get("predicted_per_second")
    if tok_per_sec is None and completion_tokens and elapsed_ms > 0:
        tok_per_sec = round(completion_tokens / (elapsed_ms / 1000.0), 1)
    elif tok_per_sec is not None:
        tok_per_sec = round(float(tok_per_sec), 1)

    return {
        "raw": content,
        "llm_ms": elapsed_ms,
        "completion_tokens": completion_tokens,
        "tokens_per_sec": tok_per_sec,
    }


def advise_round_plan(
    state: GameState,
    custom_prompt: Optional[str] = None,
    top_comps: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    prompt = custom_prompt or build_round_plan_prompt(state)
    try:
        res = call_chat(SYSTEM_DECISION, prompt, temperature=0.2, max_tokens=180)
        think, raw_plan = _extract_think_and_json(res["raw"])
        raw_text = res["raw"]
        llm_ms = res["llm_ms"]
        tokens_per_sec = res["tokens_per_sec"]
    except Exception as e:
        fallback_plan = build_fallback_round_plan(state, top_comps)
        return {
            "prompt": prompt,
            "think": "",
            "plan": fallback_plan,
            "raw": "",
            "llm_ms": 0.0,
            "tokens_per_sec": None,
            "is_fallback": True,
            "notes": [f"AI tạm thời không phản hồi ({e}) — dùng gợi ý dự phòng (Rule)."],
        }

    plan, is_fallback, notes = sanitize_round_plan(raw_plan, state, top_comps)
    return {
        "prompt": prompt,
        "think": think,
        "plan": plan,
        "raw": raw_text,
        "llm_ms": llm_ms,
        "tokens_per_sec": tokens_per_sec,
        "is_fallback": is_fallback,
        "notes": notes,
    }


def advise_augment(state: GameState, augments: List[str]) -> Dict[str, Any]:
    prompt = build_augment_prompt(state, augments)
    res = call_chat(SYSTEM_DECISION, prompt, temperature=0.2, max_tokens=96)
    think, plan = _extract_think_and_json(res["raw"])

    max_pick = min(3, len(augments))
    pick_val: Optional[int] = None
    if isinstance(plan, dict) and plan.get("pick") is not None:
        try:
            cand = int(plan["pick"])
            if 1 <= cand <= max_pick:
                pick_val = cand
        except (TypeError, ValueError):
            pick_val = None

    if pick_val is None:
        body = res["raw"].split("</think>")[-1]
        m = re.search(r"\b([1-3])\b", body)
        if m:
            cand = int(m.group(1))
            if 1 <= cand <= max_pick:
                pick_val = cand

    uncertain = pick_val is None
    safe_plan = {"pick": pick_val}
    return {
        "prompt": prompt,
        "think": think,
        "plan": safe_plan,
        "uncertain": uncertain,
        "raw": res["raw"],
        "llm_ms": res["llm_ms"],
        "tokens_per_sec": res["tokens_per_sec"],
    }


def advise_item_holder(item_name: str, units: List[str]) -> Dict[str, Any]:
    prompt = build_item_holder_prompt(item_name, units)
    res = call_chat(SYSTEM_DECISION, prompt, temperature=0.2, max_tokens=180)
    think, plan = _extract_think_and_json(res["raw"])
    return {
        "prompt": prompt,
        "think": think,
        "plan": plan,
        "raw": res["raw"],
        "llm_ms": res["llm_ms"],
        "tokens_per_sec": res["tokens_per_sec"],
    }


def ask_knowledge(question: str) -> Dict[str, Any]:
    from coach.item_advisor import RECIPES, SHORT_VI_BY_EN
    q = strip_accents(question)
    if any(term in q for term in ("ghep", "manh", "cong thuc", "recipe")):
        recipes = [f"{vi} = {SHORT_VI_BY_EN[a]} + {SHORT_VI_BY_EN[b]}"
                   for (a, b), (en, vi) in RECIPES.items()
                   if strip_accents(en) in q or strip_accents(vi) in q]
        if recipes:
            return {"answer": "\n".join(recipes), "think": "", "llm_ms": 0, "tokens_per_sec": None}
    res = call_chat(SYSTEM_KNOWLEDGE, question, temperature=0.3, max_tokens=260)
    think, _ = _extract_think_and_json(res["raw"])
    answer = res["raw"].split("</think>")[-1].strip() if "</think>" in res["raw"] else res["raw"].strip()
    return {
        "answer": answer,
        "think": think,
        "llm_ms": res["llm_ms"],
        "tokens_per_sec": res["tokens_per_sec"],
    }


def explain_plan(prompt: str) -> Dict[str, Any]:
    """Explain the deterministic decision plan concisely on user demand."""
    res = call_chat(SYSTEM_KNOWLEDGE, prompt, temperature=0.3, max_tokens=220)
    answer = res["raw"].split("</think>")[-1].strip() if "</think>" in res["raw"] else res["raw"].strip()
    return {
        "explanation": answer,
        "llm_ms": res["llm_ms"],
        "tokens_per_sec": res["tokens_per_sec"],
    }
