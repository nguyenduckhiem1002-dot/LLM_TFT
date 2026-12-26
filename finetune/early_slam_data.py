"""Generate early-slam holder exercises, pool-aware econ samples, and hard evaluation cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coach.config import DATA_DIR, SCRATCH_DIR, load_json
from coach.decision_engine import econ_decision
from coach.item_advisor import recommend_item_holder_instant, recommend_items
from coach.llm_client import SYSTEM_DECISION, build_item_holder_prompt, build_round_plan_prompt
from coach.parser import GameState
from finetune.prepare_data import prompt_key, training_record, write_jsonl


def _decision(prompt: str, reason: str, answer: Dict[str, Any]) -> Dict[str, Any]:
    content = f"<think>\n{reason}\n</think>\n\n" + json.dumps(answer, ensure_ascii=False)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_DECISION},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": content},
        ]
    }


def _meta_hint_line(items: List[str], early_slam: Dict[str, float]) -> str:
    ranked = sorted(
        items,
        key=lambda it: float(early_slam.get(it, 0.0)),
        reverse=True,
    )
    return "Gợi ý meta: " + ", ".join(
        f"{it} (slam {early_slam.get(it, 0.5):.2f})" for it in ranked[:3]
    )


def generate_early_slam(
    rounds_path: Optional[Path],
    bis: Dict[str, Any],
    comps: List[Dict[str, Any]],
    derived: Optional[Dict[str, Any]],
    costs: Dict[str, int],
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Generate stage 2-3 early-slam & item-holder examples with dynamic meta context."""
    rng = random.Random(seed)
    early_scores = (derived or {}).get("early_slam_scores") or {}
    records: List[Dict[str, Any]] = []

    # 1) Live rounds (stages 2-x and 3-x)
    if rounds_path and rounds_path.is_file():
        try:
            games = json.loads(rounds_path.read_text(encoding="utf-8"))
        except Exception:
            games = []
        for g in games:
            for r in g.get("rounds", []):
                stage = str(r.get("stage") or "")
                if not re.match(r"^[23]-[1-6]$", stage):
                    continue
                board_dict = r.get("board") or {}
                items = r.get("items") or []
                units = list(dict.fromkeys(str(v) for v in board_dict.values() if v))
                if not units or not isinstance(items, list) or not items:
                    continue
                ia = recommend_items(items, comps[:3], owned_units=units)
                craftable = ia.get("craftable") or []
                if not craftable:
                    continue
                top_item = craftable[0]["name"]
                adv = recommend_item_holder_instant(top_item, units, comps[:3])
                holder = adv["plan"].get("holder") or units[0]
                hint = _meta_hint_line([c["name"] for c in craftable[:3]], early_scores)
                prompt = f"Vòng {stage}.\n{hint}\n" + build_item_holder_prompt(top_item, units)
                records.append(training_record(_decision(prompt, adv.get("think", f"Ghép sớm {top_item} cho {holder}."), {"holder": holder})))

    # 2) Synthetic stage 2-3 early-slam boards from low-cost units + meta_comps
    low_units = [u for u, c in sorted(costs.items()) if c <= 3 and u in bis]
    if len(low_units) >= 4:
        for comp in comps[:20]:
            front_low = [u for u in comp.get("front", []) if costs.get(u, 4) <= 3]
            back_low = [u for u in low_units if u not in front_low]
            rng.shuffle(back_low)
            board = (front_low[:2] + back_low[:3])[:4]
            if len(board) < 3:
                continue
            cand_items: List[str] = []
            for u in board:
                cand_items.extend(bis.get(u, {}).get("items", [])[:2])
            cand_items = list(dict.fromkeys(i for i in cand_items if i))
            if not cand_items:
                continue
            cand_items.sort(key=lambda it: float(early_scores.get(it, 0.3)), reverse=True)
            item = cand_items[0]
            adv = recommend_item_holder_instant(item, board, [comp] + comps[:2])
            holder = adv["plan"].get("holder") or board[0]
            if holder not in board:
                holder = next((u for u in board if item in bis.get(u, {}).get("items", [])), board[0])
            stage = rng.choice(["2-1", "2-3", "2-5", "3-1", "3-2"])
            hint = _meta_hint_line(cand_items[:3], early_scores)
            prompt = f"Vòng {stage}.\n{hint}\n" + build_item_holder_prompt(item, board)
            records.append(training_record(_decision(
                prompt,
                f"Vòng {stage} ưu tiên ghép sớm {item} cho {holder} giữ máu.",
                {"holder": holder},
            )))

    return records


def generate_pool_econ(
    comps: List[Dict[str, Any]],
    costs: Dict[str, int],
    seed: int = 1,
) -> List[Dict[str, Any]]:
    """Generate economy decisions conditioned on explicit Pool: context lines."""
    del costs
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    suffix = 'Chọn cho vòng chuẩn bị này: save (giữ vàng lấy lãi), level (mua XP), roll (đổi shop tìm tướng). Nghĩ ngắn rồi trả JSON: {"action": "save|level|roll"}'
    scenarios = [
        ("3-2", 6, "0/36", 52, 78, "open", 14, 18, 22),
        ("4-1", 7, "24/48", 44, 62, "light", 8, 10, 26),
        ("4-2", 8, "0/68", 38, 28, "open", 7, 10, 24),
        ("3-5", 6, "12/36", 54, 72, "dead", 1, 18, 999),
        ("4-2", 7, "44/48", 56, 70, "heavy", 3, 10, 58),
    ]
    for i, comp in enumerate(comps[:12]):
        stage, lvl, xp, gold, hp, c_lvl, rem, pool_sz, eg = scenarios[i % len(scenarios)]
        carry = comp.get("carry") or "Carry"
        st = GameState(
            stage=stage, level=lvl, xp=xp, gold=gold, hp=hp,
            target_comp=comp.get("name"), target_comp_units=comp.get("units", []),
            pool_hint=f"{carry} còn {rem}/{pool_sz} bản, tranh {c_lvl}, cần ~{eg}v để lên 2★.",
        )
        econ = econ_decision(st, {**comp, "fit_level": "strong"})
        action = econ["action"]
        reason = econ["reason"]
        if c_lvl == "dead" and "lvl" in str(comp.get("playstyle", "")).lower() and action == "roll":
            action = "save"
            reason = f"Pool {carry} đã cạn ({rem}/{pool_sz}), giữ vàng để xoay bài."
        prompt = (
            f"Vòng {stage}. Level {lvl} (XP {xp}), vàng {gold}, máu {hp}.\n"
            f"Đội meta: {comp.get('name')} ({', '.join(comp.get('units', [])[:5])}).\n"
            f"Pool: {st.pool_hint}\n{suffix}"
        )
        records.append(training_record(_decision(prompt, reason, {"action": action})))
        rng.random()
    return records


def generate_hard_cases(
    comps: List[Dict[str, Any]],
    bis: Dict[str, Any],
    costs: Dict[str, int],
    seed: int = 999,
) -> List[Dict[str, Any]]:
    """Generate difficult held-out evaluation cases (heavy contest, low HP, awkward items)."""
    del bis, costs
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    suffix = 'Chọn cho vòng chuẩn bị này: save (giữ vàng lấy lãi), level (mua XP), roll (đổi shop tìm tướng). Nghĩ ngắn rồi trả JSON: {"action": "save|level|roll"}'
    for idx, comp in enumerate(comps[:12]):
        carry = comp.get("carry") or "Carry"
        # Case A: critical HP <= 25 with gold >= 20 -> must roll
        hp_a = 15 + (idx % 10)
        gold_a = 24 + rng.randint(0, 20)
        p_a = (
            f"Vòng 4-5. Level 7 (XP 10/48), vàng {gold_a}, máu {hp_a}.\n"
            f"Đội meta: {comp.get('name')}. Pool: {carry} còn 5/10 bản, tranh heavy, cần ~34v để lên 2★.\n{suffix}"
        )
        records.append(training_record(_decision(p_a, f"Máu nguy hiểm ({hp_a}), bắt buộc roll ổn định.", {"action": "roll"})))

        # Case B: healthy HP, stage 3-2 level 5, enough XP -> level
        gold_b = 34 + rng.randint(0, 12)
        p_b = (
            f"Vòng 3-2. Level 5 (XP 16/20), vàng {gold_b}, máu 78.\n"
            f"Đội meta: {comp.get('name')}. Pool: {carry} còn 9/10 bản, tranh open, cần ~22v để lên 2★.\n{suffix}"
        )
        records.append(training_record(_decision(p_b, "Đúng mốc 3-2 và chỉ thiếu 4 XP để lên cấp 6.", {"action": "level"})))

        # Case C: stage 2-3 high HP -> save interest
        gold_c = 22 + rng.randint(0, 8)
        p_c = (
            f"Vòng 2-3. Level 4 (XP 4/10), vàng {gold_c}, máu 88.\n"
            f"Đội meta: {comp.get('name')}. Pool: {carry} còn 10/10 bản, tranh open, cần ~20v để lên 2★.\n{suffix}"
        )
        records.append(training_record(_decision(p_c, "Máu cao ở đầu trận, tích lũy hướng mốc lợi tức.", {"action": "save"})))

    # Ensure build_round_plan_prompt compatibility is also exercised if needed
    _ = build_round_plan_prompt(GameState(stage="2-1", level=4, gold=10, hp=92))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate early-slam and hard-case datasets.")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "finetune")
    parser.add_argument("--rounds", type=Path, default=SCRATCH_DIR / "rounds.json")
    args = parser.parse_args()

    bis = load_json(DATA_DIR / "champion_bis.json", {}) or {}
    comps = load_json(DATA_DIR / "meta_comps.json", []) or []
    derived = load_json(DATA_DIR / "meta_derived.json", {}) or {}
    costs = load_json(DATA_DIR / "champion_costs.json", {}) or {}

    hard = generate_hard_cases(comps, bis, costs)
    hard_keys = {prompt_key(r) for r in hard}

    early = generate_early_slam(args.rounds, bis, comps, derived, costs)
    pool_econ = generate_pool_econ(comps, costs)
    combined = [r for r in (early + pool_econ) if prompt_key(r) not in hard_keys]

    write_jsonl(args.out_dir / "early_slam.jsonl", combined)
    write_jsonl(args.out_dir / "hard_cases.jsonl", hard)
    print(f"Wrote early_slam={len(combined)}, hard_cases={len(hard)} -> {args.out_dir}")


if __name__ == "__main__":
    main()
