"""Generate DPO preference pairs from reviewed actions; heuristic examples are opt-in."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coach.config import SCRATCH_DIR
from coach.llm_client import SYSTEM_DECISION
from finetune.metrics import strict_object, valid_shape
from finetune.prepare_data import write_jsonl

ACTION_SUFFIX = (
    'Chọn cho vòng chuẩn bị này: save (giữ vàng lấy lãi), level (mua XP), '
    'roll (đổi shop tìm tướng). Nghĩ ngắn rồi trả JSON: {"action": "save|level|roll"}'
)


def _format_completion(reason: str, obj: Dict[str, Any]) -> str:
    return f"<think>\n{reason}\n</think>\n\n" + json.dumps(obj, ensure_ascii=False)


def _is_valid_pair(chosen: str, rejected: str, expected_schema: Dict[str, Any]) -> bool:
    c_obj = strict_object(chosen)
    r_obj = strict_object(rejected)
    if c_obj is None or r_obj is None:
        return False
    if c_obj == r_obj:
        return False
    return valid_shape(c_obj, expected_schema) and valid_shape(r_obj, expected_schema)


def _pairs_from_strategy(strategy_path: Optional[Path]) -> List[Dict[str, Any]]:
    if not strategy_path or not strategy_path.is_file():
        return []
    try:
        entries = json.loads(strategy_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    pairs: List[Dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        stage, code, evidence = item[0], item[1], item[2]
        if code != "roll" or not isinstance(evidence, dict):
            continue
        h, g, l, reserve = (evidence.get(k) for k in ("hp", "gold", "level", "reserve"))
        if not (all(type(n) is int for n in (h, g, l, reserve)) and 0 < h <= 35 and 10 <= g <= 200 and 1 <= l <= 11):
            continue
        user_txt = (
            f"Vòng {stage}. Level {l}, vàng {g}, máu {h}. Dự trữ {reserve} vàng. "
            f"Sân yếu, hàng chờ còn chỗ, cần ổn định ngay.\n{ACTION_SUFFIX}"
        )
        chosen = _format_completion("Máu nguy hiểm và còn vàng, cần roll ổn định.", {"action": "roll"})
        rejected = _format_completion("Giữ vàng lấy lãi.", {"action": "save"})
        if _is_valid_pair(chosen, rejected, {"action": "save"}):
            pairs.append({
                "prompt": [{"role": "system", "content": SYSTEM_DECISION}, {"role": "user", "content": user_txt}],
                "chosen": chosen,
                "rejected": rejected,
                "weight": 1.5,
            })
    return pairs


def _pairs_from_rounds(rounds_path: Optional[Path]) -> List[Dict[str, Any]]:
    if not rounds_path or not rounds_path.is_file():
        return []
    try:
        games = json.loads(rounds_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []

    pairs: List[Dict[str, Any]] = []
    for game in games:
        for row in game.get("rounds", []):
            # Losing a round is not evidence that the last action was wrong.
            reviewed_action = row.get("reviewed_action")
            plans = row.get("plans") or []
            if reviewed_action not in ("save", "level", "roll") or not plans:
                continue
            last_plan = plans[-1]
            if not isinstance(last_plan, list) or len(last_plan) < 4:
                continue
            hp, gold, level, bot_action = last_plan[:4]
            if bot_action not in ("save", "level", "roll") or reviewed_action == bot_action:
                continue
            if not all(type(n) is int for n in (hp, gold, level)):
                continue
            stage = str(row.get("stage") or "3-2")
            user_txt = f"Vòng {stage}. Level {level}, vàng {gold}, máu {hp}.\n{ACTION_SUFFIX}"
            chosen = _format_completion(str(row.get("review_reason") or "Quyết định đã được duyệt."),
                                        {"action": reviewed_action})
            rejected = _format_completion(f"Chọn {bot_action}.", {"action": bot_action})
            if _is_valid_pair(chosen, rejected, {"action": "save"}):
                pairs.append({
                    "prompt": [{"role": "system", "content": SYSTEM_DECISION},
                               {"role": "user", "content": user_txt}],
                    "chosen": chosen, "rejected": rejected, "weight": 1.2,
                })
    return pairs


def _synthetic_principle_pairs() -> List[Dict[str, Any]]:
    cases = [
        ("Vòng 4-3. Level 7 (XP 12/48), vàng 32, máu 24.\n" + ACTION_SUFFIX,
         "roll", "Máu dưới 35, ưu tiên roll ổn định giữ máu.", "save", "Giữ vàng lấy lãi."),
        ("Vòng 1-3. Level 3 (XP 2/6), vàng 8, máu 100.\n" + ACTION_SUFFIX,
         "save", "Giai đoạn 1 không roll, tích vàng.", "roll", "Roll sớm vòng 1."),
        ("Vòng 3-2. Level 5 (XP 16/20), vàng 34, máu 82.\n" + ACTION_SUFFIX,
         "level", "Đúng mốc 3-2 lên cấp 6 giữ nhịp.", "save", "Không mua XP."),
        ("Vòng 4-2. Level 7 (XP 36/48), vàng 52, máu 74.\n" + ACTION_SUFFIX,
         "level", "Đủ vàng lên cấp 8 đúng mốc 4-2.", "roll", "Roll hết ở cấp 7."),
    ]
    out: List[Dict[str, Any]] = []
    for prompt, c_act, c_why, r_act, r_why in cases:
        chosen = _format_completion(c_why, {"action": c_act})
        rejected = _format_completion(r_why, {"action": r_act})
        if _is_valid_pair(chosen, rejected, {"action": "save"}):
            out.append({
                "prompt": [{"role": "system", "content": SYSTEM_DECISION}, {"role": "user", "content": prompt}],
                "chosen": chosen,
                "rejected": rejected,
                "weight": 1.0,
            })
    return out


def build_dpo_pairs(
    strategy_path: Optional[Path] = None,
    rounds_path: Optional[Path] = None,
    chooser: Optional[Callable[[Dict[str, Any]], Tuple[str, str]]] = None,
    use_sim: bool = False,
    include_synthetic: bool = False,
) -> List[Dict[str, Any]]:
    if use_sim or chooser is not None:
        raise ValueError("Simulator/rule actions are not reviewed DPO preferences")
    pairs = _pairs_from_rounds(rounds_path)
    if include_synthetic:
        pairs.extend(_pairs_from_strategy(strategy_path))
        pairs.extend(_synthetic_principle_pairs())
    return pairs


def export_dpo_dataset(
    out_dir: Path,
    strategy_path: Optional[Path] = None,
    rounds_path: Optional[Path] = None,
    seed: int = 0,
    include_synthetic: bool = False,
) -> Tuple[int, int]:
    pairs = build_dpo_pairs(strategy_path=strategy_path, rounds_path=rounds_path,
                            include_synthetic=include_synthetic)
    rng = random.Random(seed)
    rng.shuffle(pairs)
    n_valid = max(1, int(len(pairs) * 0.1)) if len(pairs) >= 2 else 0
    valid = pairs[:n_valid]
    train = pairs[n_valid:]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "valid.jsonl", valid)
    return len(train), len(valid)


def main() -> None:
    p = argparse.ArgumentParser(description="Build DPO preference pairs.")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data/finetune/dpo")
    p.add_argument("--strategy", type=Path, default=SCRATCH_DIR / "round_learning/strategy.json")
    p.add_argument("--rounds", type=Path, default=SCRATCH_DIR / "rounds.json")
    p.add_argument("--include-synthetic", action="store_true",
                   help="Experimental rule-derived pairs; exclude from production DPO")
    args = p.parse_args()
    n_tr, n_va = export_dpo_dataset(args.out_dir, args.strategy, args.rounds,
                                   include_synthetic=args.include_synthetic)
    print(f"Wrote DPO train={n_tr}, valid={n_va} -> {args.out_dir}")


if __name__ == "__main__":
    main()
