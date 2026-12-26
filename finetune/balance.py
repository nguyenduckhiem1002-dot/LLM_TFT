"""Class-balanced oversampling for economy actions (save/level/roll) and pivot/low-HP states."""

from __future__ import annotations

from collections import Counter, defaultdict
import random
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from finetune.metrics import strict_object

DEFAULT_PIVOT_STAGES: Set[str] = {"2-1", "2-5", "3-2", "4-1", "4-2"}
ACTION_CLASSES = ("save", "level", "roll")


def record_bucket(rec: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], Optional[int]]:
    """Extract (action, stage, hp) from a chat training record."""
    msgs = rec.get("messages") or []
    assistant_txt = str(msgs[-1].get("content", "")) if msgs else ""
    obj = strict_object(assistant_txt)
    action: Optional[str] = None
    if isinstance(obj, dict) and obj.get("action") in ACTION_CLASSES:
        action = str(obj["action"])

    user_txt = next((str(m.get("content", "")) for m in msgs if m.get("role") == "user"), "")
    m_stage = re.search(r"Vòng\s+([1-8]-[1-7])", user_txt)
    stage = m_stage.group(1) if m_stage else None
    m_hp = re.search(r"máu\s+(\d+)", user_txt, flags=re.IGNORECASE)
    hp = int(m_hp.group(1)) if m_hp else None
    return action, stage, hp


def balance(
    train: List[Dict[str, Any]],
    seed: int = 0,
    target_ratio: float = 1.0,
    max_dup: int = 4,
    pivot_stages: Optional[Set[str]] = None,
    pivot_weight: float = 2.0,
    lowhp_weight: float = 2.0,
) -> List[Dict[str, Any]]:
    """Oversample minority economy classes (level/roll) and pivot/low-HP states in train split."""
    if not train or max_dup < 1:
        return list(train)

    pivots = DEFAULT_PIVOT_STAGES if pivot_stages is None else pivot_stages
    by_action: Dict[str, List[Tuple[int, Dict[str, Any], float]]] = defaultdict(list)
    non_action: List[Dict[str, Any]] = []

    for idx, rec in enumerate(train):
        action, stage, hp = record_bucket(rec)
        if action in ACTION_CLASSES:
            w = 1.0
            if stage in pivots:
                w *= pivot_weight
            if hp is not None and hp < 40:
                w *= lowhp_weight
            by_action[action].append((idx, rec, w))
        else:
            non_action.append(rec)

    if not by_action:
        return list(train)

    counts = {act: len(items) for act, items in by_action.items()}
    max_class = max(counts.values())
    target = max(1, int(round(max_class * target_ratio)))

    rng = random.Random(seed)
    balanced_action: List[Dict[str, Any]] = []

    for act in ACTION_CLASSES:
        items = by_action.get(act, [])
        if not items:
            continue
        dup_counts: Counter[int] = Counter()
        for idx, rec, _ in items:
            balanced_action.append(rec)
            dup_counts[idx] = 1

        need = target - len(items)
        while need > 0:
            eligible = [(idx, rec, w) for idx, rec, w in items if dup_counts[idx] < max_dup]
            if not eligible:
                break
            weights = [w for _, _, w in eligible]
            chosen_idx, chosen_rec, _ = rng.choices(eligible, weights=weights, k=1)[0]
            balanced_action.append(chosen_rec)
            dup_counts[chosen_idx] += 1
            need -= 1

    out = non_action + balanced_action
    rng.shuffle(out)
    return out
