"""Instant (< 3ms) heuristic augment scorer aligned with active traits, stage & meta comp."""

import difflib
import re
import time
from typing import Any, Dict, List

from coach.config import AUGMENT_TIERS_PATH, MAPPING_PATH, load_json
from coach.emblems import granted_traits, trait_key
from coach.item_advisor import RECIPES
from coach.parser import GameState
from coach.vi_en_map import strip_accents

REROLL_KEYWORDS = (
    "luot doi", "doi lai", "reroll", "cua hang", "rolling", "3 sao", "tich tru",
)
ECON_XP_KEYWORDS = (
    "kinh nghiem", "xp", "vang", "loi tuc", "len cap", "patient study", "khuyen mai", "gold",
)
COMBAT_ITEM_KEYWORDS = (
    "chi mang", "sat thuong", "la chan", "giap", "hoi mau", "trang bi", "bau vat",
    "jeweled", "cybernetic", "forge", "grab bag", "harmonic", "item", "component",
    "crit", "shield", "healing", "lo ren", "kham bao thach", "nam dam thep",
)
HIGH_TIER_AUGMENTS = (
    "rolling for days", "jeweled lotus", "portable forge", "patient study",
    "component grab bag", "cybernetic bulk", "tactician's crown",
    "tich tru", "kham bao thach", "lo ren than thoai", "khuyen mai kinh nghiem",
    "tai che vat pham", "nam dam thep", "vuong mien chien thuat",
)


def _trait_aliases(en_trait: str, mapping_traits: Dict[str, str]) -> List[str]:
    aliases = [strip_accents(en_trait)]
    for vi_name, mapped_en in mapping_traits.items():
        if strip_accents(mapped_en) == strip_accents(en_trait):
            aliases.append(strip_accents(vi_name))
    return [a for a in aliases if len(a) >= 2]


def score_augments_instant(
    state: GameState,
    augments: List[str],
    top_comps: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Score 1-3 augments deterministically in < 3ms."""
    t0 = time.perf_counter()
    raw_map = load_json(MAPPING_PATH, {}) or {}
    trait_map: Dict[str, str] = raw_map.get("traits", {})
    raw_tiers = (load_json(AUGMENT_TIERS_PATH, {}) or {}).get("tiers", {})
    tier_lookup = {strip_accents(k): str(v).upper() for k, v in raw_tiers.items()}
    tier_bonus_map = {"S": 4.0, "A": 2.5, "B": 1.0, "C": -1.0}

    active_traits = [t for t, cnt in state.traits.items() if cnt >= 2]
    comp0 = top_comps[0] if top_comps else None
    comp_traits: List[str] = []
    if comp0 and comp0.get("fit_level") != "low":
        comp_traits = list(comp0.get("traits", []))
        # Meta comp JSON stores traits in comp0; if absent, fallback to matched_traits
        for mt in comp0.get("matched_traits", []):
            comp_traits.append(mt.rsplit(" ", 1)[0])

    locked = bool(comp0 and comp0.get("is_locked") and comp_traits)
    synergy_traits = list(dict.fromkeys(comp_traits if locked else active_traits + comp_traits))
    trait_alias_groups = [_trait_aliases(t, trait_map) for t in synergy_traits]

    playstyle = strip_accents(comp0.get("playstyle", "")) if comp0 else ""
    is_reroll = bool(
        comp0 and ("lvl 6" in playstyle or "lvl 7" in playstyle or comp0.get("three_star"))
    )
    is_fast_8_9 = bool(comp0 and ("fast 8" in playstyle or "fast 9" in playstyle))
    stage_str = state.stage or "2-1"
    is_early = stage_str.startswith(("1-", "2-", "3-"))
    is_late_aug = stage_str.startswith("4-")

    desired = {strip_accents(item): holder for holder, build in (comp0 or {}).get("core_items", {}).items()
               for item in build}
    gifts = {strip_accents(label): desired[strip_accents(en)] for en,vi in RECIPES.values()
             if strip_accents(en) in desired for label in (en,vi)}
    scores: List[float] = []
    reasons: List[str] = []

    for aug in augments[:3]:
        norm = strip_accents(aug)
        sc = 0.0
        why: List[str] = []

        # 1. Trait / Emblem synergy (+6.0)
        grants = set(map(trait_key, granted_traits(aug)))
        if grants:
            if grants.intersection(map(trait_key, comp_traits)):
                sc += 8
                why.append("Ấn hợp đội hình (+8)")
            elif locked:
                sc -= 3
                why.append("Ấn ngoài bài đã chốt (-3)")
            elif grants.intersection(map(trait_key, active_traits)):
                sc += 5
                why.append("Ấn hợp sân hiện tại (+5)")
            elif any(c.get("matched_owned") and grants.intersection(map(trait_key, c.get("traits", [])))
                     for c in top_comps[1:]):
                sc += 3
                why.append("Ấn hợp hướng chuyển bài (+3)")
        elif any(re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", norm)
                 for aliases in trait_alias_groups for a in aliases):
            sc += 6
            why.append("Hợp tộc/hệ đang chơi (+6)")

        for label, holder in gifts.items():
            if re.search(r"\b(?:nhan|gain) (?:1 |mot |a |an )?" + re.escape(label) + r"\b", norm):
                sc += 4
                why.append(f"Tặng đồ chuẩn cho {holder} (+4)")
                break

        # 2. Playstyle & Stage synergy
        if any(k in norm for k in REROLL_KEYWORDS):
            if is_reroll:
                sc += 3.5
                why.append("Hợp bài Reroll (+3.5)")
            else:
                sc += 1.5
                why.append("Hỗ trợ roll (+1.5)")

        gold_cost = re.search(r"\b(?:mat|ton|tra|lose|pay)\s+(\d+)\s*(?:vang|gold)\b", norm)
        if gold_cost:
            penalty = min(4, int(gold_cost[1])/4)
            sc -= penalty
            why.append(f"Tốn vàng (-{penalty:g})")
        elif any(re.search(r"(?<!\w)"+re.escape(k)+r"(?!\w)", norm) for k in ECON_XP_KEYWORDS):
            if is_late_aug and not is_fast_8_9:
                sc -= 2.0
                why.append("Kinh tế muộn ở vòng 4 (-2)")
            elif is_early or is_fast_8_9:
                sc += 3.5
                why.append("Hợp nhịp lên cấp/kinh tế (+3.5)")
            else:
                sc += 1.0

        # 3. Combat / Item augments
        if any(k in norm for k in COMBAT_ITEM_KEYWORDS):
            combat_pts = 4.5 if (is_late_aug or state.hp <= 45) else 3.0
            sc += combat_pts
            why.append(f"Lõi giao tranh/đồ (+{combat_pts})")

        # 4. Augment tier table or known high-tier augments
        title_norm = strip_accents(aug.split(":", 1)[0])
        matched_tier = tier_lookup.get(title_norm)
        if not matched_tier and tier_lookup and len(title_norm) >= 4:
            close = difflib.get_close_matches(title_norm, tier_lookup.keys(), n=1, cutoff=0.8)
            if close:
                matched_tier = tier_lookup[close[0]]

        if matched_tier and matched_tier in tier_bonus_map:
            pts = tier_bonus_map[matched_tier]
            sc += pts
            pts_str = f"+{pts:g}" if pts >= 0 else f"{pts:g}"
            why.append(f"Tier {matched_tier} ({pts_str})")
        elif any(k in norm for k in HIGH_TIER_AUGMENTS):
            sc += 1.5
            why.append("Lõi tier cao (+1.5)")

        scores.append(round(sc, 2))
        reasons.append(", ".join(why) if why else "Cân bằng chung")

    best_idx = 1
    if scores:
        best_idx = max(range(len(scores)), key=lambda i: scores[i]) + 1

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "pick": best_idx,
        "scores": scores,
        "reasons": reasons,
        "instant_ms": elapsed_ms,
    }


def reset_slot(path, scores, used, elapsed, lines):
    """Only press a visible, enabled individual refresh button while preserving the highest-scoring card."""
    if not path or len(scores)!=3 or elapsed>=16:
        return None
    for line in lines:
        b = line.get("box", [])
        t = line.get("text", "").strip()
        if len(b)==4 and .54<b[0]<.65 and b[1]<.08 and t.isdigit() and int(t)<=8:
            return None
    from PIL import Image
    import numpy as np
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"),dtype=np.int16)
    h,w = a.shape[:2]
    best = scores.index(max(scores))
    for idx in sorted(range(3),key=lambda i:scores[i]):
        if (idx==best and max(scores)>0) or idx in used:
            continue
        x = (.276,.5,.724)[idx]
        for y in (.82,.814):
            r,g,b = a[int(h*(y-.022)):int(h*(y+.022)),int(w*(x-.024)):int(w*(x+.024))].transpose(2,0,1)
            if (((r>158)&(g>120)&(r-b>54)).mean()>.035
                    and ((r>50)&(r<124)&(r-g>10)&(g-b>9)).mean()>.46):
                return idx,x,y
    return None
