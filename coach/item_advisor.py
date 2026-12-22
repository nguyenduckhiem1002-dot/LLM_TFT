"""Deterministic Set 19 item crafting, anvil & instant holder advisor."""

from collections import Counter
import json
import time
from typing import Any, Dict, List, Optional, Tuple

from coach.emblems import emblem_name, holder_count, trait_key
from coach.vi_en_map import mapper, strip_accents

COMPONENTS: List[Dict[str, str]] = [
    {"en": "B.F. Sword", "vi": "Kiếm B.F.", "short": "Kiếm"},
    {"en": "Recurve Bow", "vi": "Cung Gỗ", "short": "Cung"},
    {"en": "Needlessly Large Rod", "vi": "Gậy Quá Khổ", "short": "Gậy"},
    {"en": "Tear Of The Goddess", "vi": "Nước Mắt Nữ Thần", "short": "Nước Mắt"},
    {"en": "Chain Vest", "vi": "Giáp Lưới", "short": "Giáp"},
    {"en": "Negatron Cloak", "vi": "Áo Choàng Bạc", "short": "Áo Choàng"},
    {"en": "Giant's Belt", "vi": "Đai Khổng Lồ", "short": "Đai"},
    {"en": "Sparring Gloves", "vi": "Găng Đấu Tập", "short": "Găng"},
]

SHORT_VI_BY_EN: Dict[str, str] = {
    "B.F. Sword": "Kiếm",
    "Recurve Bow": "Cung",
    "Needlessly Large Rod": "Gậy",
    "Tear Of The Goddess": "Nước Mắt",
    "Chain Vest": "Giáp",
    "Negatron Cloak": "Áo",
    "Giant's Belt": "Đai",
    "Sparring Gloves": "Găng",
}

# Canonical sorted component pairs -> (English item name, Vietnamese label)
RECIPES: Dict[Tuple[str, str], Tuple[str, str]] = {
    ("B.F. Sword", "B.F. Sword"): ("Deathblade", "Kiếm Tử Thần"),
    ("B.F. Sword", "Recurve Bow"): ("Giant Slayer", "Diệt Khổng Lồ"),
    ("B.F. Sword", "Needlessly Large Rod"): ("Hextech Gunblade", "Kiếm Súng Hextech"),
    ("B.F. Sword", "Tear Of The Goddess"): ("Spear of Shojin", "Giáo Shojin"),
    ("B.F. Sword", "Chain Vest"): ("Edge of Night", "Áo Choàng Bóng Tối"),
    ("B.F. Sword", "Negatron Cloak"): ("Bloodthirster", "Huyết Kiếm"),
    ("B.F. Sword", "Giant's Belt"): ("Sterak's Gage", "Móng Vuốt Sterak"),
    ("B.F. Sword", "Sparring Gloves"): ("Infinity Edge", "Vô Cực Kiếm"),
    ("Recurve Bow", "Recurve Bow"): ("Red Buff", "Bùa Đỏ"),
    ("Needlessly Large Rod", "Recurve Bow"): ("Guinsoo's Rageblade", "Cuồng Đao Guinsoo"),
    ("Recurve Bow", "Tear Of The Goddess"): ("Void Staff", "Trượng Hư Vô"),
    ("Chain Vest", "Recurve Bow"): ("Titan's Resolve", "Quyền Năng Khổng Lồ"),
    ("Negatron Cloak", "Recurve Bow"): ("Kraken's Fury", "Cuồng Nộ Kraken"),
    ("Giant's Belt", "Recurve Bow"): ("Nashor's Tooth", "Nanh Nashor"),
    ("Recurve Bow", "Sparring Gloves"): ("Last Whisper", "Cung Xanh"),
    ("Needlessly Large Rod", "Needlessly Large Rod"): ("Rabadon's Deathcap", "Mũ Phù Thủy Rabadon"),
    ("Needlessly Large Rod", "Tear Of The Goddess"): ("Archangel's Staff", "Trượng Thiên Sứ"),
    ("Chain Vest", "Needlessly Large Rod"): ("Crownguard", "Vương Miện Hoàng Gia"),
    ("Needlessly Large Rod", "Negatron Cloak"): ("Ionic Spark", "Nỏ Sét"),
    ("Giant's Belt", "Needlessly Large Rod"): ("Morellonomicon", "Quỷ Thư Morello"),
    ("Needlessly Large Rod", "Sparring Gloves"): ("Jeweled Gauntlet", "Găng Bảo Thạch"),
    ("Tear Of The Goddess", "Tear Of The Goddess"): ("Blue Buff", "Bùa Xanh"),
    ("Chain Vest", "Tear Of The Goddess"): ("Protector's Vow", "Lời Thề Hộ Vệ"),
    ("Negatron Cloak", "Tear Of The Goddess"): ("Adaptive Helm", "Mũ Thích Nghi"),
    ("Giant's Belt", "Tear Of The Goddess"): ("Spirit Visage", "Giáp Tâm Linh"),
    ("Sparring Gloves", "Tear Of The Goddess"): ("Hand Of Justice", "Bàn Tay Công Lý"),
    ("Chain Vest", "Chain Vest"): ("Bramble Vest", "Giáp Gai"),
    ("Chain Vest", "Negatron Cloak"): ("Gargoyle Stoneplate", "Thú Tượng Thạch Giáp"),
    ("Chain Vest", "Giant's Belt"): ("Sunfire Cape", "Giáp Lửa"),
    ("Chain Vest", "Sparring Gloves"): ("Steadfast Heart", "Trái Tim Kiên Định"),
    ("Negatron Cloak", "Negatron Cloak"): ("Dragon's Claw", "Vuốt Rồng"),
    ("Giant's Belt", "Negatron Cloak"): ("Evenshroud", "Giáp Vai Nguyệt Thần"),
    ("Negatron Cloak", "Sparring Gloves"): ("Quicksilver", "Áo Choàng Thủy Ngân"),
    ("Giant's Belt", "Giant's Belt"): ("Warmog's Armor", "Giáp Máu Warmog"),
    ("Giant's Belt", "Sparring Gloves"): ("Striker's Flail", "Chùy Xuyên Phá"),
    ("Sparring Gloves", "Sparring Gloves"): ("Thief's Gloves", "Găng Đạo Tặc"),
}

ITEM_TO_RECIPE: Dict[str, Tuple[Tuple[str, str], str]] = {
    strip_accents(en): (pair, vi) for pair, (en, vi) in RECIPES.items()
}
COMP_EN_SET = {c["en"] for c in COMPONENTS}
RECIPE_MAP_SERIALIZED: Dict[str, Dict[str, str]] = {
    f"{p[0]}|{p[1]}": {
        "name": en,
        "vi_name": vi,
        "short_recipe": f"{SHORT_VI_BY_EN[p[0]]}+{SHORT_VI_BY_EN[p[1]]}",
    }
    for p, (en, vi) in RECIPES.items()
}


_CHAMPION_BIS_CACHE: Optional[Dict[str, Any]] = None


def load_champion_bis() -> Dict[str, Any]:
    """Per-champion standard item list (BiS) built from all MetaTFT + curated comps."""
    global _CHAMPION_BIS_CACHE
    if _CHAMPION_BIS_CACHE is None:
        from pathlib import Path
        path = Path(__file__).resolve().parent.parent / "data" / "champion_bis.json"
        try:
            _CHAMPION_BIS_CACHE = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            _CHAMPION_BIS_CACHE = {}
    return _CHAMPION_BIS_CACHE


def item_vi_info(item_name: str) -> Dict[str, str]:
    norm = strip_accents(item_name)
    if norm in ITEM_TO_RECIPE:
        pair, vi = ITEM_TO_RECIPE[norm]
        return {"name": item_name, "vi_name": vi, "short_recipe": _short_recipe_str(pair)}
    return {"name": item_name, "vi_name": item_name, "short_recipe": ""}


def champion_bis_list(champion: str) -> Dict[str, Any]:
    """Standard items for one champion, with Vietnamese names and component recipes."""
    entry = load_champion_bis().get(champion) or {}
    items = entry.get("items") or []
    return {
        "champion": champion,
        "role": entry.get("role", "flex"),
        "items": [item_vi_info(it) for it in items],
    }


def _short_recipe_str(pair: Tuple[str, str]) -> str:
    return f"{SHORT_VI_BY_EN.get(pair[0], pair[0])}+{SHORT_VI_BY_EN.get(pair[1], pair[1])}"


def recommend_items(
    held_items: List[str],
    top_comps: List[Dict[str, Any]],
    anvil_items: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Return craftable items, zero-click slam guide, recipe map & anvil pick."""
    normalized_held = [mapper.translate_item(i) for i in held_items]
    comp_counts = Counter(i for i in normalized_held if i in COMP_EN_SET)

    # Map combined item (norm) -> list of (comp_rank, comp_name, holder_unit)
    bis_lookup: Dict[str, List[Tuple[int, str, str]]] = {}
    for rank, comp in enumerate(top_comps[:3]):
        for holder, its in (comp.get("core_items") or {}).items():
            for it in its:
                bis_lookup.setdefault(strip_accents(it), []).append((rank, comp["name"], holder))

    craftable: List[Dict[str, Any]] = []
    seen_items = set()
    held_list = sorted(comp_counts.keys())
    for i, c1 in enumerate(held_list):
        for c2 in held_list[i:]:
            if c1 == c2 and comp_counts[c1] < 2:
                continue
            pair = tuple(sorted((c1, c2)))
            if pair not in RECIPES:
                continue
            en_name, vi_name = RECIPES[pair]
            if en_name in seen_items:
                continue
            seen_items.add(en_name)
            hits = bis_lookup.get(strip_accents(en_name), [])
            is_top1 = any(r == 0 for r, _, _ in hits)
            holders = list(dict.fromkeys(h for _, _, h in hits))
            for_comp = hits[0][1] if hits else ""
            score = (10 if is_top1 else (5 if hits else 1))
            craftable.append({
                "name": en_name,
                "vi_name": vi_name,
                "recipe": list(pair),
                "short_recipe": _short_recipe_str(pair),
                "is_bis": bool(hits),
                "is_top1": is_top1,
                "for_comp": for_comp,
                "holders": holders[:3],
                "_score": score,
            })

    craftable.sort(key=lambda x: (-x["_score"], x["name"]))
    for c in craftable:
        c.pop("_score", None)

    target_slams: List[Dict[str, Any]] = []
    auto_slam_guide: List[Dict[str, Any]] = []
    if top_comps:
        c0 = top_comps[0]
        seen_target = set()
        for holder, its in (c0.get("core_items") or {}).items():
            holder_items: List[Dict[str, str]] = []
            for it in its:
                norm_it = strip_accents(it)
                if norm_it not in ITEM_TO_RECIPE:
                    continue
                pair, vi_name = ITEM_TO_RECIPE[norm_it]
                short_rec = _short_recipe_str(pair)
                holder_items.append({
                    "name": it,
                    "vi_name": vi_name,
                    "short_recipe": short_rec,
                })
                if norm_it not in seen_target and len(target_slams) < 4:
                    seen_target.add(norm_it)
                    needed = Counter(pair)
                    have = sum(min(comp_counts[k], v) for k, v in needed.items())
                    target_slams.append({
                        "name": it,
                        "vi_name": vi_name,
                        "holder": holder,
                        "recipe": list(pair),
                        "short_recipe": short_rec,
                        "have": have,
                    })
            if holder_items and len(auto_slam_guide) < 3:
                auto_slam_guide.append({
                    "holder": holder,
                    "items": holder_items[:3],
                })

    anvil_pick = None
    if anvil_items:
        best_score = -1.0
        best_idx = 1
        best_reason = "Phù hợp đội hình hiện tại"
        c0_needed_comps = Counter()
        for slam in target_slams:
            for comp_part in slam["recipe"]:
                c0_needed_comps[comp_part] += 1

        for idx, raw_item in enumerate(anvil_items, start=1):
            en_it = mapper.translate_item(raw_item)
            norm_it = strip_accents(en_it)
            sc = 0.0
            reason = "Đồ linh hoạt"
            hits = bis_lookup.get(norm_it, [])
            emblem = emblem_name(raw_item)
            if emblem:
                team = top_comps[0] if top_comps else {}
                matches = trait_key(emblem) in set(map(trait_key, team.get("traits", [])))
                holders = [u for u in team.get("units", []) if u != team.get("carry") and holder_count(emblem, u)]
                sc = (11 if holders else 4) if matches else -0.5
                reason = f"Ấn {emblem} hợp đội hình" if matches else "Ấn ngoài đội hình"
            elif any(r == 0 for r, _, _ in hits):
                holders = [h for r, _, h in hits if r == 0]
                sc += 12.0 if top_comps[0].get("carry") in holders else 10.0
                reason = f"Đồ chuẩn đội #1 ({', '.join(holders[:2])})"
            elif hits:
                sc += 5.0
                reason = f"Đồ chuẩn đội {hits[0][1]}"
            elif en_it in COMP_EN_SET:
                sc += c0_needed_comps.get(en_it, 0) * 2.5
                if comp_counts.get(en_it, 0) >= 1:
                    sc += 1.5
                reason = "Mảnh ghép đồ chuẩn đội #1" if sc > 0 else "Mảnh linh hoạt"
            if sc == 0.0:
                # Event/support items not in the recipe map: classify by Vietnamese name keywords.
                vi_norm = strip_accents(str(raw_item))
                tank_kw = ("giap", "khien", "ao", "mau", "warmog", "than", "hộ vệ", "ho ve")
                dmg_kw = ("kiem", "sung", "cung", "gang", "dao", "nanh", "gay", "quyen", "dai bac")
                if any(k in vi_norm for k in tank_kw):
                    sc = 2.5 if (top_comps and top_comps[0].get("front")) else 1.0
                    reason = "Đồ chống chịu cho hàng trước (đồ sự kiện)"
                elif any(k in vi_norm for k in dmg_kw):
                    sc = 2.5 if (top_comps and top_comps[0].get("carry")) else 1.0
                    reason = "Đồ sát thương cho carry (đồ sự kiện)"
                else:
                    reason = "Đồ sự kiện linh hoạt"
            if sc > best_score:
                best_score = sc
                best_idx = idx
                best_reason = reason
        anvil_pick = {
            "pick": best_idx,
            "item": mapper.translate_item(anvil_items[best_idx - 1]),
            "items": anvil_items,
            "reason": best_reason,
        }

    bis_champions: List[Dict[str, Any]] = []
    if top_comps:
        c0 = top_comps[0]
        seen_units = set()
        for u in [c0.get("carry", "")] + list(c0.get("front") or []) + list(c0.get("alt_carries") or []) + list(c0.get("units") or []):
            if not u or u in seen_units:
                continue
            seen_units.add(u)
            info = champion_bis_list(u)
            if u in (c0.get("core_items") or {}):
                info["items"] = [item_vi_info(it) for it in c0["core_items"][u]]
            if info["items"]:
                bis_champions.append(info)
            if len(bis_champions) >= 8:
                break

    return {
        "components": COMPONENTS,
        "held_components": [i for i in normalized_held if i in COMP_EN_SET],
        "craftable": craftable[:8],
        "target_slams": target_slams,
        "auto_slam_guide": auto_slam_guide,
        "bis_champions": bis_champions,
        "recipe_map": RECIPE_MAP_SERIALIZED,
        "anvil_pick": anvil_pick,
    }


def recommend_item_holder_instant(
    item_name: str,
    units: List[str],
    top_comps: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Deterministic (< 2ms) item holder recommendation."""
    import re
    t0 = time.perf_counter()
    en_item = mapper.translate_item(item_name)
    norm_item = strip_accents(en_item)
    owned_norm = {}
    for u in units:
        if not u.strip():
            continue
        base = re.sub(r"\[[^\]]*\]", "", u)
        base = re.sub(r"\s+\d+★.*$", "", base).strip()
        if base:
            owned_norm[strip_accents(base)] = u.strip()

    holder = ""
    reason = ""
    # 1. Exact BiS match in Top 1..3 comps
    for rank, comp in enumerate(top_comps[:3]):
        for h_unit, its in (comp.get("core_items") or {}).items():
            if any(strip_accents(it) == norm_item for it in its):
                if strip_accents(h_unit) in owned_norm:
                    holder = owned_norm[strip_accents(h_unit)]
                    reason = f"Đồ chuẩn của {holder} trong bài {comp['name']}"
                    break
                if not holder and rank == 0:
                    holder = h_unit
                    reason = f"Đồ chuẩn của {h_unit} trong bài {comp['name']} (tìm thêm)"
        if holder and strip_accents(holder) in owned_norm:
            break

    # 2. Fallback to primary carry or frontline tank of comp #1
    if not holder and top_comps:
        c0 = top_comps[0]
        tank_items = {"warmog", "gargoyle", "bramble", "dragon", "sunfire", "evenshroud", "spirit visage", "steadfast", "crownguard", "ionic"}
        if any(k in norm_item for k in tank_items) and c0.get("front"):
            holder = c0["front"][0]
            reason = f"Đồ chống chịu cho hàng trước {holder}"
        else:
            holder = c0.get("carry", "") or (units[0] if units else "")
            reason = f"Giao tạm cho carry {holder}" if holder else "Chưa rõ tướng trên sân"

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "plan": {"holder": holder},
        "think": reason,
        "llm_ms": elapsed_ms,
        "is_instant": True,
    }
