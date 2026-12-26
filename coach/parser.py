"""Parse Apple Vision OCR JSON into structured TFT GameState with session memory."""

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from coach.emblems import emblem_name
from coach.vi_en_map import mapper, strip_accents


UI_NOISE_NORM = {
    "mua xp", "lam moi", "doi", "doi lai", "khoa", "ban", "tang cap",
    "buy xp", "reroll", "refresh", "lock", "sell",
}

AUGMENT_HEADER_KEYWORDS = (
    "nang cap", "chon mot", "chon 1", "chon loi", "loi nang cap",
    "augment", "choose", "select",
)

ANVIL_HEADER_KEYWORDS = (
    "trang bi", "kho vu khi", "ren", "anvil", "armory",
)


class ShopSlot(BaseModel):
    name: str
    cost: Optional[int] = None
    slot: Optional[int] = None


class GameState(BaseModel):
    stage: str = "1-1"
    level: int = 1
    xp: str = "0/2"
    gold: int = 0
    hp: int = 100
    xp_fresh: bool = True
    hp_fresh: bool = True
    hp_candidate: Optional[int] = Field(default=None, exclude=True)
    gold_fresh: bool = True
    shop_fresh: bool = True
    streak: str = ""
    max_board: Optional[int] = None
    shop: List[ShopSlot] = Field(default_factory=list)
    traits: Dict[str, int] = Field(default_factory=dict)
    board: List[str] = Field(default_factory=list)
    bench: List[str] = Field(default_factory=list)
    items: List[str] = Field(default_factory=list)
    augments: List[str] = Field(default_factory=list)
    anvil_items: List[str] = Field(default_factory=list)
    anvil_panel: str = ""
    anvil_centers: List[float] = Field(default_factory=list)
    target_comp: Optional[str] = None
    target_comp_units: List[str] = Field(default_factory=list)
    locked_comp: Optional[str] = None
    auto_committed: bool = False
    locked_carry: Optional[str] = None
    pool_hint: str = ""
    screen_mode: str = "unknown"
    ocr_confidence: str = "high"
    warnings: List[str] = Field(default_factory=list)

    def fingerprint(self) -> str:
        """Hash of volatile round/shop/gold/screen fields for smart auto-scan."""
        payload = {
            "screen_mode": self.screen_mode,
            "stage": self.stage,
            "level": self.level,
            "xp": self.xp,
            "xp_fresh": self.xp_fresh,
            "gold": self.gold,
            "hp": self.hp,
            "hp_fresh": self.hp_fresh,
            "gold_fresh": self.gold_fresh,
            "shop_fresh": self.shop_fresh,
            "shop": [s.model_dump() for s in self.shop],
            "traits": self.traits,
            "augments": self.augments,
            "anvil_items": self.anvil_items,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _extract_first_int(text: str) -> Optional[int]:
    m = re.search(r"\d+", text)
    return int(m.group(0)) if m else None


def _extract_last_int(text: str) -> Optional[int]:
    nums = re.findall(r"\d+", text)
    return int(nums[-1]) if nums else None


def _parse_stage(text: str) -> Optional[str]:
    m = re.search(r"\b([1-8]-[1-7])\b", text)
    return m.group(1) if m else None


def _stage_tuple(stage: str) -> Optional[Tuple[int, int]]:
    m = re.fullmatch(r"([1-8])-(\d)", stage.strip())
    return (int(m.group(1)), int(m.group(2))) if m else None


def _parse_level_xp(text: str) -> Tuple[Optional[int], Optional[str]]:
    lvl = None
    xp = None
    m_lvl = re.search(r"(?:cấp|cap|lv\.?|level)\s*(\d+)", text, re.IGNORECASE)
    if m_lvl:
        lvl = int(m_lvl.group(1))
    m_xp = re.search(r"\b(\d+\s*/\s*\d+)\b", text)
    if m_xp:
        xp = m_xp.group(1).replace(" ", "")
    return lvl, xp


def _parse_hp(text: str, lines_with_boxes=None) -> Optional[int]:
    """Extract player's own HP (standalone integer with no opponent name line above it)."""
    if lines_with_boxes:
        # Own HP is enlarged, centered at x=.516 within the HP panel.
        # Opponents are at .70. Retain previous HP on missing/ambiguous OCR.
        matches = []
        for line in lines_with_boxes:
            box = line.get("box") or []
            raw = str(line.get("text", "")).strip()
            if (len(box) == 4 and .45 <= box[0] + box[2]/2 <= .59
                    and box[3] >= .020 and re.fullmatch(r"[0-9]{1,3}", raw)
                    and 0 < int(raw) <= 100):
                matches.append(int(raw))
        return matches[0] if len(matches) == 1 else None
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    prev_was_int = True
    for line in lines:
        is_int = bool(re.fullmatch(r"\d{1,3}", line))
        if is_int:
            val = int(line)
            if prev_was_int and 1 <= val <= 100:
                return val
        prev_was_int = is_int
    return None


def _parse_traits(text: str) -> Dict[str, int]:
    """Parse single-line and multi-line Vietnamese TFT traits strictly."""
    cleaned_text = text.replace("З", "3").replace("з", "3")
    lines = [ln.strip() for ln in cleaned_text.splitlines() if ln.strip()]
    traits: Dict[str, int] = {}
    pending_count: Optional[int] = None
    pending_name: Optional[str] = None

    for line in lines:
        if ">" in line or "<" in line:
            if pending_name:
                prev_en = mapper.translate_trait_strict(pending_name)
                if prev_en and prev_en not in traits:
                    m_first = re.search(r"\d+", line)
                    traits[prev_en] = int(m_first.group(0)) if m_first else 2
                pending_name = None
            continue

        # Single-line "Trait Name 3" or "3 Trait Name"
        m1 = re.match(r"^([^\d]+?)\s+(\d+)$", line)
        m2 = re.match(r"^(\d+)\s+([^\d>]+?)$", line)
        if m1 and len(m1.group(1).strip()) >= 2:
            count = int(m1.group(2))
            en = mapper.translate_trait_strict(m1.group(1))
            if en and 1 <= count <= 12:
                traits[en] = count
                pending_count = None
                pending_name = None
                continue
        if m2 and len(m2.group(2).strip()) >= 2:
            count = int(m2.group(1))
            en = mapper.translate_trait_strict(m2.group(2))
            if en and 1 <= count <= 12:
                traits[en] = count
                pending_count = None
                pending_name = None
                continue

        # Pure digit line (e.g. "3" before "Cổ Điển")
        if re.fullmatch(r"\d{1,2}", line):
            val = int(line)
            if 1 <= val <= 12:
                pending_count = val
                pending_name = None
                continue

        # Inactive ratio line like "1/2", "172", "1V2", "1★/3★"
        m_ratio = re.match(r"^(\d)\s*[*★]?\s*[/7Vv|]\s*\d\s*[*★]?$", line)
        if m_ratio and pending_name:
            val = int(m_ratio.group(1))
            en = mapper.translate_trait_strict(pending_name)
            if en and 1 <= val <= 12:
                traits[en] = val
            pending_name = None
            pending_count = None
            continue

        # Text-only trait name line
        alpha_only = re.sub(r"[^A-Za-zÀ-ỹ/&\s-]", "", line).strip()
        if len(alpha_only) >= 2:
            en = mapper.translate_trait_strict(alpha_only)
            if en:
                if pending_count is not None:
                    traits[en] = pending_count
                    pending_count = None
                    pending_name = None
                else:
                    if pending_name:
                        prev_en = mapper.translate_trait_strict(pending_name)
                        if prev_en and prev_en not in traits:
                            traits[prev_en] = 1
                    pending_name = alpha_only

    if pending_name:
        prev_en = mapper.translate_trait_strict(pending_name)
        if prev_en and prev_en not in traits:
            traits[prev_en] = 1

    return traits


def _parse_shop_slot(text: str) -> Optional[ShopSlot]:
    cleaned_text = text.replace("З", "3").replace("з", "3")
    lines = [ln.strip() for ln in cleaned_text.splitlines() if ln.strip()]
    if not lines:
        return None
    cost = None
    name_candidates: List[str] = []
    for ln in lines:
        stripped = re.sub(r"^[•·●○*.,\-\s]+", "", ln).strip()
        if not stripped:
            continue
        norm = strip_accents(stripped)
        if norm in UI_NOISE_NORM:
            continue
        m_cost = re.fullmatch(r"([1-5])\s*[vgVG]?", stripped)
        if m_cost:
            cost = int(m_cost.group(1))
            continue
        m_inline = re.match(r"^(.+?)\s+([1-5])\s*[vgVG]?$", stripped)
        if m_inline:
            name_candidates.append(m_inline.group(1).strip())
            cost = int(m_inline.group(2))
            continue
        name_candidates.append(stripped)

    if not name_candidates:
        return None
    raw_name = max(name_candidates, key=lambda s: sum(c.isalpha() for c in s))
    champ_name = mapper.match_champion_strict(raw_name)
    if not champ_name:
        return None
    return ShopSlot(name=champ_name, cost=cost)


def _parse_augments(rois: Dict[str, Any]) -> List[str]:
    """Detect and parse 3 augment cards when the augment selection overlay is visible."""
    header_text = strip_accents(rois.get("aug_header", {}).get("text", ""))
    has_header = any(kw in header_text for kw in AUGMENT_HEADER_KEYWORDS)

    cards: List[str] = []
    all_have_body = True
    for key in ("aug_1", "aug_2", "aug_3"):
        raw = rois.get(key, {}).get("text", "")
        lines = [
            ln.strip() for ln in raw.splitlines()
            if len(ln.strip()) >= 2 and strip_accents(ln) not in UI_NOISE_NORM
        ]
        if len(lines) < 2 or len(" ".join(lines)) < 20:
            all_have_body = False
        if (has_header and lines and len(" ".join(lines)) >= 4) or (len(lines) >= 2 and len(" ".join(lines)) >= 12):
            title = mapper.translate_augment(lines[0])
            desc = " ".join(lines[1:])[:140]
            cards.append(f"{title}: {desc}" if desc else title)

    if has_header and len(cards) >= 2:
        return cards
    if all_have_body and len(cards) == 3:
        return cards
    return []


EVENT_CHOICE_ITEMS = ("Kiếm Của Tay Bạc", "Giáp Đại Hàn", "Đai Bậc Hải Tặc")


def _canon_choice_item(text: str) -> str:
    norm = " ".join(strip_accents(text).lower().split())
    if len(norm) < 4:
        return ""
    try:
        raw = json.loads((Path(__file__).resolve().parent.parent / "data" / "vi_en_mapping.json").read_text(encoding="utf-8"))
        candidates = list((raw.get("items") or {}).keys()) + list(EVENT_CHOICE_ITEMS)
    except Exception:
        candidates = list(EVENT_CHOICE_ITEMS)
    best, best_score = "", 0.0
    for cand in candidates:
        cn = " ".join(strip_accents(cand).lower().split())
        if cn == norm:
            return cand
        # OCR drops diacritics/letters: compare shared prefix and length ratio
        common = 0
        for a, b in zip(cn, norm):
            if a != b:
                break
            common += 1
        score = common / max(len(cn), len(norm))
        if common >= 5 and score > best_score:
            best, best_score = cand, score
    return best if best_score >= 0.7 else text.strip()


def _parse_bottom_choice_items(rois: Dict[str, Any], centers=None) -> List[str]:
    """Detect the bottom "Chọn Một" item picker (event armory)."""
    lines = (rois.get("full") or {}).get("lines") or []
    has_header = any(strip_accents(str(ln.get("text", ""))) == "chon mot"
                     and len(ln.get("box", [])) == 4 and .75 < ln["box"][1] < .84 for ln in lines)
    cards: List[Tuple[float, str]] = []
    for ln in lines:
        box = ln.get("box") or []
        if len(box) != 4:
            continue
        cx, cy = box[0] + box[2] / 2.0, box[1] + box[3] / 2.0
        if 0.87 <= cy <= 0.95 and 0.22 <= cx <= 0.78:
            it = _canon_choice_item(str(ln.get("text", "")))
            if it:
                cards.append((cx, it))
    # "Chọn Một" header is mandatory: shop trait lines also sit at y~0.91 and must not fake an armory.
    if not has_header or len(cards) < 2:
        return []
    cards.sort()
    out: List[str] = []
    last = -1
    for cx, it in cards:
        if cx-last < .055:
            continue
        out.append(it)
        if centers is not None:
            centers.append(cx)
        last = cx
    return out if len(out) >= 2 else []


def _parse_anvil_items(rois: Dict[str, Any]) -> List[str]:
    """Detect item anvil / armory selection cards."""
    header_text = strip_accents(rois.get("aug_header", {}).get("text", ""))
    has_anvil_header = any(kw in header_text for kw in ANVIL_HEADER_KEYWORDS)

    matched_items: List[str] = []
    for key in ("aug_1", "aug_2", "aug_3"):
        raw = rois.get(key, {}).get("text", "")
        lines = [
            ln.strip() for ln in raw.splitlines()
            if len(ln.strip()) >= 2 and strip_accents(ln) not in UI_NOISE_NORM
        ]
        if not lines:
            continue
        item_en = lines[0] if emblem_name(lines[0]) else mapper.translate_item_strict(lines[0])
        if item_en:
            matched_items.append(item_en)

    if has_anvil_header and len(matched_items) >= 2:
        return matched_items
    if len(matched_items) >= 2 and not any(kw in header_text for kw in AUGMENT_HEADER_KEYWORDS):
        return matched_items
    return []


def parse_ocr_to_state(ocr_json: Dict[str, Any], prev: Optional[GameState] = None) -> GameState:
    """Merge Apple Vision OCR output into a GameState with screen-mode & uncertainty checks."""
    state = prev.model_copy(deep=True) if prev else GameState()
    rois = ocr_json.get("rois", {})

    stg = _parse_stage(rois["stage"].get("text", "")) if "stage" in rois else None
    # OCR can briefly misread a combat timer as a stage. Never reset a
    # running game on a backwards jump inside the same phase or late game.
    if prev and stg and prev.stage and stg < prev.stage and (stg[0]==prev.stage[0] or stg[0]>"2"):
        stg = prev.stage
    g = _extract_last_int(rois["gold"].get("text", "")) if "gold" in rois else None
    lvl, xp = _parse_level_xp(rois["level_xp"].get("text", "")) if "level_xp" in rois else (None, None)
    hp = _parse_hp(rois["hp_panel"].get("text", ""), rois["hp_panel"].get("lines")) if "hp_panel" in rois else None
    # A partially obscured tens digit can turn 95 into 5 for a single frame.
    # Require a second reading for unusually large jumps within the same game.
    state.hp_candidate = None
    if (prev and prev.screen_mode != "unknown" and hp is not None
            and (not stg or stg >= prev.stage) and abs(hp - prev.hp) >= 30
            and hp != prev.hp_candidate):
        state.hp_candidate = hp
        hp = None
    state.xp_fresh = bool(xp and lvl and 1 <= lvl <= 11)
    state.hp_fresh = hp is not None
    state.gold_fresh = g is not None and 0 <= g <= 999
    parsed_traits = _parse_traits(rois["traits"].get("text", "")) if "traits" in rois else {}

    state.shop_fresh = False
    shop_slots: List[ShopSlot] = []
    for i in range(1, 6):
        key = f"shop_{i}"
        if key in rois:
            slot = _parse_shop_slot(rois[key].get("text", ""))
            if slot:
                slot.slot = i
                shop_slots.append(slot)

    # The last shop card drifts to the right on the Mac client. Use the
    # full-frame name baseline to recover missed cards without guessing traits.
    for line in rois.get("full", {}).get("lines", []):
        box = line.get("box", [])
        if len(box) != 4 or not (.966 <= box[1] <= .987):
            continue
        idx = round((box[0] - .253) / .105) + 1
        if not 1 <= idx <= 5 or abs(box[0] - (.253 + (idx-1)*.105)) > .018:
            continue
        text = line.get("text", "").strip()
        exact = mapper.match_champion_strict(text)
        if exact and strip_accents(exact) == strip_accents(text):
            previous = next((s for s in shop_slots if s.slot == idx), None)
            if previous is None:
                shop_slots.append(ShopSlot(slot=idx, name=exact))
            elif previous.name != exact:
                previous.name, previous.cost = exact, None
    shop_slots.sort(key=lambda s:s.slot)

    state.anvil_centers = []
    anvil_items = _parse_anvil_items(rois)
    anvil_panel = "aug" if anvil_items else ""
    if not anvil_items:
        anvil_items = _parse_bottom_choice_items(rois, state.anvil_centers)
        anvil_panel = "bottom" if anvil_items else ""
    augments = [] if anvil_items else _parse_augments(rois)

    # Detect new match when stage regresses (e.g. 4-7 -> 1-2 or 2-1)
    if stg and prev is not None:
        cur_tup = _stage_tuple(stg)
        prev_tup = _stage_tuple(prev.stage)
        if cur_tup and prev_tup and cur_tup < prev_tup and prev.screen_mode != "unknown":
            state.board = []
            state.bench = []
            state.items = []
            state.traits = {}
            state.shop = []
            state.augments = []
            state.anvil_items = []
            state.target_comp = None
            state.target_comp_units = []
            state.locked_comp = None
            state.auto_committed = False
            state.locked_carry = None
            state.hp = 100
            state.level = 1
            state.gold = 0
            state.xp = "0/2"
            state.max_board = 1
            state.streak = ""

    bonus = max(0, (state.max_board or state.level) - state.level) if state.level else 0
    has_stage = stg is not None
    has_level = lvl is not None
    has_shop = len(shop_slots) > 0
    has_traits = len(parsed_traits) > 0
    has_gold = (g is not None and 0 <= g <= 999) and (has_stage or has_level or has_shop)
    hud_signals = sum([has_stage, has_level, has_shop, has_traits, has_gold])
    all_shop_rois_present_empty = all(
        f"shop_{i}" in rois and not rois[f"shop_{i}"].get("text", "").strip()
        for i in range(1, 6)
    )

    warnings: List[str] = []

    if len(anvil_items) >= 2:
        state.screen_mode = "item_anvil"
        state.ocr_confidence = "high" if len(anvil_items) >= 3 else "medium"
        if stg:
            state.stage = stg
        if g is not None and 0 <= g <= 999:
            state.gold = g
        if lvl is not None and 1 <= lvl <= 11:
            state.level = lvl
            state.max_board = lvl + min(bonus, 2)
        if xp:
            state.xp = xp
        if hp is not None:
            state.hp = hp
        if parsed_traits:
            state.traits = parsed_traits
        state.anvil_items = anvil_items
        state.anvil_panel = anvil_panel
        state.augments = []
    elif len(augments) >= 2:
        state.screen_mode = "augment"
        state.anvil_panel = ""
        state.ocr_confidence = "high" if len(augments) == 3 else "medium"
        if stg:
            state.stage = stg
        if g is not None and 0 <= g <= 999:
            state.gold = g
        if lvl is not None and 1 <= lvl <= 11:
            state.level = lvl
            state.max_board = lvl + min(bonus, 2)
        if xp:
            state.xp = xp
        if hp is not None:
            state.hp = hp
        if parsed_traits:
            state.traits = parsed_traits
        state.augments = augments
        state.anvil_items = []
    elif has_stage and stg.endswith("-4") and stg != "1-4" and not has_shop and not has_level:
        state.screen_mode = "carousel"
        state.anvil_panel = ""
        state.ocr_confidence = "medium"
        state.stage = stg
        if hp is not None:
            state.hp = hp
        if parsed_traits:
            state.traits = parsed_traits
        state.shop = []
        state.augments = []
        state.anvil_items = []
        warnings.append("Vòng Đi chợ — ưu tiên nhặt mảnh đồ còn thiếu cho đội mục tiêu.")
    elif has_stage and stg.startswith("1-") and not has_shop and not has_level:
        # Normal opening combat also hides the shop and XP bar.
        prompts = strip_accents(" ".join(str(l.get("text", "")) for l in rois.get("full", {}).get("lines", [])))
        state.screen_mode = "tutorial" if any(t in prompts for t in ("huong dan", "keo tuong")) else "opening"
        if hp is not None:
            state.hp = hp
        state.anvil_panel = ""
        state.ocr_confidence = "medium"
        state.stage = stg
        state.shop = []
        state.augments = []
        state.anvil_items = []
    elif hud_signals >= 2:
        state.screen_mode = "planning_or_combat"
        if not state.hp_fresh:
            warnings.append("Chưa đọc được máu ở ảnh này, đang hiển thị giá trị cũ.")
        if not state.gold_fresh:
            warnings.append("Chưa đọc được vàng ở ảnh này, đang hiển thị giá trị cũ.")
        state.anvil_panel = ""
        state.ocr_confidence = "high" if (has_stage and has_level and (has_shop or has_traits)) else "medium"
        state.augments = []
        state.anvil_items = []
        if stg:
            state.stage = stg
        if g is not None and 0 <= g <= 999:
            state.gold = g
        if lvl is not None and 1 <= lvl <= 11:
            state.level = lvl
            state.max_board = lvl + min(bonus, 2)
        if xp:
            state.xp = xp
        if hp is not None:
            state.hp = hp

        if parsed_traits:
            state.traits = parsed_traits
        elif "traits" in rois:
            raw_traits_text = rois["traits"].get("text", "").strip()
            if not raw_traits_text:
                state.traits = {}
            elif state.traits:
                warnings.append("Cột Tộc/Hệ đang bị che (tooltip/hiệu ứng) — tạm giữ Tộc/Hệ vòng trước.")

        if shop_slots:
            state.shop = shop_slots
            state.shop_fresh = True
        elif all_shop_rois_present_empty and has_level and has_gold:
            state.shop = []
        elif not state.stage.endswith("-4"):
            warnings.append("Chưa đọc rõ Shop ở khung hình này — giữ tạm Shop trước đó.")
    else:
        # Non-match screen (Lobby, loading screen, or occluded window): preserve prior match state
        state.screen_mode = "non_match_or_uncertain"
        state.ocr_confidence = "low"
        state.augments = []
        state.anvil_items = []
        warnings.append("Không thấy HUD trận đấu (Sảnh chờ, màn hình tải hoặc cửa sổ bị che) — tạm dừng cập nhật gợi ý.")

    if state.screen_mode == "planning_or_combat" and lvl and has_shop:
        for line in rois.get("full", {}).get("lines", []):
            box = line.get("box") or []
            if len(box) != 4 or not (.37 < box[0] < .57 and .15 < box[1] < .30):
                continue
            match = re.fullmatch(r"(\d{1,2})\s*/\s*(\d{1,2})", str(line.get("text", "")).strip())
            if match:
                count, limit = map(int, match.groups())
                if lvl <= limit <= lvl + 2 and count <= limit:
                    state.max_board = limit
                    break
    state.warnings = warnings
    return state
