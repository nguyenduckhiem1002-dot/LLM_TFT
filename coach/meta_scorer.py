"""Meta comp scoring and pivot recommendation with comp-lock & hysteresis."""

import copy
import re
from typing import Any, Dict, List, Optional, Tuple
from coach.config import META_COMPS_PATH, load_json
from coach.data_store import load_cached
from coach.resources import Resources
from coach.formation import layouts
from coach.emblems import trait_key
from coach import rl_store
from coach.vi_en_map import strip_accents


def load_meta_comps() -> List[Dict[str, Any]]:
    root = META_COMPS_PATH.parent
    current_patch = (load_cached(root / "meta_version.json", {}) or {}).get("patch")
    extra = load_cached(root / "meta_comps_metatft.json", []) or []
    fresh = {c["name"]: c for c in extra if isinstance(c, dict) and c.get("name")
             and current_patch and c.get("patch") == current_patch}
    curated = load_cached(META_COMPS_PATH, []) or []
    comps = []
    seen = set()
    for c in curated:
        if not isinstance(c, dict):
            continue
        name = c.get("name")
        if name in seen:
            continue
        # A curated comp from a previous patch must not hide fresh crawler data.
        selected = fresh.get(name, c) if current_patch and c.get("patch") != current_patch else c
        comps.append({**selected, "core_items": dict(selected.get("core_items") or {})})
        seen.add(name)
    for c in extra:
        if isinstance(c, dict) and c.get("name") not in seen and (
                not current_patch or c.get("patch") == current_patch):
            comps.append({**c, "core_items": dict(c.get("core_items") or {})})
            seen.add(c.get("name"))
    ranked = load_cached(root / "meta_items.json", {}) or {}
    curated_patch = next((c.get("patch") for c in curated if isinstance(c, dict) and c.get("patch")), None)
    if ranked.get("set") == "TFTSet19" and (not current_patch or current_patch == curated_patch):
        for comp in comps:
            builds = ranked.get("teams", {}).get(comp["name"], {}).get("builds", {})
            for name, stats in builds.items():
                if name in comp.get("units", []):
                    comp.setdefault("core_items", {})[name] = stats["items"]
    return comps


def _extract_unit_and_items(entry: str) -> Tuple[str, List[str]]:
    """Strip star/item annotations like 'Ekko 2★ [Evenshroud, Spirit Visage]'."""
    equipped: List[str] = []
    m_items = re.search(r"\[([^\]]+)\]", entry)
    if m_items:
        equipped = [x.strip() for x in m_items.group(1).split(",") if x.strip()]
    base = re.sub(r"\[[^\]]*\]", "", entry)
    base = re.sub(r"\s+\d+★.*$", "", base).strip()
    return base, equipped


def score_comps(
    board: List[str],
    bench: List[str],
    shop: List[str],
    traits: Dict[str, int],
    items: List[str],
    locked_comp: Optional[str] = None,
    current_target: Optional[str] = None,
    limit: int = 3,
    pool_signal: Optional[Dict[str, float]] = None,
    stage: str = "",
    deployed: Optional[List[str]] = None,
    contested: Optional[Dict[str,int]] = None,
    equipped_items=None, selected_augments=(),
    hp: Optional[float] = None,
    gold: Optional[float] = None,
    streak: str = "",
    lobby_tempo: Optional[float] = None,
    include_ctx: bool = False,
) -> List[Dict[str, Any]]:
    """Score all meta comps against current board, bench, shop, traits, and items."""
    comps = load_meta_comps()
    if not comps:
        return []
    aug_fit_arg = float(len(selected_augments)) * 5.0 if selected_augments else None

    owned_norm = set()
    gear = {h:set(v) for h,v in (equipped_items or {}).items()}
    for raw_u in board + bench:
        u_name, equipped = _extract_unit_and_items(raw_u)
        if u_name:
            owned_norm.add(strip_accents(u_name))
        if equipped:
            gear.setdefault(u_name,set()).update(equipped)

    shop_norm = {strip_accents(u) for u in shop}
    trait_norm = {trait_key(t): (t, count) for t, count in traits.items() if count > 0}
    resources = Resources(items, gear, selected_augments)
    pool_norm = {strip_accents(k): float(v) for k, v in (pool_signal or {}).items() if v is not None}

    phase = int(stage[0]) if stage and stage[0].isdigit() else 0
    field = {strip_accents(_extract_unit_and_items(u)[0]) for u in (deployed or [])}
    costs = load_cached(META_COMPS_PATH.parent / "champion_costs.json", {}) or {}
    scored: List[Dict[str, Any]] = []
    for comp in comps:
        comp_units = comp.get("units", [])
        comp_units_norm = {strip_accents(u): u for u in comp_units}
        comp_traits_norm = {trait_key(t) for t in comp.get("traits", [])}

        matched_owned = [u for norm_u, u in comp_units_norm.items() if norm_u in owned_norm]
        matched_shop = [u for norm_u, u in comp_units_norm.items() if norm_u in shop_norm]
        missing_units = [u for norm_u, u in comp_units_norm.items() if norm_u not in owned_norm]

        matched_traits: List[str] = []
        trait_score = 0.0
        for t_norm, (t_orig, count) in trait_norm.items():
            if t_norm in comp_traits_norm:
                matched_traits.append(f"{t_orig} {count}")
                trait_score += (min(count, 6) * 2.5) if count >= 2 else 1.0

        core_items = comp.get("core_items", {})
        carry = comp.get("carry", "")
        resource_score, resource_reasons = resources.fit(comp, trait_norm, field)

        evidence_score = (
            len(matched_owned) * 3.0
            + len(matched_shop) * 1.4
            + trait_score
            + resource_score
        )

        front = {strip_accents(u) for u in comp.get("front", [])}
        available = (owned_norm | shop_norm) & set(comp_units_norm)
        stage_bonus = 0.0
        if phase in (1, 2):
            cheap = {u for u in available if costs.get(comp_units_norm[u], 9) in (1, 2)}
            stage_bonus = min(3, len(cheap)) + 2 * bool(cheap & front and cheap - front)
        elif phase == 3:
            stage_bonus = 2 * bool(front & owned_norm) + 2 * (strip_accents(carry) in available)
        elif phase >= 4:
            stage_bonus = 2 * (strip_accents(carry) in available) + bool(front & owned_norm)
        # Once most of the board is identified, purchases sitting on the
        # bench and traits alone should not lock us into a missing carry.
        weak_target = False
        if phase >= 3 and len(field) >= 3:
            overlap = len(field & set(comp_units_norm))
            weak_target = strip_accents(carry) not in field and overlap * 2 < len(field)
            stage_bonus += 3 * overlap + 5 * (strip_accents(carry) in field)
            if weak_target:
                stage_bonus -= 5
        evidence_score += stage_bonus
        tier_bonus = 1.5 if comp.get("tier") == "S" else 0.5
        is_locked = bool(locked_comp and strip_accents(locked_comp) == strip_accents(comp["name"]))
        lock_bonus = 8.0 if is_locked else 0.0
        hysteresis_bonus = (
            (1.0 if phase in (1, 2) else 2.5 if weak_target else 5.0)
            if (
                not locked_comp and (not weak_target or phase == 3)
                and current_target
                and strip_accents(current_target) == strip_accents(comp["name"])
                and (matched_owned or matched_traits)
            )
            else 0.0
        )

        pool_bonus = 0.0
        if pool_norm:
            ratios = [pool_norm[norm_u] for norm_u in comp_units_norm if norm_u in pool_norm]
            if ratios:
                mean_ratio = sum(ratios) / len(ratios)
                pool_bonus = max(-2.0, min(2.0, 2.0 * (mean_ratio - 1.0)))

        rivals = contested or {}
        carry_rivals = rivals.get(carry,0)
        contested_core = sum(min(2,rivals.get(n,0)) for n in set(comp.get("three_star",[])) | set(comp.get("front",[])) if n!=carry)
        if not locked_comp:
            pool_bonus -= min(12,4*carry_rivals + .75*contested_core)
        ctx = rl_store.build_context(
            item_fit=resources.last_item_points,
            augment_fit=resources.last_augment_points if selected_augments else aug_fit_arg,
            contested=carry_rivals + contested_core,
            hp=hp,
            gold=gold,
            stage=stage,
            streak=streak,
            lobby_tempo=lobby_tempo,
        )
        rl_bonus = rl_store.comp_bonus(comp["name"], ctx)
        score = evidence_score + tier_bonus + lock_bonus + hysteresis_bonus + pool_bonus + rl_bonus
        fit_level = "strong" if evidence_score >= 8.0 else ("medium" if evidence_score >= 3.5 else "low")

        reasons: List[str] = resource_reasons.copy()
        if carry_rivals:
            reasons.append(f"Thấy {carry_rivals} nhà giữ {carry}")
        if stage_bonus > 0:
            reasons.append({1: "Khung rẻ đầu trận", 2: "Khung rẻ đầu trận", 3: "Chuyển bài giữa trận"}.get(phase, "Khung cuối trận"))
        if matched_traits:
            reasons.append("Khớp tộc: " + ", ".join(matched_traits[:4]))
        if matched_owned:
            reasons.append("Đang có: " + ", ".join(matched_owned[:4]))
        if matched_shop:
            reasons.append("Shop có: " + ", ".join(matched_shop[:3]))
        if pool_bonus >= 0.5:
            reasons.append("Pool mở")
        elif pool_bonus <= -0.5:
            reasons.append("Pool bị tranh")
        match_reason = " · ".join(reasons) if reasons else "Chưa đủ dữ kiện — gợi ý tham khảo theo tier 19.2b"

        scored.append({
            "patch": comp.get("patch", "19.2b"),
            "name": comp["name"],
            "tier": comp.get("tier", "A"),
            "playstyle": comp.get("playstyle", ""),
            "score": round(score, 2),
            "resource_score": resource_score,
            "resource_reasons": resource_reasons,
            "evidence_score": round(evidence_score, 2),
            "pool_bonus": round(pool_bonus, 2),
            "carry_rivals": carry_rivals,
            "rl_bonus": round(rl_bonus, 2),
            "_ctx": ctx,
            "fit_level": fit_level,
            "carry": carry,
            "alt_carries": comp.get("alt_carries", []),
            "three_star": comp.get("three_star", []),
            "units": comp_units,
            "front": comp.get("front", []),
            "traits": comp.get("traits", []),
            "matched_owned": matched_owned,
            "matched_shop": matched_shop,
            "matched_traits": matched_traits,
            "match_reason": match_reason,
            "missing_units": missing_units,
            "core_items": core_items,
            "is_locked": is_locked,
        })

    scored.sort(key=lambda c: (c["is_locked"], c["score"]), reverse=True)
    positions = layouts()
    out = scored[:limit]
    for team in scored:
        if not include_ctx or team not in out:
            team.pop("_ctx", None)
    for team in out:
        team["cells"] = positions.get(team["name"], {}).get("cells", {})
    return out


def compute_shop_fits(shop: List[str], top_comps: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Map each shop champion name to Top 3 comp names that use it."""
    fits: Dict[str, List[str]] = {}
    for champ in shop:
        norm_c = strip_accents(champ)
        matched = [
            comp["name"]
            for comp in top_comps[:3]
            if any(strip_accents(u) == norm_c for u in comp.get("units", []))
        ]
        if matched:
            fits[champ] = matched
    return fits


def verified_comp(target, deployed):
    """Credit a result only if the carry and at least half the roster were observed."""
    if not target:
        return None
    comp = next((c for c in load_meta_comps() if c["name"] == target), None)
    if not comp:
        return None
    field = {strip_accents(_extract_unit_and_items(u)[0]) for u in deployed}
    units = {strip_accents(u) for u in comp["units"]}
    if strip_accents(comp.get("carry", "")) in field and len(field & units) * 2 >= len(units):
        return target
    return None


def commit_ready(comp, stage, deployed, bench, equipped=None):
    """Commit on the main carry or a strong late-stage core with a geared damage dealer."""
    if not comp or comp.get("fit_level") == "low" or not re.match(r"^[3-8]-", stage or ""):
        return False
    carry = comp.get("carry")
    if comp.get("carry_rivals", 0) >= 2:
        return False
    field = set(deployed)
    units = set(comp.get("units", []))
    if carry in field:
        return len((field | set(bench)) & units) >= 3
    if stage < "3-5" or comp.get("fit_level") != "strong" or len(field & units) < 4:
        return False
    damage = set(comp.get("alt_carries", [])) - set(comp.get("front", []))
    return any((equipped or {}).get(name) for name in damage & field & units)
