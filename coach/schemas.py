"""Schema validators for live data/*.json files."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from coach.config import DATA_DIR, load_json
from coach.data_store import find_non_finite
from coach.vi_en_map import EXTRA_CHAMPIONS, mapper, strip_accents

VALID_TIERS = {"S", "A", "B", "C"}


def known_champions(
    extra: Optional[Iterable[str]] = None,
    game_data_path: Optional[Path] = None,
) -> Set[str]:
    """Return known champion names (case-normalized and original) for schema validation."""
    names: Set[str] = set(EXTRA_CHAMPIONS)
    names.update(mapper._champions.values())
    gd_path = game_data_path or (DATA_DIR / "game_data.json")
    gd = load_json(gd_path, {}) or {}
    if isinstance(gd, dict) and isinstance(gd.get("champions"), dict):
        names.update(gd["champions"].keys())
    if extra:
        names.update(extra)
    return {strip_accents(n) for n in names if isinstance(n, str) and n.strip()}


def validate_meta_comps(
    data: Any,
    known_champs: Optional[Set[str]] = None,
) -> List[str]:
    errors = find_non_finite(data)
    if not isinstance(data, list):
        return errors + ["meta_comps must be a list"]
    if not data:
        return errors + ["meta_comps must not be empty"]
    known = known_champs if known_champs is not None else known_champions()
    for idx, comp in enumerate(data):
        prefix = f"comps[{idx}]"
        if not isinstance(comp, dict):
            errors.append(f"{prefix} must be a dict")
            continue
        name = comp.get("name")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"{prefix}.name must be non-empty string")
        tier = comp.get("tier")
        if tier not in VALID_TIERS:
            errors.append(f"{prefix}.tier invalid: {tier!r}")
        playstyle = comp.get("playstyle")
        if not isinstance(playstyle, str) or not playstyle.strip():
            errors.append(f"{prefix}.playstyle must be non-empty string")
        units = comp.get("units")
        if not isinstance(units, list) or len(units) < 4:
            errors.append(f"{prefix}.units must have >= 4 champions")
            units = []
        else:
            for u in units:
                if not isinstance(u, str) or not u.strip():
                    errors.append(f"{prefix}.units contains empty unit")
                elif known and strip_accents(u) not in known:
                    errors.append(f"{prefix}.units unknown champion: {u!r}")
        carry = comp.get("carry")
        if not isinstance(carry, str) or not carry.strip():
            errors.append(f"{prefix}.carry must be non-empty string")
        elif units and strip_accents(carry) not in {strip_accents(u) for u in units if isinstance(u, str)}:
            errors.append(f"{prefix}.carry {carry!r} not in units")
        traits = comp.get("traits")
        if not isinstance(traits, list) or not all(isinstance(t, str) and t.strip() for t in traits):
            errors.append(f"{prefix}.traits must be list of non-empty strings")
        core_items = comp.get("core_items")
        if not isinstance(core_items, dict) or not core_items:
            errors.append(f"{prefix}.core_items must be non-empty dict")
    return errors


def validate_champion_costs(
    data: Any,
    known_champs: Optional[Set[str]] = None,
) -> List[str]:
    errors = find_non_finite(data)
    if not isinstance(data, dict) or not data:
        return errors + ["champion_costs must be a non-empty dict"]
    known = known_champs if known_champs is not None else known_champions()
    for name, cost in data.items():
        if not isinstance(name, str) or not name.strip():
            errors.append("champion_costs contains empty champion key")
            continue
        if known and strip_accents(name) not in known:
            errors.append(f"champion_costs unknown champion: {name!r}")
        if type(cost) is not int or not (1 <= cost <= 5):
            errors.append(f"champion_costs[{name!r}] invalid cost: {cost!r}")
    return errors


def validate_game_data(data: Any) -> List[str]:
    errors = find_non_finite(data)
    if not isinstance(data, dict):
        return errors + ["game_data must be a dict"]
    for key in ("set", "patch", "data_hash", "champions", "items", "augments"):
        if key not in data:
            errors.append(f"game_data missing key: {key}")
    for key in ("set", "patch", "data_hash"):
        v = data.get(key)
        if not isinstance(v, str) or not v.strip():
            errors.append(f"game_data.{key} must be non-empty string")
    champs = data.get("champions")
    if not isinstance(champs, dict) or not champs:
        errors.append("game_data.champions must be non-empty dict")
    else:
        for name, info in champs.items():
            if not isinstance(name, str) or not name.strip() or not isinstance(info, dict):
                errors.append(f"game_data.champions[{name!r}] invalid")
                continue
            cost = info.get("cost")
            if type(cost) is not int or not (1 <= cost <= 5):
                errors.append(f"game_data.champions[{name!r}].cost invalid: {cost!r}")
            traits = info.get("traits")
            if not isinstance(traits, list) or not traits:
                errors.append(f"game_data.champions[{name!r}].traits must be non-empty list")
    for sect in ("items", "augments"):
        val = data.get(sect)
        if not isinstance(val, dict):
            errors.append(f"game_data.{sect} must be dict")
    return errors


def validate_meta_stats(
    data: Any,
    known_champs: Optional[Set[str]] = None,
) -> List[str]:
    errors = find_non_finite(data)
    if not isinstance(data, dict):
        return errors + ["meta_stats must be a dict"]
    for key in ("set", "cluster", "fetched", "rank_filter", "comps"):
        if key not in data:
            errors.append(f"meta_stats missing key: {key}")
    comps = data.get("comps")
    if not isinstance(comps, dict) or not comps:
        return errors + ["meta_stats.comps must be a non-empty dict"]
    known = known_champs if known_champs is not None else known_champions()
    for name, row in comps.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(row, dict):
            errors.append(f"meta_stats.comps[{name!r}] invalid")
            continue
        avp = row.get("avp")
        if not isinstance(avp, (int, float)) or not (1.0 <= float(avp) <= 8.0):
            errors.append(f"meta_stats.comps[{name!r}].avp out of [1,8]: {avp!r}")
        count = row.get("count")
        if not isinstance(count, (int, float)) or count < 0:
            errors.append(f"meta_stats.comps[{name!r}].count invalid: {count!r}")
        bis = row.get("bis")
        if not isinstance(bis, dict):
            errors.append(f"meta_stats.comps[{name!r}].bis must be dict")
        elif known:
            for unit in bis:
                if strip_accents(unit) not in known:
                    errors.append(f"meta_stats.comps[{name!r}].bis unknown unit: {unit!r}")
    return errors


def validate_meta_derived(data: Any) -> List[str]:
    errors = find_non_finite(data)
    if not isinstance(data, dict):
        return errors + ["meta_derived must be a dict"]
    for key in ("updated", "flex_matrix", "early_slam_scores"):
        if key not in data:
            errors.append(f"meta_derived missing key: {key}")
    if not isinstance(data.get("flex_matrix"), dict):
        errors.append("meta_derived.flex_matrix must be dict")
    if not isinstance(data.get("early_slam_scores"), dict):
        errors.append("meta_derived.early_slam_scores must be dict")
    return errors


def validate_meta_version(data: Any) -> List[str]:
    errors = find_non_finite(data)
    if not isinstance(data, dict):
        return errors + ["meta_version must be a dict"]
    for key in ("patch", "data_hash", "cluster", "updated", "meta_shift", "shift_reasons", "shifted_comps"):
        if key not in data:
            errors.append(f"meta_version missing key: {key}")
    if not isinstance(data.get("meta_shift"), bool):
        errors.append("meta_version.meta_shift must be bool")
    return errors
