"""Crawl static TFT Set data (champions, items, augments) from CommunityDragon."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from coach.config import DATA_DIR, load_json
from coach.data_store import atomic_write_json
from coach.schemas import validate_champion_costs, validate_game_data

CDRAGON_EN_US = "https://raw.communitydragon.org/latest/cdragon/tft/en_us.json"
CDRAGON_META = "https://raw.communitydragon.org/latest/content-metadata.json"


def default_set_number() -> int:
    pos = load_json(DATA_DIR / "meta_positions.json", {}) or {}
    m = re.search(r"(\d+)", str(pos.get("set", "TFTSet19")))
    return int(m.group(1)) if m else 19


def _get_json(url: str, timeout: int = 30, retries: int = 3) -> Dict[str, Any]:
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_exc}") from last_exc


def fetch_raw() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    return _get_json(CDRAGON_EN_US), _get_json(CDRAGON_META)


def _find_set_entry(raw: Dict[str, Any], set_number: int) -> Dict[str, Any]:
    target_mutator = f"TFTSet{set_number}"
    set_data = raw.get("setData")
    if isinstance(set_data, list):
        for entry in set_data:
            if not isinstance(entry, dict):
                continue
            if entry.get("number") == set_number or entry.get("mutator") == target_mutator:
                return entry
    sets = raw.get("sets")
    if isinstance(sets, dict):
        if str(set_number) in sets and isinstance(sets[str(set_number)], dict):
            return sets[str(set_number)]
        for entry in sets.values():
            if isinstance(entry, dict) and (
                entry.get("number") == set_number or entry.get("mutator") == target_mutator
            ):
                return entry
    return {}


def parse_cdragon(
    raw: Dict[str, Any],
    set_number: int,
    metadata: Optional[Dict[str, Any]] = None,
    fetched: Optional[float] = None,
) -> Dict[str, Any]:
    """Parse CommunityDragon TFT en_us.json into normalized game_data.json schema."""
    set_entry = _find_set_entry(raw, set_number)
    champions: Dict[str, Dict[str, Any]] = {}
    for ch in set_entry.get("champions", []) or []:
        if not isinstance(ch, dict):
            continue
        name = str(ch.get("name") or "").strip()
        api = str(ch.get("apiName") or "").strip()
        cost = ch.get("cost")
        traits = [str(t).strip() for t in (ch.get("traits") or []) if str(t).strip()]
        if not name or not api or type(cost) is not int or not (1 <= cost <= 5) or not traits:
            continue
        champions[name] = {"api": api, "cost": cost, "traits": traits}

    all_items = raw.get("items", []) or []
    api_to_name: Dict[str, str] = {}
    for it in all_items:
        if isinstance(it, dict):
            api = str(it.get("apiName") or "").strip()
            name = str(it.get("name") or "").strip()
            if api and name:
                api_to_name[api] = name

    items: Dict[str, Dict[str, Any]] = {}
    augments: Dict[str, Dict[str, Any]] = {}
    for it in all_items:
        if not isinstance(it, dict):
            continue
        name = str(it.get("name") or "").strip()
        api = str(it.get("apiName") or "").strip()
        if not name or not api:
            continue
        if "augment" in api.lower():
            augments[name] = {"api": api}
            continue
        raw_comp = it.get("composition") or it.get("from") or []
        comp_names = [api_to_name.get(str(c), str(c)) for c in raw_comp if c]
        items[name] = {"api": api, "components": comp_names}

    for aug in set_entry.get("augments", []) or []:
        if isinstance(aug, dict):
            name = str(aug.get("name") or "").strip()
            api = str(aug.get("apiName") or "").strip()
            if name and api:
                augments[name] = {"api": api}

    patch = "unknown"
    if isinstance(metadata, dict) and metadata.get("version"):
        patch = str(metadata["version"]).strip()
    elif raw.get("patch"):
        patch = str(raw["patch"]).strip()

    hash_payload = json.dumps(
        {"champions": champions, "items": items},
        sort_keys=True,
        ensure_ascii=False,
    )
    data_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()

    return {
        "set": f"TFTSet{set_number}",
        "patch": patch,
        "data_hash": data_hash,
        "fetched": float(fetched if fetched is not None else time.time()),
        "champions": champions,
        "items": items,
        "augments": augments,
    }


def champion_costs_from(game_data: Dict[str, Any]) -> Dict[str, int]:
    champs = game_data.get("champions") or {}
    return {
        name: int(info["cost"])
        for name, info in champs.items()
        if isinstance(info, dict) and isinstance(info.get("cost"), int) and 1 <= info["cost"] <= 5
    }


def merge_vi_en(mapping: Dict[str, Any], game_data: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """Add English identity entries from game_data without overwriting existing Vietnamese keys."""
    out: Dict[str, Dict[str, str]] = {
        k: dict(v) if isinstance(v, dict) else {}
        for k, v in (mapping or {}).items()
    }
    traits = out.setdefault("traits", {})
    items = out.setdefault("items", {})
    augments = out.setdefault("augments", {})

    for info in (game_data.get("champions") or {}).values():
        for t in info.get("traits") or []:
            if t and t not in traits:
                traits[t] = t
    for name in game_data.get("items") or {}:
        if name and name not in items:
            items[name] = name
    for name in game_data.get("augments") or {}:
        if name and name not in augments:
            augments[name] = name
    return out


def crawl_cdragon(
    out_path: Optional[Path] = None,
    set_number: Optional[int] = None,
) -> Dict[str, Any]:
    raw, meta = fetch_raw()
    gd = parse_cdragon(raw, set_number or default_set_number(), metadata=meta)
    if out_path is not None:
        atomic_write_json(out_path, gd, validate=validate_game_data)
    return gd


def write_champion_costs(path: Path, game_data: Dict[str, Any]) -> Dict[str, int]:
    costs = champion_costs_from(game_data)
    known = set(game_data.get("champions", {}).keys())
    atomic_write_json(path, costs, validate=lambda d: validate_champion_costs(d, {c.lower() for c in known}))
    return costs
