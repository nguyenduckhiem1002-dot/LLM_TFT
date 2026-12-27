"""Crawl MetaTFT comp stats for the current TFT set and emit training JSONL & live meta JSON."""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from coach.data_store import atomic_write_json
from coach.config import load_json
from coach.schemas import validate_meta_comps, validate_meta_stats
from coach.vi_en_map import mapper

BASE = "https://api-hc.metatft.com/tft-comps-api"
HEADERS = {"User-Agent": "Mozilla/5.0", "Origin": "https://www.metatft.com", "Referer": "https://www.metatft.com/"}
DEFAULT_RANK = "MASTER,GRANDMASTER,CHALLENGER"

SYSTEM_DECISION = (
    "Bạn là huấn luyện viên TFT Set 19 cấp Thách Đấu, điều khiển tool tự chơi. "
    "Đọc trạng thái và chỉ trả lời đúng một object JSON theo yêu cầu."
)
SYSTEM_KNOWLEDGE = "Bạn là chuyên gia TFT Set 19. Trả lời ngắn gọn, chính xác bằng tiếng Việt."

TIER_RANK = {"S": 0, "A": 1, "B": 2, "C": 3}


def fetch_snapshot(rank: str = DEFAULT_RANK, expected_set: str = "TFTSet19",
                   expected_patch: Optional[str] = None) -> Dict[str, Any]:
    """Fetch all MetaTFT inputs once and reject a cluster change during the fetch."""
    initial = _get("latest_cluster_id")
    if initial.get("tft_set") and initial["tft_set"] != expected_set:
        raise ValueError(f"MetaTFT set mismatch: {initial['tft_set']}")
    if expected_patch and initial.get("patch") and initial["patch"] != expected_patch:
        raise ValueError("MetaTFT patch differs from CommunityDragon")
    cluster = int(initial["cluster_id"])
    params = {"rank": rank}
    options = _get("comp_options", params=params)["results"]["options"]
    builds = _get("comp_builds", params=params)["results"]
    augs = _get("comp_augment_tiers", params=params)["results"]
    final = _get("latest_cluster_id")
    if (int(final["cluster_id"]) != cluster or
            (final.get("tft_set") and final["tft_set"] != expected_set) or
            (initial.get("patch") and final.get("patch") and initial["patch"] != final["patch"])):
        raise ValueError("MetaTFT cluster/set changed while fetching")
    return {"cluster": cluster, "options": options, "builds": builds, "augs": augs}


def _get(path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    for attempt in range(3):
        try:
            response = requests.get(f"{BASE}/{path}", headers=HEADERS, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            if attempt == 2 or (isinstance(exc, requests.HTTPError) and
                                exc.response is not None and exc.response.status_code != 429 and exc.response.status_code < 500):
                raise
            time.sleep(0.5 * (2 ** attempt))
    raise AssertionError("unreachable")


def _clean(name: str) -> str:
    s = name.split("_", 1)[-1]
    s = re.sub(r"\d+", "", s)
    s = s.replace("_", "")
    s = re.sub(r"(?<!^)(?=[A-Z])", " ", s).strip()
    return s


def _canon_unit(name: str) -> str:
    clean = _clean(name)
    matched = mapper.match_champion_strict(clean)
    return matched or clean


def _canon_item(name: str) -> str:
    clean = _clean(name)
    return mapper.translate_item_strict(clean) or clean


TANK_ITEMS = {
    "gargoyle stoneplate", "crownguard", "warmog's armor", "bramble vest", "dragon's claw",
    "sunfire cape", "evenshroud", "spirit visage", "steadfast heart", "protector's vow",
}


def _comp_rows(cluster: int, options: Dict[str, Any]) -> List[Dict[str, Any]]:
    cid = str(cluster)
    rows: List[Dict[str, Any]] = []
    for key, levels in (options or {}).items():
        if not str(key).startswith(cid):
            continue
        seen = set()
        for lvl, level_rows in (levels or {}).items():
            if not isinstance(level_rows, list):
                continue
            for row in level_rows:
                sig = (row.get("units_list"), row.get("traits_list"))
                if sig in seen:
                    continue
                seen.add(sig)
                copy_row = dict(row)
                copy_row["_level"] = int(lvl) if str(lvl).isdigit() else 8
                rows.append(copy_row)
    rows.sort(key=lambda r: r.get("count", 0), reverse=True)
    return rows


def _extract_top4_win(row: Dict[str, Any]) -> tuple[Optional[float], Optional[float]]:
    places = row.get("places")
    if isinstance(places, list) and len(places) >= 8 and all(isinstance(x, (int, float)) for x in places[:8]):
        total = float(sum(places[:8]))
        if total > 0:
            return round(sum(places[:4]) / total, 4), round(places[0] / total, 4)
    top4 = row.get("top4")
    win = row.get("win")
    return (
        round(float(top4), 4) if isinstance(top4, (int, float)) else None,
        round(float(win), 4) if isinstance(win, (int, float)) else None,
    )


def crawl(out_path: Path, max_comps: int = 40, rank: str = DEFAULT_RANK,
          snapshot: Optional[Dict[str, Any]] = None) -> int:
    snapshot = snapshot or fetch_snapshot(rank)
    cluster, options, builds, augs = (snapshot[k] for k in ("cluster", "options", "builds", "augs"))

    comp_rows = _comp_rows(cluster, options)[:max_comps]

    rng = random.Random(0)
    records: List[Dict[str, Any]] = []
    for row in comp_rows:
        cluster_key = row.get("cluster")
        units = [_clean(u) for u in str(row.get("units_list", "")).split("&") if u]
        if len(units) < 4:
            continue
        lvl = row.get("_level", 8)
        b_list = (builds.get(cluster_key) or {}).get("builds") or []
        best_by_unit: Dict[str, List[str]] = {}
        for b in b_list:
            u = _clean(str(b.get("unit", "")))
            items = [_clean(i) for i in (b.get("buildName") or []) if i]
            if u and items and u not in best_by_unit:
                best_by_unit[u] = items[:3]
        build_txt = "; ".join(f"{u}: {', '.join(its)}" for u, its in list(best_by_unit.items())[:4])

        user_k = (
            f"Đội hình meta Set 19 gồm các tướng {', '.join(units)} chơi ở cấp {lvl} "
            f"thì nên build đồ chuẩn cho những ai?"
        )
        ans_k = (
            f"Đội hình {', '.join(units)} (thường chơi cấp {lvl}). "
            + (f"Đồ chuẩn: {build_txt}." if build_txt else "Ưu tiên đồ cho carry chính và tank hàng trước.")
        )
        records.append({
            "messages": [
                {"role": "system", "content": SYSTEM_KNOWLEDGE},
                {"role": "user", "content": user_k},
                {"role": "assistant", "content": ans_k},
            ]
        })

        aug_list = (augs.get(cluster_key) or {}).get("augments") or []
        ranked = [a for a in aug_list if a.get("tier") in TIER_RANK]
        if len(ranked) >= 3:
            top = ranked[0]
            others = ranked[1:6]
            rng.shuffle(others)
            cards = [top, others[0], others[1]]
            rng.shuffle(cards)
            pick = cards.index(top) + 1
            lines = ["Vòng 3-2.", f"Đội hình đang theo: {', '.join(units[:5])}.", "Lõi được chọn:"]
            for idx, card in enumerate(cards, start=1):
                lines.append(f"{idx}) {_clean(card['id'])} [MetaTFT: hạng {card['tier']}]")
            lines.append('Chọn 1 lõi. Nghĩ ngắn rồi trả JSON: {"pick": 1|2|3}')
            records.append({
                "messages": [
                    {"role": "system", "content": SYSTEM_DECISION},
                    {"role": "user", "content": "\n".join(lines)},
                    {
                        "role": "assistant",
                        "content": (
                            f"<think>\n{_clean(top['id'])} xếp hạng {top['tier']} trên MetaTFT, hợp đội hình nhất.\n</think>\n\n"
                            + json.dumps({"pick": pick})
                        ),
                    },
                ]
            })

        for u, its in list(best_by_unit.items())[:3]:
            item = its[0]
            sample_units = units[:6]
            records.append({
                "messages": [
                    {"role": "system", "content": SYSTEM_DECISION},
                    {
                        "role": "user",
                        "content": (
                            f"Đồ cần lắp: {item}.\n"
                            f"Tướng trên sân: {', '.join(sample_units)}.\n"
                            'Ai nên cầm? Nghĩ ngắn rồi trả JSON: {"holder": "tên tướng"}'
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f"<think>\nMetaTFT build chuẩn của {u} dùng {item}.\n</think>\n\n"
                            + json.dumps({"holder": u}, ensure_ascii=False)
                        ),
                    },
                ]
            })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(out_path)
    print(f"Crawled MetaTFT cluster {cluster}: {len(comp_rows)} comps -> {len(records)} samples -> {out_path}")
    return len(records)


def _build_comp_entries(
    rows: List[Dict[str, Any]],
    builds: Dict[str, Any],
    augs: Optional[Dict[str, Any]] = None,
    max_comps: int = 40,
    patch: str = "unknown",
) -> List[Dict[str, Any]]:
    comps: List[Dict[str, Any]] = []
    used_names = set()
    for row in rows:
        if len(comps) >= max_comps:
            break
        cluster_key = row.get("cluster")
        units = list(dict.fromkeys(_canon_unit(u) for u in str(row.get("units_list", "")).split("&") if u))
        if len(units) < 4:
            continue
        traits = [_clean(t) for t in str(row.get("traits_list", "")).split("&") if t]
        traits = [t for t in dict.fromkeys(traits) if t]
        lvl = int(row.get("_level", 8))
        b_list = (builds.get(cluster_key) or {}).get("builds") or []
        core_items: Dict[str, List[str]] = {}
        for b in b_list:
            u = _canon_unit(str(b.get("unit", "")))
            if u not in units or u in core_items:
                continue
            items = [_canon_item(i) for i in (b.get("buildName") or []) if i]
            if items:
                core_items[u] = items[:3]
            if len(core_items) >= 4:
                break
        if not core_items:
            continue
        carry = next(iter(core_items.keys()))
        front = [
            u for u, its in core_items.items()
            if any(i.lower() in TANK_ITEMS for i in its)
        ][:4]
        if not front:
            front = [u for u in units if u != carry][:2]
        playstyle = f"Standard {lvl}" if lvl <= 7 else ("Fast 9" if lvl >= 9 else "Fast 8")
        avg = float(row.get("avg") or 4.5)
        tier = "S" if avg <= 4.1 else ("A" if avg <= 4.5 else "B")
        top_trait = traits[0] if traits else "Meta"
        name = f"{carry} {top_trait}"
        if name in used_names:
            continue
        used_names.add(name)

        top4, win = _extract_top4_win(row)
        aug_entries = []
        for a in (augs or {}).get(cluster_key, {}).get("augments") or []:
            if a.get("id"):
                aug_entries.append({
                    "name": _clean(str(a["id"])),
                    "tier": a.get("tier"),
                    "avp_delta": round(float(a["avp_delta"]), 4) if isinstance(a.get("avp_delta"), (int, float)) else None,
                })

        comps.append({
            "patch": patch,
            "name": name,
            "tier": tier,
            "playstyle": playstyle,
            "units": units,
            "carry": carry,
            "carry_confidence": "inferred",
            "front_confidence": "inferred",
            "alt_carries": [u for u in units if u != carry][:3],
            "three_star": [],
            "front": front,
            "traits": traits,
            "core_items": core_items,
            "_stat": {
                "avp": round(avg, 4),
                "count": int(row.get("count") or 0),
                "top4": top4,
                "win": win,
                "level": lvl,
                "bis": core_items,
                "augments": aug_entries,
            },
        })
    return comps


def crawl_meta_comps(out_path: Path, max_comps: int = 40, rank: str = DEFAULT_RANK,
                     snapshot: Optional[Dict[str, Any]] = None, patch: Optional[str] = None) -> int:
    """Emit MetaTFT comps in data/meta_comps.json schema for the live scorer."""
    snapshot = snapshot or fetch_snapshot(rank)
    patch = patch or (load_json(ROOT / "data" / "game_data.json", {}) or {}).get("patch")
    if not patch:
        raise ValueError("A CommunityDragon patch is required for MetaTFT comps")
    rows = _comp_rows(snapshot["cluster"], snapshot["options"])
    entries = _build_comp_entries(rows, snapshot["builds"], max_comps=max_comps, patch=patch)
    comps = [{k: v for k, v in e.items() if k != "_stat"} for e in entries]
    atomic_write_json(out_path, comps, validate=validate_meta_comps, indent=1)
    print(f"Wrote {len(comps)} MetaTFT comps -> {out_path}")
    return len(comps)


def crawl_meta_stats(
    out_path: Optional[Path] = None,
    max_comps: int = 40,
    rank: str = DEFAULT_RANK,
    set_name: str = "TFTSet19",
    snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Crawl MetaTFT comp metrics (AVP, pick_rate, top4/win if available, BiS, augments)."""
    snapshot = snapshot or fetch_snapshot(rank, expected_set=set_name)
    cluster = snapshot["cluster"]
    rows = _comp_rows(cluster, snapshot["options"])
    entries = _build_comp_entries(rows, snapshot["builds"], augs=snapshot["augs"], max_comps=max_comps)

    total_count = sum(e["_stat"]["count"] for e in entries) or 1
    comps_stats: Dict[str, Any] = {}
    for e in entries:
        st = dict(e["_stat"])
        st["pick_rate"] = round(st["count"] / total_count, 6)
        comps_stats[e["name"]] = st

    payload = {
        "set": set_name,
        "cluster": str(cluster),
        "fetched": time.time(),
        "rank_filter": rank,
        "comps": comps_stats,
    }
    if out_path is not None:
        atomic_write_json(out_path, payload, validate=validate_meta_stats, indent=1)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl MetaTFT comps into training JSONL.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "finetune" / "metatft.jsonl",
    )
    parser.add_argument(
        "--meta-out",
        type=Path,
        default=ROOT / "data" / "meta_comps_metatft.json",
        help="Also export comps for the live meta scorer.",
    )
    parser.add_argument(
        "--stats-out",
        type=Path,
        default=None,
        help="Optional path to export meta_stats.json.",
    )
    parser.add_argument("--staging", type=Path, default=None, help="Write outputs into a staging directory only.")
    parser.add_argument("--rank", type=str, default=DEFAULT_RANK)
    parser.add_argument("--max-comps", type=int, default=40)
    parser.add_argument("--patch", default=None, help="Patch from the same CommunityDragon snapshot")
    args = parser.parse_args()
    patch = args.patch or (load_json(ROOT / "data" / "game_data.json", {}) or {}).get("patch")
    if args.meta_out and not patch:
        parser.error("--patch or an existing data/game_data.json is required for comps")
    snapshot = fetch_snapshot(args.rank)

    if args.staging is not None:
        args.staging.mkdir(parents=True, exist_ok=True)
        crawl(args.staging / "metatft.jsonl", max_comps=args.max_comps, snapshot=snapshot)
        crawl_meta_comps(args.staging / "meta_comps_metatft.json", max_comps=args.max_comps, snapshot=snapshot, patch=patch)
        crawl_meta_stats(args.staging / "meta_stats.json", max_comps=args.max_comps, snapshot=snapshot)
        return

    crawl(args.out, max_comps=args.max_comps, snapshot=snapshot)
    if args.meta_out:
        crawl_meta_comps(args.meta_out, max_comps=args.max_comps, snapshot=snapshot, patch=patch)
    if args.stats_out:
        crawl_meta_stats(args.stats_out, max_comps=args.max_comps, snapshot=snapshot)


if __name__ == "__main__":
    main()
