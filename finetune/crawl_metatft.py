"""Crawl MetaTFT comp stats for the current TFT set and emit training JSONL samples."""

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from coach.vi_en_map import mapper

BASE = "https://api-hc.metatft.com/tft-comps-api"
HEADERS = {"User-Agent": "Mozilla/5.0", "Origin": "https://www.metatft.com", "Referer": "https://www.metatft.com/"}

SYSTEM_DECISION = (
    "Bạn là huấn luyện viên TFT Set 19 cấp Thách Đấu, điều khiển tool tự chơi. "
    "Đọc trạng thái và chỉ trả lời đúng một object JSON theo yêu cầu."
)
SYSTEM_KNOWLEDGE = "Bạn là chuyên gia TFT Set 19. Trả lời ngắn gọn, chính xác bằng tiếng Việt."

TIER_RANK = {"S": 0, "A": 1, "B": 2, "C": 3}


def _get(path: str) -> Dict[str, Any]:
    r = requests.get(f"{BASE}/{path}", headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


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


def crawl(out_path: Path, max_comps: int = 40) -> int:
    cluster = int(_get("latest_cluster_id")["cluster_id"])
    cid = str(cluster)
    options = _get("comp_options")["results"]["options"]
    builds = _get("comp_builds")["results"]
    augs = _get("comp_augment_tiers")["results"]

    comp_rows: List[Dict[str, Any]] = []
    for key, levels in options.items():
        if not key.startswith(cid):
            continue
        seen = set()
        for lvl, rows in levels.items():
            if not isinstance(rows, list):
                continue
            for row in rows:
                sig = (row.get("units_list"), row.get("traits_list"))
                if sig in seen:
                    continue
                seen.add(sig)
                row["_level"] = int(lvl) if str(lvl).isdigit() else 8
                comp_rows.append(row)
    comp_rows.sort(key=lambda r: r.get("count", 0), reverse=True)
    comp_rows = comp_rows[:max_comps]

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

        # 1) Knowledge sample about the comp build.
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

        # 2) Augment-pick samples from MetaTFT tier list.
        aug_list = (augs.get(cluster_key) or {}).get("augments") or []
        ranked = [a for a in aug_list if a.get("tier") in TIER_RANK]
        if len(ranked) >= 3:
            top = ranked[0]
            others = ranked[1:6]
            rng.shuffle(others)
            cards = [top, others[0], others[1]]
            rng.shuffle(cards)
            pick = cards.index(top) + 1
            lines = [f"Vòng 3-2.", f"Đội hình đang theo: {', '.join(units[:5])}.", "Lõi được chọn:"]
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

        # 3) Item-holder samples from best builds.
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
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Crawled MetaTFT cluster {cluster}: {len(comp_rows)} comps -> {len(records)} samples -> {out_path}")
    return len(records)


def crawl_meta_comps(out_path: Path, max_comps: int = 40) -> int:
    """Emit MetaTFT comps in data/meta_comps.json schema for the live scorer."""
    cluster = int(_get("latest_cluster_id")["cluster_id"])
    cid = str(cluster)
    options = _get("comp_options")["results"]["options"]
    builds = _get("comp_builds")["results"]

    rows: List[Dict[str, Any]] = []
    for key, levels in options.items():
        if not key.startswith(cid):
            continue
        seen = set()
        for lvl, level_rows in levels.items():
            if not isinstance(level_rows, list):
                continue
            for row in level_rows:
                sig = row.get("units_list")
                if sig in seen:
                    continue
                seen.add(sig)
                row["_level"] = int(lvl) if str(lvl).isdigit() else 8
                rows.append(row)
    rows.sort(key=lambda r: r.get("count", 0), reverse=True)

    comps: List[Dict[str, Any]] = []
    used_names = set()
    for row in rows:
        if len(comps) >= max_comps:
            break
        cluster_key = row.get("cluster")
        units = list(dict.fromkeys(_canon_unit(u) for u in str(row.get("units_list", "")).split("&") if u))
        if len(units) < 4:
            continue
        traits = [
            _clean(t) for t in str(row.get("traits_list", "")).split("&") if t
        ]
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
        playstyle = f"Lvl {lvl}" if lvl <= 7 else ("Fast 9" if lvl >= 9 else "Fast 8")
        avg = float(row.get("avg") or 4.5)
        tier = "S" if avg <= 4.1 else ("A" if avg <= 4.5 else "B")
        top_trait = traits[0] if traits else "Meta"
        name = f"{carry} {top_trait}"
        if name in used_names:
            continue
        used_names.add(name)
        comps.append({
            "patch": "19.2b",
            "name": name,
            "tier": tier,
            "playstyle": playstyle,
            "units": units,
            "carry": carry,
            "alt_carries": [u for u in units if u != carry][:3],
            "three_star": [],
            "front": front,
            "traits": traits,
            "core_items": core_items,
        })

    out_path.write_text(json.dumps(comps, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {len(comps)} MetaTFT comps -> {out_path}")
    return len(comps)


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
    parser.add_argument("--max-comps", type=int, default=40)
    args = parser.parse_args()
    crawl(args.out, max_comps=args.max_comps)
    if args.meta_out:
        crawl_meta_comps(args.meta_out, max_comps=args.max_comps)


if __name__ == "__main__":
    main()
