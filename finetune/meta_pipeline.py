"""Continuous Meta Adaptation pipeline: fetch -> validate -> diff -> derived -> atomic publish."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coach.config import DATA_DIR, SCRATCH_DIR, load_json
from coach.data_store import atomic_write_json
from coach.schemas import (
    known_champions,
    validate_champion_costs,
    validate_game_data,
    validate_meta_comps,
    validate_meta_derived,
    validate_meta_stats,
    validate_meta_version,
)
from finetune.crawl_cdragon import (
    champion_costs_from,
    crawl_cdragon,
    merge_vi_en,
)
from finetune.crawl_metatft import (
    DEFAULT_RANK,
    crawl_meta_comps,
    fetch_snapshot,
    crawl_meta_stats,
)
from finetune.meta_derived import build_meta_derived
from finetune.patch_diff import build_meta_version, detect


def _load_history(path: Path, now: float, keep_days: int = 14) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    cutoff = now - keep_days * 86400.0
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if isinstance(row, dict) and float(row.get("ts", 0)) >= cutoff:
                rows.append(row)
        except (ValueError, TypeError):
            continue
    return rows


def _write_history(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    tmp.replace(path)


def _write_status(meta_rt: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    atomic_write_json(meta_rt / "status.json", payload, backup=False, indent=2)
    return payload


def run_once(
    *,
    publish: bool = False,
    no_fetch: bool = False,
    staging_dir: Optional[Path] = None,
    eval_after: bool = False,
    data_dir: Path = DATA_DIR,
    runtime_dir: Path = SCRATCH_DIR,
    max_comps: int = 40,
    rank: str = DEFAULT_RANK,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    ts = float(now if now is not None else time.time())
    meta_rt = Path(runtime_dir) / "meta"
    meta_rt.mkdir(parents=True, exist_ok=True)
    lock_path = meta_rt / "lock"

    with lock_path.open("a", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)

        if no_fetch:
            if staging_dir is None:
                raise ValueError("--staging is required when --no-fetch is set")
            stage = Path(staging_dir)
        else:
            stage = meta_rt / "staging" / str(int(ts))
            stage.mkdir(parents=True, exist_ok=True)
            try:
                crawl_cdragon(stage / "game_data.json")
                gd_snapshot = load_json(stage / "game_data.json")
                snapshot = fetch_snapshot(rank, expected_set=gd_snapshot["set"],
                                          expected_patch=gd_snapshot["patch"])
                crawl_meta_comps(stage / "meta_comps_metatft.json", max_comps=max_comps,
                                 snapshot=snapshot, patch=gd_snapshot["patch"])
                crawl_meta_stats(stage / "meta_stats.json", max_comps=max_comps,
                                 snapshot=snapshot, set_name=gd_snapshot["set"])
            except Exception as exc:
                return _write_status(meta_rt, {
                    "status": "fetch_failed",
                    "updated": ts,
                    "error": f"{type(exc).__name__}: {exc}",
                    "staging": str(stage),
                })

        gd = load_json(stage / "game_data.json")
        mc = load_json(stage / "meta_comps_metatft.json")
        ms = load_json(stage / "meta_stats.json")

        errors: List[str] = []
        errors.extend(validate_game_data(gd))
        gd_champs = set((gd or {}).get("champions", {}).keys()) if isinstance(gd, dict) else set()
        known = known_champions(extra=gd_champs, game_data_path=stage / "game_data.json")
        errors.extend(validate_meta_comps(mc, known_champs=known))
        errors.extend(validate_meta_stats(ms, known_champs=known))
        if isinstance(gd, dict) and isinstance(ms, dict) and isinstance(mc, list):
            if gd.get("set") != ms.get("set"):
                errors.append("MetaTFT set differs from CommunityDragon")
            if any(c.get("patch") != gd.get("patch") for c in mc if isinstance(c, dict)):
                errors.append("MetaTFT comp patch differs from CommunityDragon")
            if set(ms.get("comps") or {}) != {c.get("name") for c in mc if isinstance(c, dict)}:
                errors.append("MetaTFT comps and stats do not describe the same snapshot")

        if errors:
            return _write_status(meta_rt, {
                "status": "invalid",
                "updated": ts,
                "errors": errors[:20],
                "staging": str(stage),
            })

        costs = champion_costs_from(gd)
        existing_costs = load_json(Path(data_dir) / "champion_costs.json", {}) or {}
        merged_costs = {**existing_costs, **costs}
        errors.extend(validate_champion_costs(merged_costs, known_champs=known))

        existing_map = load_json(Path(data_dir) / "vi_en_mapping.json", {}) or {}
        merged_map = merge_vi_en(existing_map, gd)

        derived = build_meta_derived(ms, gd, merged_costs, now=ts)
        errors.extend(validate_meta_derived(derived))

        prev_version = load_json(Path(data_dir) / "meta_version.json", None)
        hist_path = meta_rt / "history.jsonl"
        history = _load_history(hist_path, ts)
        shift = detect(prev_version, gd, ms, history, ts)
        version = build_meta_version(gd, ms, shift, ts)
        errors.extend(validate_meta_version(version))

        if errors:
            return _write_status(meta_rt, {
                "status": "invalid",
                "updated": ts,
                "errors": errors[:20],
                "staging": str(stage),
            })

        if publish:
            d = Path(data_dir)
            atomic_write_json(d / "game_data.json", gd, validate=validate_game_data)
            atomic_write_json(
                d / "champion_costs.json",
                merged_costs,
                validate=lambda x: validate_champion_costs(x, known_champs=known),
            )
            atomic_write_json(d / "vi_en_mapping.json", merged_map)
            atomic_write_json(
                d / "meta_comps_metatft.json",
                mc,
                validate=lambda x: validate_meta_comps(x, known_champs=known),
                indent=1,
            )
            atomic_write_json(
                d / "meta_stats.json",
                ms,
                validate=lambda x: validate_meta_stats(x, known_champs=known),
                indent=1,
            )
            atomic_write_json(d / "meta_derived.json", derived, validate=validate_meta_derived)
            atomic_write_json(d / "meta_version.json", version, validate=validate_meta_version)

            if shift.meta_shift:
                try:
                    import coach.rl_store as rl_store
                    soft_decay = getattr(rl_store, "soft_decay", None)
                    if callable(soft_decay):
                        soft_decay(
                            factor=0.3,
                            arms=list(shift.shifted_comps.keys()) or None,
                            reason="; ".join(shift.reasons),
                        )
                except Exception:
                    pass
                atomic_write_json(meta_rt / "shift.flag", version, backup=False)

            snapshot = {
                "ts": ts,
                "patch": version["patch"],
                "comps": {
                    name: float(info["avp"])
                    for name, info in (ms.get("comps") or {}).items()
                    if isinstance(info, dict) and isinstance(info.get("avp"), (int, float))
                },
            }
            history.append(snapshot)
            _write_history(hist_path, history)

        eval_result = None
        if eval_after:
            try:
                from finetune.eval_gate import run_gate_if_ready
                eval_result = run_gate_if_ready(runtime_dir=runtime_dir, data_dir=data_dir)
            except Exception as exc:
                eval_result = {"error": f"{type(exc).__name__}: {exc}"}

        return _write_status(meta_rt, {
            "status": "published" if publish else "staged",
            "updated": ts,
            "patch": version["patch"],
            "cluster": version["cluster"],
            "meta_shift": version["meta_shift"],
            "shift_reasons": version["shift_reasons"],
            "shifted_comps": version["shifted_comps"],
            "comps_count": len(mc),
            "staging": str(stage),
            "eval_result": eval_result,
        })


def main() -> None:
    parser = argparse.ArgumentParser(description="Run continuous meta adaptation pipeline.")
    parser.add_argument("--publish", action="store_true", help="Publish validated data atomically to data/.")
    parser.add_argument("--no-fetch", action="store_true", help="Use pre-populated --staging directory.")
    parser.add_argument("--staging", type=Path, default=None, help="Staging directory path.")
    parser.add_argument("--eval-after", action="store_true", help="Run automated eval gate after publish.")
    parser.add_argument("--max-comps", type=int, default=40)
    parser.add_argument("--rank", type=str, default=DEFAULT_RANK)
    args = parser.parse_args()
    result = run_once(
        publish=args.publish,
        no_fetch=args.no_fetch,
        staging_dir=args.staging,
        eval_after=args.eval_after,
        max_comps=args.max_comps,
        rank=args.rank,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("status") in ("fetch_failed", "invalid"):
        sys.exit(1)


if __name__ == "__main__":
    main()
