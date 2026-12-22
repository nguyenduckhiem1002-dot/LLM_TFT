"""Read-only pipeline monitor for continuous MLX fine-tuning, round learning, and OCR health."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coach.round_learning import status as learning_status
from coach.training_status import training_status
from finetune.continuous import parse_val_losses


def _load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _parse_recent_runs(log_path: Path, limit: int = 5) -> list[dict]:
    if not log_path.exists():
        return []
    text = re.sub(r"\x1b\[[0-9;]*m", "", log_path.read_text(encoding="utf-8", errors="replace"))
    runs = []
    current = None
    for line in text.splitlines():
        m_start = re.match(r"^(/.*?/\d+)\s+test/valid/train\s+\[([^\]]+)\]\s+resume\s+(\S+)", line)
        if m_start:
            if current:
                current["val_losses"] = parse_val_losses("\n".join(current.pop("_lines")))
                runs.append(current)
            current = {
                "run": Path(m_start.group(1)).name,
                "splits": m_start.group(2),
                "resume": Path(m_start.group(3)).name,
                "_lines": [],
                "tok_s": [],
            }
            continue
        if current is not None:
            current["_lines"].append(line)
            m_tok = re.match(r"^\s*\d+\s+[0-9.]+\s+[▼▲]\s+(\d+)\s+", line)
            if m_tok:
                current["tok_s"].append(int(m_tok.group(1)))
    if current:
        current["val_losses"] = parse_val_losses("\n".join(current.pop("_lines")))
        runs.append(current)
    return runs[-limit:]


def collect_report(runtime: Path = ROOT / ".runtime") -> dict:
    train = training_status(runtime)
    latest = _load_json(runtime / "training" / "latest.json", {})
    learn = learning_status(runtime / "round_learning")

    verified_codes: Counter = Counter()
    unverified_codes: Counter = Counter()
    for rf in sorted((runtime / "round_learning" / "reviews").glob("*.json")):
        rev = _load_json(rf, {})
        for f in rev.get("findings", []):
            code = f.get("code", "other")
            if f.get("verified"):
                verified_codes[code] += 1
            else:
                unverified_codes[code] += 1

    rounds_data = _load_json(runtime / "rounds.json", [])
    placed_games = [g for g in rounds_data if g.get("placement")]
    placements = [int(g["placement"]) for g in placed_games]
    total_rounds = sum(len(g.get("rounds", [])) for g in placed_games)
    with_details = sum(1 for g in placed_games for r in g.get("rounds", []) if r.get("details"))
    with_full_board = sum(
        1
        for g in placed_games
        for r in g.get("rounds", [])
        if any(isinstance(d, dict) and "full_board" in d for d in r.get("details", []))
    )
    timeout_actions = sum(
        1
        for g in placed_games
        for r in g.get("rounds", [])
        for a in r.get("actions", [])
        if "TimeoutExpired" in a or "OCR quá hạn" in a
    )
    focus_actions = sum(
        1
        for g in placed_games
        for r in g.get("rounds", [])
        for a in r.get("actions", [])
        if "frontmost" in a
    )

    rl_games = []
    rl_path = runtime / "rl_games.jsonl"
    if rl_path.exists():
        for ln in rl_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    rl_games.append(json.loads(ln))
                except ValueError:
                    pass

    return {
        "training": {
            **train,
            "last_rejected": latest.get("last_rejected"),
            "recent_runs": _parse_recent_runs(runtime / "continuous.log"),
        },
        "round_learning": {
            **learn,
            "verified_codes": dict(verified_codes.most_common()),
            "unverified_codes": dict(unverified_codes.most_common()),
        },
        "matches": {
            "games_in_rounds_json": len(rounds_data),
            "placed_games": len(placed_games),
            "recent_placements": placements[-10:],
            "avg_placement": round(sum(placements) / len(placements), 2) if placements else None,
            "top4_rate": round(sum(p <= 4 for p in placements) / len(placements), 3) if placements else None,
            "rl_games_count": len(rl_games),
            "total_rounds": total_rounds,
            "details_coverage_pct": round(100 * with_details / total_rounds, 1) if total_rounds else 0.0,
            "full_board_coverage_pct": round(100 * with_full_board / total_rounds, 1) if total_rounds else 0.0,
            "ocr_timeouts_per_game": round(timeout_actions / len(placed_games), 2) if placed_games else 0.0,
            "focus_errors_per_game": round(focus_actions / len(placed_games), 2) if placed_games else 0.0,
        },
    }


def _print_human(report: dict) -> None:
    tr = report["training"]
    print("=== 1. Continuous Fine-Tuning ===")
    print(
        f"Phase: {tr.get('phase')} | changed: {tr.get('changed', '?')}/{tr.get('minimum', '?')} | "
        f"stale: {tr.get('stale')}"
    )
    if tr.get("latest"):
        print(f"Latest adapter:  {tr['latest']}")
    if tr.get("serving"):
        print(f"Serving adapter: {tr['serving']}")
    if tr.get("val_loss") is not None:
        print(
            f"Latest val_loss: {tr['val_loss']} (baseline={tr.get('baseline_val_loss')}, "
            f"best_iter={tr.get('best_iter')})"
        )
    if tr.get("last_rejected"):
        print(f"Last rejected:   {tr['last_rejected']}")
    for r in tr.get("recent_runs", []):
        vals = ", ".join(f"{k}:{v}" for k, v in sorted(r["val_losses"].items()))
        avg_tok = round(sum(r["tok_s"]) / len(r["tok_s"])) if r["tok_s"] else "?"
        print(f"  Run {r['run']} [{r['splits']}] avg_tok/s={avg_tok} | val: {vals}")

    rl = report["round_learning"]
    print("\n=== 2. Round Learning ===")
    print(
        f"Reviewed: {rl.get('reviewed', 0)} | verified_examples: {rl.get('verified_examples', 0)} | "
        f"strategy_examples: {rl.get('strategy_examples', 0)} | errors: {rl.get('errors', 0)} | "
        f"rush: {rl.get('rush', False)}"
    )
    print(f"Verified codes:   {rl.get('verified_codes', {})}")
    print(f"Unverified codes: {rl.get('unverified_codes', {})}")

    m = report["matches"]
    print("\n=== 3. Match & OCR Health ===")
    print(
        f"Placed games: {m['placed_games']} (rl_games={m['rl_games_count']}) | "
        f"avg_place={m['avg_placement']} | top4={m['top4_rate']} | recent={m['recent_placements']}"
    )
    print(
        f"Details coverage: {m['details_coverage_pct']}% | full_board coverage: {m['full_board_coverage_pct']}% | "
        f"OCR timeouts/game: {m['ocr_timeouts_per_game']} | focus/game: {m['focus_errors_per_game']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor TFT Coach training and review pipeline.")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of text.")
    args = parser.parse_args()
    report = collect_report()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_human(report)


if __name__ == "__main__":
    main()
