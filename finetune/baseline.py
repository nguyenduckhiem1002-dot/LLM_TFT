"""Summarize completed, unassisted games without claiming rank from a small sample."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from coach.config import SCRATCH_DIR


def summarize(games):
    groups = defaultdict(list)
    skipped = {"assisted": 0, "incomplete": 0}
    for game in games:
        placement = game.get("placement")
        if game.get("assisted"):
            skipped["assisted"] += 1
        elif type(placement) is not int or not 1 <= placement <= 8:
            skipped["incomplete"] += 1
        else:
            groups[str(game.get("patch") or "unknown")].append(game)
    by_patch = {}
    for patch, rows in sorted(groups.items()):
        by_patch[patch] = {
            "games": len(rows),
            "avp": round(sum(g["placement"] for g in rows) / len(rows), 3),
            "top4_rate": round(sum(g["placement"] <= 4 for g in rows) / len(rows), 3),
            "blocked_events": sum(sum(int(r.get("blocked") or 0) for r in g.get("rounds", [])) for g in rows),
        }
    return {"by_patch": by_patch, "excluded": skipped}


def main():
    p = argparse.ArgumentParser(description="Baseline report for local round history")
    p.add_argument("--rounds", type=Path, default=SCRATCH_DIR / "rounds.json")
    args = p.parse_args()
    games = json.loads(args.rounds.read_text(encoding="utf-8"))
    print(json.dumps(summarize(games), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
