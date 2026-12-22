"""Evaluate JSON validity and action accuracy on a JSONL test set via llama-server."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coach.llm_client import _extract_think_and_json
from coach.vi_en_map import strip_accents


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    _, obj = _extract_think_and_json(text)
    return obj if isinstance(obj, dict) else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TFT-Qwen3-0.6B against a JSONL test set.")
    parser.add_argument("--test-file", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "finetune" / "test.jsonl")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8080/v1/chat/completions")
    args = parser.parse_args()

    lines = [ln for ln in args.test_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    total = len(lines)
    valid_json = 0
    action_match = 0
    action_total = 0

    for idx, ln in enumerate(lines, start=1):
        rec = json.loads(ln)
        msgs = rec["messages"]
        gold_text = msgs[-1]["content"]
        gold_json = extract_json(gold_text) or {}

        resp = requests.post(
            args.url,
            json={"messages": msgs[:-1], "temperature": 0.0, "max_tokens": 260},
            timeout=30,
        ).json()
        pred_text = resp["choices"][0]["message"]["content"]
        pred_json = extract_json(pred_text)

        if pred_json is not None:
            valid_json += 1
        for key in ("action", "pick", "holder"):
            if key not in gold_json:
                continue
            action_total += 1
            gold_v, pred_v = gold_json.get(key), (pred_json or {}).get(key)
            if key == "holder" and isinstance(gold_v, str) and isinstance(pred_v, str):
                ok = strip_accents(gold_v) == strip_accents(pred_v)
            else:
                ok = pred_v == gold_v
            if ok:
                action_match += 1
            break

        print(f"[{idx}/{total}] valid_json={pred_json is not None} pred={pred_json}")

    print(f"\nSummary: valid_json={valid_json}/{total}, primary_match={action_match}/{action_total}")


if __name__ == "__main__":
    main()
