"""Offline reporting via a local chat endpoint. Does not select adapters."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finetune.eval_gate import compute_aggregate_metrics
from finetune.metrics import diagnostics, strict_object


def _eval_file(test_file: Path, url: str) -> dict:
    totals = defaultdict(Counter)
    counts = defaultdict(Counter)
    checks = []
    for line in test_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        messages = json.loads(line)["messages"]
        if diagnostics(messages, "")[0] == "excluded":
            counts["excluded"]["invalid_reference"] += 1
            totals["excluded"]["invalid_reference"] += 1
            continue
        response = requests.post(url, json={"messages": messages[:-1],
                                 "temperature": 0.0, "max_tokens": 384}, timeout=60)
        response.raise_for_status()
        prediction = response.json()["choices"][0]["message"]["content"]
        if not isinstance(prediction, str):
            raise ValueError("Missing generated text")
        task, scores = diagnostics(messages, prediction)
        totals[task].update(scores)
        counts[task].update(scores.keys())
        if task in ("plan", "action", "pick", "holder"):
            gold_obj = strict_object(messages[-1]["content"]) or {}
            pred_obj = strict_object(prediction) or {}
            checks.append({
                "task": task,
                "metrics": scores,
                "gold_action": gold_obj.get("action"),
                "pred_action": pred_obj.get("action"),
            })
    if not counts:
        raise ValueError("Empty test set")
    out = {task: {k: {"mean": totals[task][k]/n, "n": n}
                  for k, n in metrics.items()}
           for task, metrics in counts.items()}
    out["aggregate"] = compute_aggregate_metrics(checks)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-file", type=Path, default=ROOT/"data/finetune/test.jsonl")
    parser.add_argument("--hard-file", type=Path, default=None)
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    args = parser.parse_args()
    report = _eval_file(args.test_file, args.url)
    if args.hard_file and args.hard_file.is_file():
        report["hard_cases"] = _eval_file(args.hard_file, args.url)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
