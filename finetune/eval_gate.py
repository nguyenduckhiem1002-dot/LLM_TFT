"""Automated Evaluation Gate for candidate MLX/GGUF adapters."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def compute_aggregate_metrics(checks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute json_valid_rate, economy_bacc, items_f1, carry_match from score checks."""
    if not checks:
        return {
            "json_valid_rate": 0.0,
            "economy_bacc": None,
            "items_f1": None,
            "carry_match": None,
        }

    valid_cnt = sum(int(c.get("metrics", {}).get("valid_schema", 0)) for c in checks)
    json_valid_rate = valid_cnt / len(checks)

    # Economy balanced accuracy over present classes in ("save", "level", "roll")
    cls_total: Counter[str] = Counter()
    cls_hit: Counter[str] = Counter()
    items_vals: List[float] = []
    carry_vals: List[float] = []

    for c in checks:
        m = c.get("metrics") or {}
        if "items_f1" in m:
            items_vals.append(float(m["items_f1"]))
        if "carry_match" in m:
            carry_vals.append(float(m["carry_match"]))
        gold_act = c.get("gold_action")
        pred_act = c.get("pred_action")
        if gold_act in ("save", "level", "roll"):
            cls_total[gold_act] += 1
            if pred_act == gold_act:
                cls_hit[gold_act] += 1

    recalls = [cls_hit[k] / cls_total[k] for k in ("save", "level", "roll") if cls_total[k] > 0]
    economy_bacc = (sum(recalls) / len(recalls)) if recalls else None
    items_f1 = (sum(items_vals) / len(items_vals)) if items_vals else None
    carry_match = (sum(carry_vals) / len(carry_vals)) if carry_vals else None

    return {
        "json_valid_rate": round(json_valid_rate, 6),
        "economy_bacc": round(economy_bacc, 6) if economy_bacc is not None else None,
        "items_f1": round(items_f1, 6) if items_f1 is not None else None,
        "carry_match": round(carry_match, 6) if carry_match is not None else None,
    }


ACTIONS = ("save", "level", "roll")
MIN_ACTION_TESTS = 50  # held-out rows per action before a comparison means anything
MAX_REGRESSION = 0.01


def action_shortage(gold_actions) -> Dict[str, int]:
    """Actions with too few held-out rows, with their counts."""
    counts = Counter(gold_actions)
    return {act: counts[act] for act in ACTIONS if counts[act] < MIN_ACTION_TESTS}


def _correct(check: Dict[str, Any]) -> float:
    metrics = check.get("metrics", {})
    return float(metrics.get("primary_match", 0) * metrics.get("carry_match", 1))


def paired_lower_bound(strata: List[List[float]], draws: int = 4000, seed: int = 0) -> float:
    """2.5th percentile of the mean paired difference, resampling rows within each stratum."""
    rng = np.random.default_rng(seed)
    means = [rng.choice(np.asarray(rows, dtype=np.float64), size=(draws, len(rows))).mean(axis=1)
             for rows in strata]
    return float(np.percentile(np.mean(means, axis=0), 2.5))


def gate(old: Dict[str, Any], new: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Evaluate whether `new` adapter report passes all promotion criteria vs `old`."""
    reasons: List[str] = []

    for label, rep in (("old", old), ("new", new)):
        for k in ("loss", "decision_loss"):
            val = rep.get(k)
            if not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                reasons.append(f"{label}.{k} invalid: {val!r}")

    if reasons:
        return False, reasons

    before, after = old.get("checks", []), new.get("checks", [])
    if [(c.get("task"), c.get("gold_action")) for c in before] != [(c.get("task"), c.get("gold_action")) for c in after]:
        return False, ["checks were not scored on the same test rows"]

    short = action_shortage(c.get("gold_action") for c in after)
    if short:
        return False, [f"không đủ dữ liệu: cần {MIN_ACTION_TESTS} mẫu test mỗi action, hiện có {short}"]

    if float(new.get("json_valid_rate", 0.0)) < 0.995:
        reasons.append(f"json_valid_rate {new.get('json_valid_rate')} < 0.995")

    diffs = [_correct(b) - _correct(a) for a, b in zip(before, after)]
    economy = [(c["gold_action"], float(b.get("pred_action") == c["gold_action"]) - float(c.get("pred_action") == c["gold_action"]))
               for c, b in zip(before, after) if c.get("gold_action") in ACTIONS]
    for name, strata in (
        ("decision accuracy", [diffs]),
        ("economy balanced accuracy", [[d for g, d in economy if g == act] for act in ACTIONS]),
    ):
        low = paired_lower_bound(strata)
        if low < -MAX_REGRESSION:
            reasons.append(f"{name}: cận dưới 95% của chênh lệch là {low:+.3f}, cho phép {-MAX_REGRESSION:+.3f}")
    if "hard_cases" in old:
        if "hard_cases" not in new:
            reasons.append("hard_cases missing from candidate")
        else:
            for key in ("json_valid_rate", "economy_bacc", "items_f1", "carry_match"):
                baseline = old["hard_cases"].get(key)
                current = new["hard_cases"].get(key)
                if baseline is not None and (current is None or float(current) < float(baseline) - 1e-9):
                    reasons.append(f"hard_cases.{key} regressed: {current!r} < {baseline!r}")
    if "ms_per_decision" in old and "ms_per_decision" in new:
        if (
            isinstance(old["ms_per_decision"], (int, float))
            and isinstance(new["ms_per_decision"], (int, float))
            and old["ms_per_decision"] > 0
            and new["ms_per_decision"] > old["ms_per_decision"] * 1.10
        ):
            reasons.append(f"latency regressed: {new['ms_per_decision']:.1f}ms > 1.10x {old['ms_per_decision']:.1f}ms")

    return (len(reasons) == 0), reasons


def run_gate_if_ready(runtime_dir: Path, data_dir: Path) -> Dict[str, Any]:
    """Optional post-meta-crawl eval gate hook."""
    latest = Path(runtime_dir) / "training" / "latest.json"
    if not latest.is_file():
        return {"skipped": True, "reason": "no_training_state"}
    state = json.loads(latest.read_text(encoding="utf-8"))
    cand = state.get("last_rejected", {}).get("folder")
    if not cand:
        return {"skipped": True, "reason": "no_candidate"}
    return {"skipped": True, "reason": "manual_eval_required_for_mlx", "candidate": cand}


def main() -> None:
    p = argparse.ArgumentParser(description="Run automated eval gate on two adapters.")
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    args = p.parse_args()

    from finetune.score import evaluate_adapter

    old_rep = evaluate_adapter(args.data, args.baseline)
    new_rep = evaluate_adapter(args.data, args.candidate)
    ok, reasons = gate(old_rep, new_rep)
    print(json.dumps({"passed": ok, "reasons": reasons, "baseline": old_rep, "candidate": new_rep}, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
