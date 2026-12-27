"""Offline MLX holdout loss and deterministic JSON probes, isolated from the trainer."""
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from finetune.eval_gate import compute_aggregate_metrics, gate
from finetune.metrics import diagnostics, strict_object, valid_shape


def answer(text):
    return json.loads(text.split("</think>")[-1].strip())


def evaluate_adapter(folder, adapter):
    from mlx_lm import generate, load
    from mlx_lm.tuner.datasets import CacheDataset, create_dataset
    from mlx_lm.tuner.trainer import evaluate
    model, tokenizer = load("Qwen/Qwen3-0.6B", adapter_path=str(adapter))
    rows = [json.loads(line) for line in (folder/"test.jsonl").read_text().splitlines()]
    def loss(records):
        ds = create_dataset(records, tokenizer, SimpleNamespace(mask_prompt=True))
        return float(evaluate(model, CacheDataset(ds), batch_size=1, num_batches=-1, max_seq_length=768))
    decisions = [r for r in rows if "object JSON" in r["messages"][0]["content"]]
    results = dict(loss=loss(rows), decision_loss=loss(decisions),valid=0,correct=0,tasks={},checks=[])
    total_ms = 0.0
    for row in decisions:
        messages = row["messages"]
        prompt = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=False)
        t0 = time.perf_counter()
        raw = generate(model,tokenizer,prompt=prompt,max_tokens=384,verbose=False)
        total_ms += (time.perf_counter() - t0) * 1000.0
        task, metrics = diagnostics(messages,raw)
        if task not in ("plan","action","pick","holder"):
            raise ValueError("Invalid held-out reference")
        if row.get("partial_plan"):
            # These moves have no reference label, so a non-empty answer is not an error.
            metrics = {k: v for k, v in metrics.items() if k not in
                       ("buy_f1", "sell_f1", "in_f1", "out_f1", "items_f1")}
        check_entry = dict(task=task, metrics=metrics)
        if task in ("plan", "action"):
            gold_obj = strict_object(messages[-1]["content"]) or {}
            pred_obj = strict_object(raw) or {}
            check_entry["gold_action"] = gold_obj.get("action")
            check_entry["pred_action"] = pred_obj.get("action")
        results["checks"].append(check_entry)
        # Retain the original four probes for historical comparisons.
        key = "front" if task=="plan" else task
        if key in results["tasks"]:
            continue
        correct = metrics["primary_match"] and metrics.get("carry_match",1)
        results["valid"] += metrics["valid_schema"]
        results["correct"] += correct
        results["tasks"][key] = ("pass" if correct else "wrong_answer" if metrics["valid_schema"]
                                 else "invalid_schema" if metrics["valid_json"] else "invalid_json")
    if not ({"front","action","pick","holder"} <= set(results["tasks"].keys())):
        raise ValueError("Incomplete decision probes")

    agg = compute_aggregate_metrics(results["checks"])
    results.update(agg)
    results["ms_per_decision"] = round(total_ms / max(1, len(decisions)), 2)

    hard_path = folder / "hard_cases.jsonl"
    if not hard_path.is_file():
        hard_path = Path(__file__).resolve().parents[1] / "data/finetune/hard_cases.jsonl"
    if hard_path.is_file():
        hard_rows = [json.loads(ln) for ln in hard_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        hard_checks = []
        for row in hard_rows:
            messages = row["messages"]
            prompt = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=False)
            raw = generate(model, tokenizer, prompt=prompt, max_tokens=384, verbose=False)
            task, metrics = diagnostics(messages, raw)
            if task in ("plan", "action", "pick", "holder"):
                gold_obj = strict_object(messages[-1]["content"]) or {}
                pred_obj = strict_object(raw) or {}
                hard_checks.append({
                    "task": task,
                    "metrics": metrics,
                    "gold_action": gold_obj.get("action"),
                    "pred_action": pred_obj.get("action"),
                })
        results["hard_cases"] = compute_aggregate_metrics(hard_checks)

    return results


def passes(old, new):
    return gate(old, new)[0]


if __name__ == "__main__":
    print(json.dumps(evaluate_adapter(Path(sys.argv[1]), Path(sys.argv[2])),allow_nan=False))
