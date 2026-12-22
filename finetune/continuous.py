"""Train isolated MLX candidates from local strategy data and reviewed corrections."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback
import time

from coach.round_learning import examples, status as learning_status
from finetune.prepare_data import SYSTEM_KNOWLEDGE, validate_record, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / ".runtime/training"
OBSERVED = ROOT / ".runtime/observed_units.json"
REVIEW = ROOT / "data/finetune/reviewed.jsonl"


def example(q, a):
    return {"messages": [{"role": r, "content": s} for r, s in
                         zip(("system", "user", "assistant"), (SYSTEM_KNOWLEDGE, q, a))]}


def dataset():
    records = []
    bis = json.loads((ROOT / "data/champion_bis.json").read_text())
    for name, info in bis.items():
        row = "trước" if info["role"] == "front" else "sau"
        items = [i for i in info["items_vi"] if i]
        if items:
            records.append(example(f"{name} xếp hàng nào và dùng đồ gì?",
                                   f"Xếp {name} hàng {row}. Ưu tiên " + ", ".join(items) + "."))
        for item, recipe in zip(info["items_vi"], info["recipes"]):
            if item and recipe:
                records.append(example(f"Ghép {item} cho {name} từ mảnh nào?", recipe))
    for c in json.loads((ROOT / "data/meta_comps.json").read_text()):
        for stage, plan in [(2, "Giữ máu bằng tướng 2★, đủ tuyến trước và sát thương. Hạn chế roll."),
                            (3, f"Chuyển dần sang {c['name']} khi có tướng nâng cấp. Giữ tướng 2★ đến khi có người thay."),
                            (4, f"Hoàn thiện bài {c['name']} theo hướng {c['playstyle']}.")]:
            records.append(example(f"Vòng {stage}-2, định chơi {c['name']}, xếp bài thế nào?",
                                   plan + f" Chủ lực mục tiêu là {c['carry']}. Tuyến trước gồm " + ", ".join(c["front"]) + "."))
    records.append(example("Sau round quái còn báu vật thì làm gì?",
                           "Đợi hết giao tranh, nhặt từng báu vật và kiểm tra đã biến mất trước khi bắt đầu vòng tiếp."))
    meta = ROOT / "data/meta_items.json"
    if meta.exists():
        from coach.item_advisor import item_vi_info
        for team, stats in json.loads(meta.read_text())["teams"].items():
            for unit, data in stats["builds"].items():
                names = [item_vi_info(it)["vi_name"] for it in data["items"]]
                records.append(example(f"{team} ghép đồ gì cho {unit}?", ", ".join(names)))
    if OBSERVED.exists():
        phases = {"2": "Đầu trận", "3": "Giữa trận", "4": "Cuối trận"}
        for phase, names in json.loads(OBSERVED.read_text()).items():
            for name in names:
                if name not in bis or phase not in phases:
                    continue
                info = bis[name]
                role = "hàng trước" if info["role"] == "front" else "hàng sau"
                for item, recipe in zip(info["items_vi"], info["recipes"]):
                    if recipe and item:
                        records.append(example(
                            f"{phases[phase]} vừa mua {name}, xếp đâu và ghép {item} thế nào?",
                            f"Xếp {name} {role}. Ghép {item} từ {recipe}."))
    records.extend(example(q,a) for q,a in examples())
    if REVIEW.exists():
        for line in REVIEW.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if (not isinstance(rec, dict) or not validate_record(rec)
                        or any(not isinstance(m["content"], str) for m in rec["messages"])
                        or rec["messages"][-1]["role"] != "assistant"):
                    raise ValueError("Invalid reviewed example")
                records.append(rec)
    return {next(m["content"].strip() for m in r["messages"] if m["role"] == "user"): r for r in records}


def publish(phase, **details):
    tmp = RUNS / "status.tmp"
    tmp.write_text(json.dumps(dict(phase=phase, updated=time.time(), **details)))
    os.replace(tmp, RUNS / "status.json")


def parse_val_losses(text: str) -> dict[int, float]:
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text or "")
    losses: dict[int, float] = {}
    for pattern in (
        r"(?m)^[ \t]*(\d+)[ \t]+val[ \t]+([0-9]+(?:\.[0-9]+)?)\b",
        r"(?mi)^[ \t]*Iter[ \t]+(\d+):[ \t]+Val loss[ \t]+([0-9]+(?:\.[0-9]+)?)\b",
    ):
        for step_str, val_str in re.findall(pattern, clean):
            losses[int(step_str)] = float(val_str)
    return losses


def select_best_checkpoint(candidate: Path, val_losses: dict[int, float], tolerance: float = 1.02) -> dict:
    baseline = val_losses.get(1)
    checkpoints = []
    if candidate.exists():
        for path in candidate.glob("*_adapters.safetensors"):
            match = re.fullmatch(r"(\d+)_adapters", path.stem)
            if not match:
                continue
            step = int(match.group(1))
            if step > 1 and step in val_losses:
                checkpoints.append((step, path))
    if not checkpoints:
        return {"accepted": True, "best_iter": None, "val_loss": None, "baseline_val_loss": baseline}
    best_iter, best_path = min(checkpoints, key=lambda item: val_losses[item[0]])
    best_val = val_losses[best_iter]
    if baseline is not None and best_val > baseline * tolerance:
        return {"accepted": False, "best_iter": best_iter, "val_loss": best_val, "baseline_val_loss": baseline}
    target = candidate / "adapters.safetensors"
    tmp = candidate / "adapters.safetensors.tmp"
    shutil.copyfile(best_path, tmp)
    os.replace(tmp, target)
    for path in candidate.glob("*_adapters.safetensors"):
        path.unlink(missing_ok=True)
    return {"accepted": True, "best_iter": best_iter, "val_loss": best_val, "baseline_val_loss": baseline}


def run(iters, minimum):
    rows = dataset()
    keys = {q: hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest() for q, r in rows.items()}
    state = RUNS / "latest.json"
    prev = json.loads(state.read_text()) if state.exists() else {}
    parts = [[], [], []]
    for q in sorted(rows):
        bucket = int(hashlib.sha256(q.encode()).hexdigest(), 16) % 10
        parts[min(bucket, 2)].append(rows[q])
    changed = sum(keys[q] != prev.get("keys", {}).get(q) for q in keys
                  if int(hashlib.sha256(q.encode()).hexdigest(), 16) % 10 >= 2)
    batch = learning_status().get("batch",0)
    due = batch > prev.get("review_batch",0)
    if changed < minimum and not (due and changed > 0):
        publish("waiting", changed=changed, minimum=minimum)
        print(f"{changed}/{minimum} changed training prompts. Waiting for new data.", flush=True)
        return
    folder = RUNS / str(time.time_ns())
    for name, part in zip(("test", "valid", "train"), parts):
        write_jsonl(folder / f"{name}.jsonl", part)
    base = Path(prev.get("adapter", ROOT / "model/lora"))
    candidate = folder / "adapter"
    eval_every = max(1, min(10, iters // 2))
    print(folder, "test/valid/train", list(map(len, parts)), "resume", base, flush=True)
    cmd = [str(ROOT / ".venv/bin/mlx_lm.lora"), "-c", "finetune/lora_config.yaml",
           "--data", str(folder), "--adapter-path", str(candidate),
           "--resume-adapter-file", str(base / "adapters.safetensors"),
           "--iters", str(iters), "--steps-per-eval", str(eval_every),
           "--save-every", str(eval_every), "--val-batches", "-1", "--learning-rate", "1e-5"]
    log = RUNS.parent / "continuous.log"
    log_start = log.stat().st_size if log.exists() else 0
    publish("training", iters=iters, log_start=log_start)
    same_log = False
    try:
        if log.exists():
            same_log = os.fstat(sys.stdout.fileno()).st_ino == log.stat().st_ino
    except OSError:
        same_log = False
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    if same_log:
        subprocess.run(cmd, cwd=ROOT, check=True, env=env)
        with log.open("rb") as stream:
            stream.seek(log_start)
            output_text = stream.read().decode("utf-8", errors="replace")
    else:
        proc = subprocess.run(cmd, cwd=ROOT, check=True, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        output_text = proc.stdout if proc is not None and getattr(proc, "stdout", None) else ""
        if output_text:
            print(output_text, end="" if output_text.endswith("\n") else "\n", flush=True)
    selection = select_best_checkpoint(candidate, parse_val_losses(output_text))
    if not selection["accepted"]:
        rejected_state = {
            "keys": keys,
            "adapter": str(base),
            "review_batch": batch,
            "last_rejected": {
                "best_iter": selection["best_iter"],
                "val_loss": selection["val_loss"],
                "baseline_val_loss": selection["baseline_val_loss"],
                "folder": str(folder),
            },
        }
        for key in ("best_iter", "val_loss", "baseline_val_loss"):
            if key in prev:
                rejected_state[key] = prev[key]
        tmp = folder / "state.json"
        tmp.write_text(json.dumps(rejected_state))
        os.replace(tmp, state)
        print(
            f"Rejected {candidate}: best iter {selection['best_iter']} val_loss={selection['val_loss']} "
            f"> baseline={selection['baseline_val_loss']}. Keeping {base}.",
            flush=True,
        )
        publish(
            "rejected",
            iters=iters,
            best_iter=selection["best_iter"],
            val_loss=selection["val_loss"],
            baseline_val_loss=selection["baseline_val_loss"],
        )
        return
    if not (candidate / "adapters.safetensors").stat().st_size:
        raise RuntimeError("Empty checkpoint")
    tmp = folder / "state.json"
    tmp.write_text(json.dumps({
        "keys": keys,
        "adapter": str(candidate),
        "review_batch": batch,
        "best_iter": selection["best_iter"],
        "val_loss": selection["val_loss"],
        "baseline_val_loss": selection["baseline_val_loss"],
    }))
    os.replace(tmp, state)
    publish(
        "complete",
        iters=iters,
        best_iter=selection["best_iter"],
        val_loss=selection["val_loss"],
        baseline_val_loss=selection["baseline_val_loss"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--watch", action="store_true")
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--minimum", type=int, default=16)
    p.add_argument("--interval", type=int, default=300)
    args = p.parse_args()
    if min(args.minimum, args.iters, args.interval) < 1:
        p.error("positive counts required")
    RUNS.mkdir(exist_ok=True, parents=True)
    with (RUNS / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                publish("checking")
                run(args.iters, args.minimum)
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError):
                publish("error")
                if not args.watch:
                    raise
                traceback.print_exc()
            if not args.watch:
                break
            time.sleep(args.interval)
