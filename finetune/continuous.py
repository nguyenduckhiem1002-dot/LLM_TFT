"""Train isolated MLX candidates from local strategy data and reviewed corrections."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback
import time

from coach.round_learning import examples, status as learning_status
from finetune.prepare_data import (SYSTEM_DECISION, SYSTEM_KNOWLEDGE, training_record,
                                   write_jsonl, fixed_split, prompt_key, dedupe_and_split, action_label,
                                   describe_steps, require_action_coverage, trainable, training_iters)
from finetune.eval_gate import action_shortage, gate
from finetune.replay import exercises, corrections
from finetune.score import answer
from finetune.legacy_review import approved_pool, state_key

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
    records.extend(exercises(bis, json.loads((ROOT / "data/meta_comps.json").read_text())))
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
    records.extend(corrections(ROOT/".runtime"/"round_learning"))
    early_slam = ROOT / "data/finetune/early_slam.jsonl"
    if early_slam.exists():
        for line in early_slam.read_text().splitlines():
            if line.strip():
                records.append(training_record(json.loads(line)))
    if REVIEW.exists():
        for line in REVIEW.read_text().splitlines():
            if line.strip():
                records.append(training_record(json.loads(line)))
    hard_path = ROOT / "data/finetune/hard_cases.jsonl"
    hard_keys = set()
    if hard_path.exists():
        for line in hard_path.read_text().splitlines():
            if line.strip():
                try:
                    hard_keys.add(prompt_key(json.loads(line)))
                except Exception:
                    pass
    return {prompt_key(r): r for r in records if prompt_key(r) not in hard_keys}


def publish(phase, **details):
    tmp = RUNS / "status.tmp"
    tmp.write_text(json.dumps(dict(phase=phase, updated=time.time(), **details)))
    os.replace(tmp, RUNS / "status.json")


def parse_val_losses(text: str) -> dict[int, float]:
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text or "")
    losses: dict[int, float] = {}
    for pattern in (
        r"(?m)^[ \t]*(\d+)[ \t]+val[ \t]+([0-9]+(?:\.[0-9]+)?)(?=\s|,|$)",
        r"(?mi)^[ \t]*Iter[ \t]+(\d+):[ \t]+Val loss[ \t]+([0-9]+(?:\.[0-9]+)?)(?=\s|,|$)",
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
            if (step > 1 and step in val_losses and path.stat().st_size
                    and math.isfinite(val_losses[step]) and val_losses[step]>0):
                checkpoints.append((step, path))
    if not checkpoints or not baseline or not math.isfinite(baseline) or baseline<0:
        return {"accepted": False, "best_iter": None, "val_loss": None, "baseline_val_loss": baseline}
    best_iter, best_path = min(checkpoints, key=lambda item: val_losses[item[0]])
    best_val = val_losses[best_iter]
    if best_val > baseline * tolerance:
        return {"accepted": False, "best_iter": best_iter, "val_loss": best_val, "baseline_val_loss": baseline}
    target = candidate / "adapters.safetensors"
    tmp = candidate / "adapters.safetensors.tmp"
    shutil.copyfile(best_path, tmp)
    os.replace(tmp, target)
    for path in candidate.glob("*_adapters.safetensors"):
        path.unlink(missing_ok=True)
    return {"accepted": True, "best_iter": best_iter, "val_loss": best_val, "baseline_val_loss": baseline}


def initial_split(records):
    # Keep the old hash partitions for QA, so previous training prompts stay out.
    groups = {}
    parts = [[], [], []]
    for row in records:
        if row["messages"][0]["content"] == SYSTEM_DECISION:
            schema = tuple(sorted(answer(row["messages"][-1]["content"])))
            groups.setdefault(schema, []).append(row)
        else:
            bucket = int(hashlib.sha256(prompt_key(row).encode()).hexdigest(),16)%10
            parts[2-bucket if bucket<2 else 0].append(row)
    for group in groups.values():
        for part, rows in zip(parts, dedupe_and_split(group)):
            part.extend(rows)
    return parts


def score(folder, adapter):
    proc = subprocess.run([sys.executable,"-m","finetune.score",str(folder),str(adapter)],
                          cwd=ROOT, check=True, text=True, stdout=subprocess.PIPE,
                          env=dict(os.environ,HF_HUB_OFFLINE="1"),timeout=600)
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    decision_count = sum(json.loads(line)["messages"][0]["content"] == SYSTEM_DECISION
                         for line in (folder/"test.jsonl").read_text().splitlines())
    if decision_count < 4 or len(report["checks"]) != decision_count:
        raise ValueError("Incomplete decision scores")
    return report


def mix_legacy(train, reserved, pool, batch):
    """Add only reviewed economy records within a 30% total decision budget."""
    decisions = sum(r["messages"][0]["content"] == SYSTEM_DECISION for r in train)
    capacity = (len(train)-decisions)*3//7 - decisions
    if capacity <= 0:
        return train
    used = {prompt_key(r) for r in train + reserved}
    states = {state_key(q) for q in used} - {None}
    eligible = {prompt_key(r):r for r in pool if prompt_key(r) not in used
                and state_key(prompt_key(r)) not in states}
    order = sorted(eligible,key=lambda q:hashlib.sha256(q.encode()).digest())
    if not order:
        return train
    offset = batch*capacity % len(order)
    return train + [eligible[k] for k in (order[offset:]+order[:offset])[:capacity]]


def run(iters, minimum, watch=False, trial_questions=None, trial_repeats=1, extra_holders=0, mode="sft", epochs=1.0):
    """Train and score one candidate. `iters` overrides the count derived from `epochs`."""
    state = RUNS / "latest.json"
    prev = json.loads(state.read_text()) if state.exists() else {}
    batch = learning_status().get("batch",0)
    due = batch > prev.get("review_batch",0)
    if watch and not due:
        publish("waiting", review_batch=batch, next_review=(batch+1)*25)
        return
    rows = dataset()
    train, valid, test = fixed_split([rows[k] for k in sorted(rows)], RUNS/"holdout", initial_split)
    train = trainable(train)
    require_action_coverage(train, valid, test)
    short = action_shortage(label[1] for r in test if (label := action_label(r)))
    if watch and short:
        # The gate could not accept any candidate, so do not spend GPU time during games.
        publish("insufficient_data", test_actions=short, review_batch=batch)
        return
    train = mix_legacy(train,valid+test,approved_pool(),max(0,batch-1))
    if trial_questions is not None:
        if watch or RUNS.resolve().parent != (ROOT/".runtime/formation-trials").resolve():
            raise ValueError("Trials require a separate directory")
        from finetune.formation_trial import select
        train = select(train,trial_questions,repeats=trial_repeats,extra_holders=extra_holders)
    parts = [test,valid,train]
    keys = {prompt_key(r): hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest() for r in train}
    from finetune.balance import balance
    train_balanced = balance(train)
    parts = [test, valid, train_balanced]
    changed = sum(v != prev.get("keys", {}).get(q) for q,v in keys.items())
    if mode == "sft" and (not changed or (changed < minimum and not due)):
        publish("waiting", changed=changed, minimum=minimum)
        return
    folder = RUNS / str(time.time_ns())
    for name, part in zip(("test", "valid", "train"), parts):
        write_jsonl(folder / f"{name}.jsonl", part)
    # Keep observed behavior and teacher notes out of all three MLX splits.
    session_id = os.environ.get("TFT_LIVE_SINCE", "")
    if watch and session_id.isdigit():
        from finetune.round_cases import cases
        runtime = ROOT / ".runtime"
        try:
            audit = list(cases(runtime / f"session-{session_id}", runtime / "round_learning/live"))
            write_jsonl(folder / "review_only" / "rounds.jsonl", audit)
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            print("Round audit unavailable:", exc, flush=True)
    base = Path(prev.get("adapter", ROOT / "model/lora"))
    candidate = folder / "adapter"
    print(folder, "test/valid/train", list(map(len, parts)), "resume", base, flush=True)
    if mode == "dpo":
        dpo_dir = ROOT / "data/finetune/dpo"
        dpo_train = dpo_dir / "train.jsonl"
        n_dpo = sum(1 for ln in dpo_train.read_text().splitlines() if ln.strip()) if dpo_train.is_file() else 0
        if n_dpo < 64:
            publish("waiting", dpo_pairs=n_dpo, minimum=64)
            return
        n_rows, size = n_dpo, (1, 1)
    else:
        import yaml
        cfg = yaml.safe_load((ROOT / "finetune/lora_config.yaml").read_text(encoding="utf-8"))
        n_rows, size = len(train_balanced), (cfg["batch_size"], cfg.get("grad_accumulation_steps", 1))
    iters = iters or training_iters(n_rows, epochs, *size)
    eval_every = max(1, iters // 4)
    print(describe_steps(n_rows, iters, *size), flush=True)
    if mode == "dpo":
        cmd = [sys.executable, "-m", "finetune.dpo_mlx", "-c", "finetune/lora_config.yaml",
               "--data", str(dpo_dir), "--adapter-path", str(candidate),
               "--resume-adapter-file", str(base / "adapters.safetensors"),
               "--iters", str(iters), "--steps-per-eval", str(eval_every),
               "--save-every", str(eval_every)]
    elif os.getenv("TFT_WEIGHTED_LOSS") == "1":
        cmd = [sys.executable, "-m", "finetune.weighted_lora", "-c", "finetune/lora_config.yaml",
               "--data", str(folder), "--adapter-path", str(candidate),
               "--resume-adapter-file", str(base / "adapters.safetensors"),
               "--iters", str(iters), "--steps-per-eval", str(eval_every),
               "--save-every", str(eval_every), "--val-batches", "-1", "--learning-rate", "1e-5"]
    else:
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
    scores = {}
    if selection["accepted"]:
        publish("scoring", test=len(test), iters=iters)
        try:
            scores["baseline"] = score(folder, base)
            scores["candidate"] = score(folder, candidate)
            selection["accepted"], scores["reasons"] = gate(scores["baseline"], scores["candidate"])
        except (OSError, ValueError, TypeError, IndexError, KeyError, subprocess.SubprocessError) as exc:
            scores["error"] = type(exc).__name__
            selection["accepted"] = False
        (folder/"scores.json").write_text(json.dumps(scores))
    if not selection["accepted"]:
        rejected_state = {
            "keys": keys,
            "adapter": str(base),
            "review_batch": batch,
            "last_rejected": {
                "scores": scores,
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
            f"baseline={selection['baseline_val_loss']} scores={scores}. Keeping {base}.",
            flush=True,
        )
        publish(
            "rejected",
            iters=iters,
            reasons=scores.get("reasons", []),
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
        "scores": scores,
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
    p.add_argument("--epochs", type=float, default=1.0, help="Passes over the training rows")
    p.add_argument("--iters", type=int, default=None, help="Exact micro-batch count, overrides --epochs")
    p.add_argument("--minimum", type=int, default=16)
    p.add_argument("--interval", type=int, default=300)
    p.add_argument("--mode", choices=("sft", "dpo", "both"), default="sft")
    args = p.parse_args()
    if min(args.minimum, args.interval, 1 if args.iters is None else args.iters) < 1 or args.epochs <= 0:
        p.error("positive counts required")
    RUNS.mkdir(exist_ok=True, parents=True)
    with (RUNS / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                publish("checking")
                if args.mode == "both":
                    run(args.iters, args.minimum, watch=args.watch, mode="sft", epochs=args.epochs)
                    run(args.iters, args.minimum, watch=args.watch, mode="dpo", epochs=args.epochs)
                else:
                    run(args.iters, args.minimum, watch=args.watch, mode=args.mode, epochs=args.epochs)
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError):
                publish("error")
                if not args.watch:
                    raise
                traceback.print_exc()
            if not args.watch:
                break
            time.sleep(args.interval)
