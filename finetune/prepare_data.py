"""Prepare and validate MLX LoRA chat JSONL datasets for TFT-Qwen3-0.6B."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List

SYSTEM_DECISION = (
    "Bạn là huấn luyện viên TFT Set 19 cấp Thách Đấu, điều khiển tool tự chơi. "
    "Đọc trạng thái và chỉ trả lời đúng một object JSON theo yêu cầu."
)
SYSTEM_KNOWLEDGE = "Bạn là chuyên gia TFT Set 19. Trả lời ngắn gọn, chính xác bằng tiếng Việt."


def build_sample_records() -> List[Dict[str, Any]]:
    """Built-in starter examples matching the repo's exact prompt & <think>+JSON format."""
    return [
        {
            "messages": [
                {"role": "system", "content": SYSTEM_DECISION},
                {
                    "role": "user",
                    "content": (
                        'Kế hoạch vòng chuẩn bị: tiết kiệm/lên cấp/roll, mua tướng nào trong shop, bán tướng nào ở hàng chờ, '
                        'tướng nào vào sân (in), tướng nào ra hàng chờ (out), ai là carry, ghép đồ gì cho ai (items), ai đứng hàng trước (front). '
                        'Nghĩ ngắn rồi trả JSON {"action": "save|level|roll", "buy": [], "sell": [], "in": [], "out": [], "carry": "", "items": {}, "front": []}.\n'
                        "Vòng 4-3. Level 7 (XP 38/60), vàng 44, máu 57, ra sân tối đa 7. Chuỗi: thắng 3. Mốc top 4: level 7.3, máu 56.\n"
                        "Đội meta: Renegade Qiyana (Ekko, Evelynn, Gragas, Graves, K'Sante, Kennen, Qiyana).\n"
                        "Trên sàn: Ekko 2★ [Evenshroud, Spirit Visage], Neeko 1★, Evelynn 3★, Gragas 3★, Ezreal 3★ [Red Buff], Viego 1★.\n"
                        "Hàng chờ: K'Sante 2★, Qiyana 2★ [Edge of Night, Hand Of Justice], Swain 1★, Kennen 1★, Yone 1★.\n"
                        "Đồ chờ: Tear Of The Goddess, Recurve Bow, Giant's Belt, B.F. Sword.\n"
                        "Shop: Braum 3v, Bard 3v, Renekton 2v, Seraphine 2v, Neeko 1v.\n"
                        "Tộc/hệ: K/DA 3, Encore 2, Juggernaut 2, Prodigy 2, Choreographer 1, Heartsteel 1, Pentakill 1, Renegade 1."
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\nMáu 57 ổn so với mốc 56, level 7 đúng nhịp, 44 vàng → save. Theo Renegade Qiyana, carry Ekko.\n</think>\n\n"
                        '{"action": "save", "buy": ["Neeko"], "sell": ["Swain", "Yone"], "in": ["K\'Sante", "Qiyana"], "out": ["Viego"], '
                        '"carry": "Ekko", "items": {"Ekko": ["Evenshroud", "Spirit Visage", "Gargoyle Stoneplate"], '
                        '"Evelynn": ["Nashor\'s Tooth", "Rabadon\'s Deathcap", "Hand Of Justice"]}, '
                        '"front": ["Evelynn", "Ekko", "Qiyana", "K\'Sante", "Gragas"]}'
                    ),
                },
            ]
        },
        {
            "messages": [
                {"role": "system", "content": SYSTEM_DECISION},
                {
                    "role": "user",
                    "content": (
                        "Vòng 4-6. Level 8 (XP 6/68), vàng 2, máu 28. Chuỗi: thua 1. Mốc người về top 4 ở vòng này: level 7.7, máu 46.\n"
                        "Đội: chưa rõ, carry chính chưa rõ.\n"
                        "Tộc/hệ: Manager 2, Arcanist 1, Bodyguard 1, Classical 1, Heartsteel 1.\n"
                        "Shop: Syndra, Ziggs, Leona, Yuumi, Draven.\n"
                        'Chọn cho vòng chuẩn bị này: save (giữ vàng lấy lãi), level (mua XP), roll (đổi shop tìm tướng). Nghĩ ngắn rồi trả JSON: {"action": "save|level|roll"}'
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\nMáu 28 thấp hơn mốc top 4 (46). Level 8 đúng nhịp. Vàng 2, máu nguy hiểm → roll.\n</think>\n\n"
                        '{"action": "roll"}'
                    ),
                },
            ]
        },
        {
            "messages": [
                {"role": "system", "content": SYSTEM_DECISION},
                {
                    "role": "user",
                    "content": (
                        "Vòng 3-2. Đội hình đang theo: Pentakill Kayle Olaf (Gnar, Karthus, Kayle, Locke, Mordekaiser, Olaf).\n"
                        "Lõi được chọn:\n"
                        "1) Rolling For Days [MetaTFT: chung S]: Gain 10 free Shop rerolls.\n"
                        "2) Recombobulator [MetaTFT: chung B]: Champions on your board permanently transform into random champions 1 cost tier higher.\n"
                        "3) Cognitive Tax [MetaTFT: chung B]: Gain 8 gold and 1 XP.\n"
                        'Chọn 1 lõi. Nghĩ ngắn rồi trả JSON: {"pick": 1|2|3}'
                    ),
                },
                {
                    "role": "assistant",
                    "content": '<think>\nRolling For Days tier S hỗ trợ reroll Kayle/Olaf rất mạnh.\n</think>\n\n{"pick": 1}',
                },
            ]
        },
    ]


def validate_record(rec: Dict[str, Any]) -> bool:
    msgs = rec.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False
    if not all(isinstance(m, dict) and "role" in m and "content" in m for m in msgs):
        return False
    roles = {m["role"] for m in msgs}
    return "user" in roles and "assistant" in roles and all(str(m["content"]).strip() for m in msgs)


def training_record(rec):
    """Normalize a reviewed chat record and reject unsupported legacy decisions."""
    from finetune.metrics import strict_object, valid_shape
    if not isinstance(rec,dict) or not validate_record(rec):
        raise ValueError("Invalid training record")
    messages = rec["messages"]
    if (messages[-1]["role"] != "assistant" or
            not all(isinstance(m["content"],str) for m in messages)):
        raise ValueError("Invalid chat roles or content")
    if "object JSON" in messages[0]["content"] or _user_content(rec).startswith("Kế hoạch vòng chuẩn bị:"):
        obj = strict_object(messages[-1]["content"])
        schemas = [dict(action="save"),dict(pick=1),dict(holder=""),
                   dict(action="save",buy=[],sell=[],**{"in":[]},out=[],carry="",items={},front=[])]
        if not any(valid_shape(obj,schema) for schema in schemas):
            raise ValueError("Unreviewed or invalid decision schema. Use finetune.legacy_review for old logs.")
    return dict(rec,messages=[dict(m,content=m["content"].replace("Trên sân:", "Trên sàn:"))
                              if m["role"]=="user" else m for m in messages])


def _user_content(rec: Dict[str, Any]) -> str:
    return next((str(m["content"]) for m in rec["messages"] if m["role"] == "user"), "")


ACTIONS = ("save", "level", "roll")


def action_label(record):
    """Return (task, action) for economy and round-plan rows, else None."""
    from finetune.metrics import strict_object
    obj = strict_object(str(record["messages"][-1]["content"]))
    if not obj or obj.get("action") not in ACTIONS:
        return None
    return ("plan" if "front" in obj else "action"), obj["action"]


def coverage_gaps(records, **parts):
    """List economy actions absent from each part, if records contain economy rows at all."""
    economy = lambda rows: {label[1] for r in rows if (label := action_label(r)) and label[0] == "action"}
    if not economy(records):
        return []
    return [f"{name} thiếu {action}" for name, rows in parts.items()
            for action in ACTIONS if action not in economy(rows)]


def require_action_coverage(train, valid, test):
    gaps = coverage_gaps([*train, *valid, *test], train=train, valid=valid, test=test)
    if gaps:
        raise ValueError("Dataset split lost an economy action: " + ", ".join(gaps))


def trainable(records):
    """Drop plans whose moves are unlabelled; they would teach the model to answer with empty lists."""
    return [r for r in records if not r.get("partial_plan")]


def training_iters(rows, epochs, batch_size, accumulation=1):
    """mlx-lm counts one micro-batch per iteration. End on an optimizer update."""
    return max(1, math.ceil(rows * epochs / batch_size / accumulation)) * accumulation


def describe_steps(rows, iters, batch_size, accumulation=1):
    return (f"{rows} rows, {iters} iters x {batch_size} = {iters * batch_size / max(1, rows):.2f} epochs, "
            f"{iters // accumulation} optimizer updates")


def dedupe_and_split(
    records: List[Dict[str, Any]], seed: int = 0
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Dedupe by prompt, then split whole groups so every held-out part covers each action."""
    seen = set()
    unique: List[Dict[str, Any]] = []
    for rec in records:
        key = hashlib.sha1(prompt_key(rec).encode("utf-8")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        unique.append(rec)
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in unique:
        groups.setdefault(split_group_key(row), []).append(row)
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    n = len(keys)
    if n < 3:
        raise ValueError("Need at least three distinct game/prompt groups")
    n_test = max(1, int(n * 0.1))
    n_val = max(1, int(n * 0.1))
    labels = {k: {label for r in groups[k] if (label := action_label(r))} for k in keys}
    spread = Counter(label for found in labels.values() for label in found)

    def take(size):
        need = {label for label, count in spread.items() if count >= 3}
        chosen = []
        for key in reversed(keys):
            if labels[key] & need:
                chosen.append(key)
                need -= labels[key]
        chosen += [k for k in reversed(keys) if k not in chosen][:max(0, size - len(chosen))]
        for key in chosen:
            keys.remove(key)
        return chosen

    test_keys = take(n_test)
    valid_keys = take(n_val)
    buckets = (keys, valid_keys, test_keys)
    return (
        [row for key in buckets[0] for row in groups[key]],
        [row for key in buckets[1] for row in groups[key]],
        [row for key in buckets[2] for row in groups[key]],
    )


def prompt_key(record):
    return _user_content(record).strip().replace("Trên sân:", "Trên sàn:")


def split_group_key(record):
    """Keep different decisions from a single observed game in the same split."""
    game_id = record.get("game_id") or record.get("match_id") or record.get("group_id")
    if game_id is not None:
        return f"game:{record.get('patch', '')}:{game_id}"
    return f"prompt:{prompt_key(record)}"


def fixed_split(records, directory, initialize=dedupe_and_split):
    """Pin full labels as well as prompts. Existing test/valid files are adopted once."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / (name + ".jsonl") for name in ("valid", "test")]
    manifest = directory / "holdout.sha256"
    if not manifest.exists() and not any(path.exists() for path in paths):
        _, valid, test = initialize(records)
        for path, rows in zip(paths, (valid, test)):
            write_jsonl(path, rows)
    if not all(path.is_file() for path in paths):
        raise ValueError("Incomplete holdout")
    digest = " ".join(hashlib.sha256(path.read_bytes()).hexdigest() for path in paths)
    if manifest.exists() and manifest.read_text() != digest:
        raise ValueError("Holdout changed")
    pinned = [[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] for path in paths]
    if coverage_gaps(records, valid=pinned[0], test=pinned[1]):
        _, valid, test = initialize(records)
        if not coverage_gaps(records, valid=valid, test=test):
            archive = directory / f"superseded-{digest[:12]}"
            archive.mkdir()
            for path in (*paths, manifest):
                if path.exists():
                    os.replace(path, archive / path.name)
            print(f"Holdout thiếu lớp action, đã lập bộ mới. Bộ cũ: {archive}. "
                  "Điểm trên hai bộ không so sánh được với nhau.", flush=True)
            for path, rows in zip(paths, (valid, test)):
                write_jsonl(path, rows)
            digest = " ".join(hashlib.sha256(path.read_bytes()).hexdigest() for path in paths)
    seen = set()
    reserved_groups = set()
    parts = []
    for path in paths:
        part_groups = set()
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if not rows:
            raise ValueError("Empty holdout")
        for row in rows:
            if not validate_record(row) or prompt_key(row) in seen:
                raise ValueError("Invalid or overlapping holdout")
            seen.add(prompt_key(row))
            group = split_group_key(row)
            if group in reserved_groups:
                raise ValueError("Overlapping holdout game/prompt group")
            part_groups.add(group)
        reserved_groups.update(part_groups)
        parts.append(rows)
    train = {}
    for row in records:
        key = prompt_key(row)
        if key not in seen and split_group_key(row) not in reserved_groups:
            train[key] = row
    if not train:
        raise ValueError("Empty training split")
    if not manifest.exists():
        manifest.write_text(digest)
    return list(train.values()), *parts


def write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Prepare MLX LoRA JSONL dataset.")
    parser.add_argument("--input", type=Path, default=None, help="Optional reviewed JSONL file to merge in.")
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Explicitly reviewed decision log only.",
    )
    parser.add_argument("--no-builtin", action="store_true", help="Exclude the built-in starter examples.")
    parser.add_argument("--no-balance", action="store_true", help="Disable class-balanced oversampling on train.")
    parser.add_argument("--out-dir", type=Path, default=root / "data" / "finetune")
    args = parser.parse_args()

    raw_records: List[Dict[str, Any]] = []
    if not args.no_builtin:
        from finetune.replay import exercises
        raw_records.extend(exercises(json.loads((root/"data/champion_bis.json").read_text()),
                                     json.loads((root/"data/meta_comps.json").read_text())))
    meta_path = args.out_dir / "metatft.jsonl"
    early_path = args.out_dir / "early_slam.jsonl"
    hard_path = args.out_dir / "hard_cases.jsonl"
    hard_keys = set()
    if hard_path.exists():
        for ln in hard_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    hard_keys.add(prompt_key(json.loads(ln)))
                except Exception:
                    pass
    log_count = 0
    for path in (args.log, args.input, meta_path if meta_path.exists() else None, early_path if early_path.exists() else None):
        if not path or not path.exists():
            continue
        if path.resolve() in ((root/".runtime/finetune_log.jsonl").resolve(),
                              (root/".runtime/legacy-review/source.jsonl").resolve()):
            parser.error("Raw logs cannot be used for training. Run finetune.legacy_review.")
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if validate_record(rec):
                norm_rec = training_record(rec)
                if prompt_key(norm_rec) not in hard_keys:
                    raw_records.append(norm_rec)
                if path == args.log:
                    log_count += 1

    records = [r for r in raw_records if validate_record(r)]
    train_recs, val_recs, test_recs = fixed_split(records, args.out_dir)
    train_recs = trainable(train_recs)
    require_action_coverage(train_recs, val_recs, test_recs)
    if not args.no_balance:
        from finetune.balance import balance
        train_recs = balance(train_recs)

    write_jsonl(args.out_dir / "train.jsonl", train_recs)
    print(
        f"Wrote train={len(train_recs)}, valid={len(val_recs)}, test={len(test_recs)} "
        f"to {args.out_dir} (live log samples: {log_count})"
    )


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
