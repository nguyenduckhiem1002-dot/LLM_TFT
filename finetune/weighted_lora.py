"""Token-weighted LoRA fine-tuning on MLX (upweights action/carry/items/pick/holder tokens)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_FIELD_WEIGHTS: Dict[str, float] = {
    "action": 3.0,
    "carry": 3.0,
    "items": 3.0,
    "pick": 3.0,
    "holder": 3.0,
}


def _scan_json_value_end(text: str, start: int) -> int:
    """Return exclusive end index of a JSON value starting at `start`."""
    n = len(text)
    i = start
    while i < n and text[i].isspace():
        i += 1
    if i >= n:
        return n
    ch = text[i]
    if ch == '"':
        i += 1
        while i < n:
            if text[i] == "\\":
                i += 2
                continue
            if text[i] == '"':
                return i + 1
            i += 1
        return n
    if ch in "{[":
        stack = [ch]
        i += 1
        in_str = False
        while i < n and stack:
            c = text[i]
            if in_str:
                if c == "\\":
                    i += 2
                    continue
                if c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c in "{[":
                    stack.append(c)
                elif c in "}]":
                    stack.pop()
            i += 1
        return i
    while i < n and text[i] not in ",}\n\r":
        i += 1
    return i


def field_weight_spans(
    assistant_text: str,
    weights: Optional[Dict[str, float]] = None,
    think_weight: float = 0.5,
) -> List[Tuple[int, int, float]]:
    """Return character spans (start, end, weight) in `assistant_text`."""
    w_map = DEFAULT_FIELD_WEIGHTS if weights is None else weights
    spans: List[Tuple[int, int, float]] = []

    m_think = re.search(r"<think>.*?</think>", assistant_text, flags=re.DOTALL)
    json_offset = 0
    if m_think:
        spans.append((m_think.start(), m_think.end(), float(think_weight)))
        json_offset = m_think.end()

    tail = assistant_text[json_offset:]
    for key, w in w_map.items():
        pattern = re.compile(rf'"{re.escape(key)}"\s*:')
        for m in pattern.finditer(tail):
            val_start = m.end()
            while val_start < len(tail) and tail[val_start].isspace():
                val_start += 1
            val_end = _scan_json_value_end(tail, val_start)
            if val_end > val_start:
                spans.append((json_offset + val_start, json_offset + val_end, float(w)))

    return spans


def token_weights(
    offsets: List[Tuple[int, int]],
    spans: List[Tuple[int, int, float]],
    n_tokens: int,
    prompt_len: int,
) -> List[float]:
    """Map character-level weight spans onto token indices >= `prompt_len`."""
    weights = [1.0] * n_tokens
    if not spans or not offsets:
        return weights

    limit = min(n_tokens, len(offsets))
    for idx in range(max(0, prompt_len), limit):
        a, b = offsets[idx]
        if b <= a:
            continue
        matched = [w for s, e, w in spans if b > s and a < e]
        if not matched:
            continue
        high = [w for w in matched if w > 1.0]
        if high:
            weights[idx] = max(high)
        else:
            weights[idx] = min(matched)
    return weights


def _build_weighted_records(
    rows: List[Dict[str, Any]],
    tokenizer: Any,
    field_weights: Dict[str, float],
    think_weight: float,
) -> Tuple[List[Tuple[List[int], int, List[float]]], int]:
    samples: List[Tuple[List[int], int, List[float]]] = []
    fallbacks = 0
    for rec in rows:
        msgs = rec["messages"]
        full_text = tokenizer.apply_chat_template(msgs, tokenize=False)
        prompt_text = tokenizer.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=False)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        try:
            enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=False)
            ids = list(enc["input_ids"])
            offsets = [tuple(x) for x in enc["offset_mapping"]]
        except Exception:
            ids = list(tokenizer.encode(full_text, add_special_tokens=False))
            offsets = []

        assistant_text = str(msgs[-1]["content"])
        if offsets and len(offsets) == len(ids) and len(full_text) >= len(prompt_text):
            assistant_offset = full_text.find(assistant_text, max(0, len(prompt_text) - 8))
            if assistant_offset < 0:
                assistant_offset = len(prompt_text)
            raw_spans = field_weight_spans(assistant_text, weights=field_weights, think_weight=think_weight)
            shifted_spans = [(s + assistant_offset, e + assistant_offset, w) for s, e, w in raw_spans]
            w_list = token_weights(offsets, shifted_spans, len(ids), len(prompt_ids))
        else:
            w_list = [1.0] * len(ids)
            fallbacks += 1
        samples.append((ids, len(prompt_ids), w_list))
    return samples, fallbacks


def train_weighted(args: argparse.Namespace) -> None:
    """Run token-weighted LoRA SFT using mlx_lm.tuner.trainer."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_lm.tuner.trainer import TrainingArgs, train as mlx_train
    from mlx_lm.tuner.utils import linear_to_lora_layers, load_adapters
    from mlx_lm.utils import load as mlx_load
    import numpy as np
    import yaml

    cfg: Dict[str, Any] = {}
    if args.config and Path(args.config).is_file():
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}

    model_name = cfg.get("model", "Qwen/Qwen3-0.6B")
    model, tokenizer = mlx_load(model_name)
    model.freeze()
    lora_params = cfg.get("lora_parameters", {"rank": 8, "dropout": 0.05, "scale": 20.0})
    linear_to_lora_layers(model, int(cfg.get("num_layers", 16)), lora_params)
    if args.resume_adapter_file and Path(args.resume_adapter_file).is_file():
        load_adapters(model, str(Path(args.resume_adapter_file).parent))

    data_dir = Path(args.data)
    train_rows = [json.loads(l) for l in (data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    valid_rows = [json.loads(l) for l in (data_dir / "valid.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    train_samples, fb_train = _build_weighted_records(train_rows, tokenizer, DEFAULT_FIELD_WEIGHTS, 0.5)
    valid_samples, fb_val = _build_weighted_records(valid_rows, tokenizer, DEFAULT_FIELD_WEIGHTS, 0.5)
    if fb_train or fb_val:
        print(f"Weighted LoRA offset fallback count: train={fb_train}, valid={fb_val}", flush=True)

    max_seq = int(cfg.get("max_seq_length", 768))

    class _WeightedDataset:
        def __init__(self, items: List[Tuple[List[int], int, List[float]]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def itemlen(self, idx: int) -> int:
            return len(self.items[idx][0])

        def __getitem__(self, idx: int) -> Tuple[List[int], int, List[float]]:
            return self.items[idx]

    def iterate_weighted_batches(dataset: _WeightedDataset, batch_size: int, max_seq_length: int, loop: bool = False, seed: Optional[int] = None, comm_group=None):
        del comm_group
        rng = np.random.default_rng(seed or 0)
        indices = list(range(len(dataset)))
        while True:
            rng.shuffle(indices)
            for start in range(0, len(indices) - batch_size + 1, batch_size):
                batch_idx = indices[start : start + batch_size]
                seqs = [dataset[i] for i in batch_idx]
                max_len = min(max_seq_length, max(len(s[0]) for s in seqs))
                arr = np.zeros((batch_size, max_len), dtype=np.int32)
                warr = np.ones((batch_size, max_len - 1), dtype=np.float32)
                lengths = np.zeros((batch_size, 2), dtype=np.int32)
                for r_idx, (ids, offset, ws) in enumerate(seqs):
                    trunc = ids[:max_len]
                    w_trunc = ws[:max_len]
                    arr[r_idx, : len(trunc)] = trunc
                    if len(w_trunc) > 1:
                        warr[r_idx, : len(w_trunc) - 1] = w_trunc[1:]
                    lengths[r_idx, 0] = min(offset, len(trunc) - 1)
                    lengths[r_idx, 1] = len(trunc) - 1
                yield mx.array(arr), mx.array(lengths), mx.array(warr)
            if not loop:
                break

    def weighted_loss(mdl, batch, lengths, wbatch):
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        logits = mdl(inputs)
        steps = mx.arange(1, targets.shape[1] + 1)
        mask = mx.logical_and(steps >= lengths[:, 0:1], steps <= lengths[:, 1:])
        ce = nn.losses.cross_entropy(logits, targets) * mask * wbatch
        denom = (mask * wbatch).sum()
        ntoks = mask.sum()
        loss_val = ce.astype(mx.float32).sum() / mx.maximum(denom, mx.array(1.0, dtype=mx.float32))
        return loss_val, ntoks

    adapter_dir = Path(args.adapter_path)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cfg_out = dict(cfg, model=model_name, adapter_path=str(adapter_dir), lora_parameters=lora_params)
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

    t_args = TrainingArgs(
        batch_size=int(cfg.get("batch_size", 4)),
        iters=int(args.iters),
        val_batches=int(args.val_batches),
        steps_per_report=int(cfg.get("steps_per_report", 10)),
        steps_per_eval=int(args.steps_per_eval),
        steps_per_save=int(args.save_every),
        max_seq_length=max_seq,
        adapter_file=str(adapter_dir / "adapters.safetensors"),
        grad_checkpoint=bool(cfg.get("grad_checkpoint", False)),
        grad_accumulation_steps=int(cfg.get("grad_accumulation_steps", 2)),
    )
    opt = optim.AdamW(learning_rate=float(args.learning_rate))
    mlx_train(
        model=model,
        optimizer=opt,
        train_dataset=_WeightedDataset(train_samples),
        val_dataset=_WeightedDataset(valid_samples),
        args=t_args,
        loss=weighted_loss,
        iterate_batches=iterate_weighted_batches,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Token-weighted MLX LoRA SFT")
    p.add_argument("-c", "--config", default="finetune/lora_config.yaml")
    p.add_argument("--data", required=True)
    p.add_argument("--adapter-path", required=True)
    p.add_argument("--resume-adapter-file", default=None)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--steps-per-eval", type=int, default=10)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--val-batches", type=int, default=-1)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    args = p.parse_args()
    train_weighted(args)


if __name__ == "__main__":
    main()
