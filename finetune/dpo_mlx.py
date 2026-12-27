"""Direct Preference Optimization (DPO) on MLX LoRA with pure-NumPy math core."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def dpo_loss_np(
    pi_c: float,
    pi_r: float,
    ref_c: float,
    ref_r: float,
    nll_c: float,
    beta: float = 0.1,
    sft_weight: float = 0.2,
) -> Tuple[float, float, float]:
    """Pure-NumPy DPO + SFT regularization loss. Returns (loss, margin, accuracy)."""
    margin = float(beta) * ((float(pi_c) - float(ref_c)) - (float(pi_r) - float(ref_r)))
    # Numerically stable -log(sigmoid(margin)) = softplus(-margin)
    if margin >= 0:
        dpo_term = math.log1p(math.exp(-margin))
    else:
        dpo_term = -margin + math.log1p(math.exp(margin))
    loss = dpo_term + float(sft_weight) * float(nll_c)
    acc = 1.0 if margin > 0.0 else 0.0
    return float(loss), float(margin), acc


def _sequence_logp_mlx(model: Any, tokens_mx: Any, prompt_len: int) -> Tuple[Any, Any]:
    import mlx.core as mx
    import mlx.nn as nn

    inputs = tokens_mx[:, :-1]
    targets = tokens_mx[:, 1:]
    logits = model(inputs)
    steps = mx.arange(1, targets.shape[1] + 1)
    mask = steps >= prompt_len
    nll = nn.losses.cross_entropy(logits, targets) * mask
    logp_sum = -nll.astype(mx.float32).sum()
    n_toks = mx.maximum(mask.sum().astype(mx.float32), mx.array(1.0, dtype=mx.float32))
    mean_nll = nll.astype(mx.float32).sum() / n_toks
    return logp_sum, mean_nll


def train_dpo(args: argparse.Namespace) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.utils import load as mlx_load
    from mlx.utils import tree_flatten
    import yaml

    cfg: Dict[str, Any] = {}
    if args.config and Path(args.config).is_file():
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}

    model_name = cfg.get("model", "Qwen/Qwen3-0.6B")
    lora_params = dict(cfg.get("lora_parameters", {"rank": 8, "dropout": 0.05, "scale": 20.0}))
    if args.rank:
        lora_params["rank"] = int(args.rank)

    ref_model, tokenizer = mlx_load(model_name)
    ref_model.freeze()
    if args.resume_adapter_file and Path(args.resume_adapter_file).is_file():
        linear_to_lora_layers(ref_model, int(cfg.get("num_layers", 16)), lora_params)
        ref_model.load_weights(str(args.resume_adapter_file), strict=False)

    # New LoRA layers start in training mode; dropout would add noise to the reference.
    ref_model.eval()

    model, _ = mlx_load(model_name)
    model.freeze()
    linear_to_lora_layers(model, int(cfg.get("num_layers", 16)), lora_params)
    if args.resume_adapter_file and Path(args.resume_adapter_file).is_file():
        model.load_weights(str(args.resume_adapter_file), strict=False)

    data_dir = Path(args.data)
    train_rows = [json.loads(l) for l in (data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    valid_rows = [json.loads(l) for l in (data_dir / "valid.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    def prepare(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for row in rows:
            prompt_msgs = row["prompt"]
            p_len = len(tokenizer.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=True))
            c_ids = tokenizer.apply_chat_template(prompt_msgs + [{"role": "assistant", "content": row["chosen"]}], tokenize=True)
            r_ids = tokenizer.apply_chat_template(prompt_msgs + [{"role": "assistant", "content": row["rejected"]}], tokenize=True)
            c_mx = mx.array([c_ids], dtype=mx.int32)
            r_mx = mx.array([r_ids], dtype=mx.int32)
            ref_c, _ = _sequence_logp_mlx(ref_model, c_mx, p_len)
            ref_r, _ = _sequence_logp_mlx(ref_model, r_mx, p_len)
            mx.eval(ref_c, ref_r)
            out.append({
                "c_mx": c_mx,
                "r_mx": r_mx,
                "p_len": p_len,
                "ref_c": float(ref_c.item()),
                "ref_r": float(ref_r.item()),
                "weight": float(row.get("weight", 1.0)),
            })
        return out

    train_data = prepare(train_rows)
    valid_data = prepare(valid_rows) if valid_rows else train_data[:4]
    del ref_model

    beta = float(args.beta)
    sft_w = float(args.sft_weight)
    opt = optim.AdamW(learning_rate=float(args.learning_rate))

    def loss_fn(mdl, item: Dict[str, Any]):
        pi_c, nll_c = _sequence_logp_mlx(mdl, item["c_mx"], item["p_len"])
        pi_r, _ = _sequence_logp_mlx(mdl, item["r_mx"], item["p_len"])
        margin = beta * ((pi_c - item["ref_c"]) - (pi_r - item["ref_r"]))
        loss = nn.softplus(-margin) + sft_w * nll_c
        return loss * item["weight"], margin

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    adapter_dir = Path(args.adapter_path)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cfg_out = dict(cfg, model=model_name, adapter_path=str(adapter_dir), lora_parameters=lora_params)
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

    def eval_valid() -> Tuple[float, float]:
        model.eval()
        tot_l, tot_a = 0.0, 0.0
        for it_v in valid_data:
            lv, margin = loss_fn(model, it_v)
            mx.eval(lv, margin)
            tot_l += float(lv.item())
            tot_a += 1.0 if float(margin.item()) > 0 else 0.0
        model.train()
        n_v = max(1, len(valid_data))
        return tot_l / n_v, tot_a / n_v

    vl0, acc0 = eval_valid()
    print(f"Iter 1: Val loss {vl0:.4f} (acc={acc0:.3f})", flush=True)

    for step in range(1, int(args.iters) + 1):
        item = train_data[(step - 1) % len(train_data)]
        (loss_val, _), grads = loss_and_grad(model, item)
        opt.update(model, grads)
        mx.eval(loss_val, model.parameters(), opt.state)
        if step % int(args.steps_per_eval) == 0 or step == int(args.iters):
            vl, acc = eval_valid()
            print(f"Iter {step}: Val loss {vl:.4f} (acc={acc:.3f})", flush=True)
        if step % int(args.save_every) == 0 or step == int(args.iters):
            ckpt = adapter_dir / f"{step:07d}_adapters.safetensors"
            mx.save_safetensors(str(ckpt), dict(tree_flatten(model.trainable_parameters())))


def main() -> None:
    p = argparse.ArgumentParser(description="DPO training on MLX LoRA.")
    p.add_argument("-c", "--config", default="finetune/lora_config.yaml")
    p.add_argument("--data", required=True)
    p.add_argument("--adapter-path", required=True)
    p.add_argument("--resume-adapter-file", default=None)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--steps-per-eval", type=int, default=10)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--learning-rate", type=float, default=5e-6)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--sft-weight", type=float, default=0.2)
    p.add_argument("--rank", type=int, default=None)
    args = p.parse_args()
    train_dpo(args)


if __name__ == "__main__":
    main()
