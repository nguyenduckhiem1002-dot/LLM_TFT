"""Group Relative Policy Optimization (GRPO) on MLX with pure-NumPy reward/advantage core."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from finetune.macro_sim import obs_to_prompt, rollout_value
from finetune.metrics import strict_object, valid_shape


def compute_group_advantages(rewards: List[float], eps: float = 1e-8) -> List[float]:
    """Normalize rewards within a prompt group: (r_i - mean) / (std + eps)."""
    if not rewards:
        return []
    arr = np.asarray(rewards, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < eps:
        return [0.0] * len(rewards)
    return [float((r - mean) / (std + eps)) for r in arr]


def score_completion(
    obs: Dict[str, Any],
    completion_text: str,
    rollout_fn: Optional[Callable[[Dict[str, Any], str], float]] = None,
) -> float:
    """Score one completion: -1.0 for invalid JSON/schema, else 1.0 + rollout_value."""
    obj = strict_object(completion_text)
    if obj is None or not valid_shape(obj, {"action": "save"}):
        return -1.0
    fn = rollout_fn or (lambda st, act: rollout_value(st, act, n=8))
    return 1.0 + float(fn(obs, str(obj["action"])))


def grpo_loss_np(
    logps: List[float],
    ref_logps: List[float],
    advantages: List[float],
    beta: float = 0.04,
) -> float:
    """Pure-NumPy GRPO surrogate loss with KL penalty against reference policy."""
    if not logps:
        return 0.0
    lp = np.asarray(logps, dtype=np.float64)
    ref = np.asarray(ref_logps, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    diff = np.clip(ref - lp, -20.0, 20.0)
    kl = np.exp(diff) - diff - 1.0
    return float(np.mean(-adv * lp + float(beta) * kl))


def train_grpo(args: argparse.Namespace) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import generate as mlx_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.utils import load as mlx_load
    import yaml

    from coach.llm_client import SYSTEM_DECISION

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

    def seq_logp(mdl, ids_mx, prompt_len: int):
        logits = mdl(ids_mx[:, :-1])
        targets = ids_mx[:, 1:]
        steps = mx.arange(1, targets.shape[1] + 1)
        mask = steps >= prompt_len
        nll = nn.losses.cross_entropy(logits, targets) * mask
        return -nll.astype(mx.float32).sum() / mx.maximum(mask.sum().astype(mx.float32), mx.array(1.0))

    opt = optim.AdamW(learning_rate=float(args.learning_rate))
    adapter_dir = Path(args.adapter_path)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(dict(cfg, model=model_name, adapter_path=str(adapter_dir), lora_parameters=lora_params), indent=2),
        encoding="utf-8",
    )

    rng = np.random.default_rng(0)
    beta = float(args.beta)
    G = int(args.group_size)
    sampler = make_sampler(temp=0.7)

    for step in range(1, int(args.iters) + 1):
        obs = {
            "stage": f"{int(rng.integers(2, 6))}-{int(rng.integers(1, 7))}",
            "level": int(rng.integers(4, 9)),
            "xp": 4,
            "gold": int(rng.integers(4, 65)),
            "hp": int(rng.integers(15, 95)),
            "streak": int(rng.integers(-4, 5)),
        }
        msgs = [{"role": "system", "content": SYSTEM_DECISION}, {"role": "user", "content": obs_to_prompt(obs)}]
        prompt_str = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        p_len = len(tokenizer.encode(prompt_str, add_special_tokens=False))

        model.eval()
        completions = [
            mlx_generate(model, tokenizer, prompt=prompt_str, max_tokens=160, sampler=sampler, verbose=False)
            for _ in range(G)
        ]
        model.train()
        rewards = [score_completion(obs, c) for c in completions]
        advs = compute_group_advantages(rewards)

        group_items = []
        for comp_txt, adv in zip(completions, advs):
            ids = tokenizer.apply_chat_template(msgs + [{"role": "assistant", "content": comp_txt}], tokenize=True)
            ids_mx = mx.array([ids], dtype=mx.int32)
            r_lp = seq_logp(ref_model, ids_mx, p_len)
            mx.eval(r_lp)
            group_items.append((ids_mx, float(r_lp.item()), float(adv)))

        def loss_fn(mdl):
            tot = mx.array(0.0, dtype=mx.float32)
            for ids_mx, r_lp, adv in group_items:
                lp = seq_logp(mdl, ids_mx, p_len)
                diff = mx.clip(r_lp - lp, -20.0, 20.0)
                kl = mx.exp(diff) - diff - 1.0
                tot = tot + (-adv * lp + beta * kl)
            return tot / max(1, len(group_items))

        loss_val, grads = nn.value_and_grad(model, loss_fn)(model)
        opt.update(model, grads)
        mx.eval(loss_val, model.parameters(), opt.state)
        if step % int(args.save_every) == 0 or step == int(args.iters):
            ckpt = adapter_dir / f"{step:07d}_adapters.safetensors"
            mx.save_safetensors(str(ckpt), dict(tree_flatten(model.trainable_parameters())))
            print(f"Iter {step}: Val loss {float(loss_val.item()):.4f}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Offline GRPO on MLX LoRA.")
    p.add_argument("-c", "--config", default="finetune/lora_config.yaml")
    p.add_argument("--adapter-path", required=True)
    p.add_argument("--resume-adapter-file", default=None)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=5e-6)
    p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--rank", type=int, default=None)
    p.add_argument("--experimental-uncalibrated", action="store_true",
                   help="Explicitly allow training against the unvalidated toy simulator")
    args = p.parse_args()
    if not args.experimental_uncalibrated:
        p.error("GRPO simulator is uncalibrated against real TFT games; "
                "use --experimental-uncalibrated for isolated research only")
    train_grpo(args)


if __name__ == "__main__":
    main()
