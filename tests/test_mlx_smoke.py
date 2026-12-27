import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
LORA = {"rank": 4, "dropout": 0.05, "scale": 2.0}


def _has_mlx() -> bool:
    try:
        import mlx.core as mx
        import mlx_lm  # noqa: F401
        mx.array([1.0])
        return True
    except Exception:
        return False


@unittest.skipUnless(_has_mlx(), "MLX unavailable")
class MLXTrainerTests(unittest.TestCase):
    """Resume, train, save and reload each custom trainer on a tiny random Qwen3."""

    def setUp(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm.models.qwen3 import Model, ModelArgs
        from mlx_lm.tokenizer_utils import load as load_tokenizer
        from mlx_lm.tuner.utils import linear_to_lora_layers
        self.mx, self.flatten = mx, tree_flatten
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.tokenizer = load_tokenizer(ROOT / "hf")
        args = ModelArgs(model_type="qwen3", hidden_size=32, num_hidden_layers=2, intermediate_size=64,
                         num_attention_heads=2, rms_norm_eps=1e-6, vocab_size=151936, num_key_value_heads=1,
                         max_position_embeddings=1024, rope_theta=1e6, head_dim=16, tie_word_embeddings=True)
        mx.random.seed(0)
        weights = tree_flatten(Model(args).parameters())
        mx.eval([w for _, w in weights])

        def load(*_, **__):
            model = Model(args)
            model.load_weights(weights)
            model.eval()
            return model, self.tokenizer
        self.load = load
        loader = patch("mlx_lm.utils.load", side_effect=load)
        loader.start()
        self.addCleanup(loader.stop)

        self.config = self.root / "config.json"  # JSON is valid YAML
        cfg = dict(model="tiny", num_layers=2, batch_size=2, grad_accumulation_steps=1, lora_parameters=LORA)
        self.config.write_text(json.dumps(cfg))
        base, _ = load()
        base.freeze()
        linear_to_lora_layers(base, 2, LORA)
        self.base = self.root / "base"
        self.base.mkdir()
        trainable = tree_flatten(base.trainable_parameters())
        self.n_params = sum(v.size for _, v in trainable)
        mx.save_safetensors(str(self.base / "adapters.safetensors"), dict(trainable))
        (self.base / "adapter_config.json").write_text(
            json.dumps(dict(fine_tune_type="lora", num_layers=2, lora_parameters=LORA)))

    def args(self, **extra):
        return SimpleNamespace(**{**dict(config=str(self.config), data=str(self.root), rank=None,
            adapter_path=str(self.root / "out"), resume_adapter_file=str(self.base / "adapters.safetensors"),
            iters=2, steps_per_eval=2, save_every=2, val_batches=-1, learning_rate=1e-3, beta=.1), **extra})

    def assert_reloads(self):
        """The serving and scoring path must be able to load what the trainer saved."""
        from mlx_lm.tuner.utils import load_adapters
        out = self.root / "out"
        saved = self.mx.load(str(out / "0000002_adapters.safetensors"))
        self.assertEqual(sum(v.size for v in saved.values()), self.n_params)
        (out / "adapters.safetensors").write_bytes((out / "0000002_adapters.safetensors").read_bytes())
        model, _ = self.load()
        load_adapters(model, str(out))
        loaded = dict(self.flatten(model.parameters()))
        for name, value in saved.items():
            self.assertTrue(self.mx.array_equal(loaded[name], value).item(), name)

    def rows(self, make):
        for name in ("train", "valid"):
            (self.root / f"{name}.jsonl").write_text(
                "\n".join(json.dumps(make(i)) for i in range(4)), encoding="utf-8")

    def test_weighted(self):
        from finetune.weighted_lora import train_weighted
        self.rows(lambda i: {"messages": [{"role": "user", "content": f"q{i}"},
                                          {"role": "assistant", "content": '{"action": "save"}'}]})
        train_weighted(self.args())
        self.assert_reloads()

    def test_dpo(self):
        from finetune.dpo_mlx import train_dpo
        self.rows(lambda i: {"prompt": [{"role": "user", "content": f"q{i}"}],
                             "chosen": '{"action": "save"}', "rejected": '{"action": "roll"}'})
        with patch("builtins.print") as out:
            train_dpo(self.args(sft_weight=0.0))
        # Before any update policy == reference, so DPO loss is exactly ln 2 (no dropout noise).
        self.assertIn("Val loss 0.6931", str(out.call_args_list[0]))
        self.assert_reloads()

    def test_grpo(self):
        from finetune.grpo_mlx import train_grpo
        train_grpo(self.args(group_size=2))
        self.assert_reloads()


if __name__ == "__main__":
    unittest.main()
