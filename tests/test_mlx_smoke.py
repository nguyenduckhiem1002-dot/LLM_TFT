import unittest


def _has_mlx() -> bool:
    try:
        import mlx.core as mx
        mx.array([1.0])
        return True
    except Exception:
        return False


@unittest.skipUnless(_has_mlx(), "Metal/MLX unavailable in sandbox")
class MLXSmokeTests(unittest.TestCase):
    def test_mlx_imports(self):
        import finetune.weighted_lora  # noqa: F401
        import finetune.dpo_mlx  # noqa: F401


if __name__ == "__main__":
    unittest.main()
