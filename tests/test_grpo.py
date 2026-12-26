import math
import unittest

from finetune.grpo_mlx import compute_group_advantages, grpo_loss_np, score_completion


class GRPOTests(unittest.TestCase):
    def test_group_advantages_normalized_and_equal_zero(self):
        adv = compute_group_advantages([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(sum(adv), 0.0, places=6)
        std = (sum(a * a for a in adv) / len(adv)) ** 0.5
        self.assertAlmostEqual(std, 1.0, places=5)

        adv_eq = compute_group_advantages([2.5, 2.5, 2.5, 2.5])
        self.assertEqual(adv_eq, [0.0, 0.0, 0.0, 0.0])

    def test_score_completion_and_grpo_loss_np(self):
        obs = {"stage": "3-2", "level": 6, "gold": 40, "hp": 70}
        bad = score_completion(obs, "not json")
        self.assertEqual(bad, -1.0)
        good = score_completion(
            obs,
            '<think>\nok\n</think>\n\n{"action": "save"}',
            rollout_fn=lambda _o, _a: 0.42,
        )
        self.assertAlmostEqual(good, 1.42)
        loss = grpo_loss_np([-1.2, -2.5], [-1.3, -2.4], [1.0, -1.0], beta=0.04)
        self.assertTrue(math.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
