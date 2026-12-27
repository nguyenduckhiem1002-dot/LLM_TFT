import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from finetune.dpo_mlx import dpo_loss_np
from finetune.dpo_pairs import build_dpo_pairs
from finetune.metrics import strict_object, valid_shape


class DPOPairsTests(unittest.TestCase):
    def test_dpo_requires_review_by_default(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            strat = root / "strategy.json"
            strat.write_text(json.dumps([
                ["4-2", "roll", {"hp": 22, "gold": 34, "level": 7, "reserve": 10}]
            ]))
            rounds = root / "rounds.json"
            rounds.write_text(json.dumps([
                {
                    "rounds": [
                        {
                            "stage": "4-3",
                            "hp0": 60,
                            "hp": 20,
                            "gold": 40,
                            "level": 7,
                            "blocked": 2,
                            "items": ["A", "B", "C", "D"],
                            "plans": [[20, 40, 7, "save", "idle"]],
                            "reviewed_action": "roll",
                        }
                    ]
                }
            ]))
            pairs = build_dpo_pairs(strategy_path=strat, rounds_path=rounds)
            self.assertEqual(len(pairs), 1)
            self.assertGreaterEqual(len(build_dpo_pairs(strategy_path=strat, rounds_path=rounds,
                                                         include_synthetic=True)), 6)
            with self.assertRaisesRegex(ValueError, "not reviewed"):
                build_dpo_pairs(use_sim=True)
            for p in pairs:
                c = strict_object(p["chosen"])
                r = strict_object(p["rejected"])
                self.assertIsNotNone(c)
                self.assertIsNotNone(r)
                self.assertNotEqual(c, r)
                self.assertTrue(valid_shape(c, {"action": "save"}))
                self.assertTrue(valid_shape(r, {"action": "save"}))

    def test_unreviewed_bad_round_does_not_create_preference(self):
        from finetune.dpo_pairs import _pairs_from_rounds
        with TemporaryDirectory() as d:
            path = Path(d) / "rounds.json"
            game = {"rounds": [{"stage": "4-3", "hp0": 60, "hp": 20,
                                "gold": 40, "level": 7, "blocked": 2,
                                "plans": [[20, 40, 7, "save", "idle"]]}]}
            path.write_text(json.dumps([game]))
            self.assertEqual(_pairs_from_rounds(path), [])
            game["rounds"][0].update(reviewed_action="roll", review_reason="Cần ổn định.")
            path.write_text(json.dumps([game]))
            pairs = _pairs_from_rounds(path)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(strict_object(pairs[0]["chosen"]), {"action": "roll"})

    def test_dpo_loss_np_prefers_positive_margin(self):
        loss_pos, m_pos, acc_pos = dpo_loss_np(-1.0, -3.0, -1.5, -2.0, nll_c=0.5, beta=0.1)
        loss_neg, m_neg, acc_neg = dpo_loss_np(-3.0, -1.0, -1.5, -2.0, nll_c=0.5, beta=0.1)
        self.assertGreater(m_pos, 0.0)
        self.assertLess(m_neg, 0.0)
        self.assertEqual(acc_pos, 1.0)
        self.assertEqual(acc_neg, 0.0)
        self.assertLess(loss_pos, loss_neg)


if __name__ == "__main__":
    unittest.main()
