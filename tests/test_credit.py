import unittest

from finetune.credit import round_rewards


class CreditTests(unittest.TestCase):
    def test_round_rewards_components(self):
        game = {
            "rounds": [
                {"stage": "2-1", "hp0": 100, "hp": 100, "gold": 12, "blocked": 0, "items": ["Sword"]},
                {"stage": "2-2", "hp0": 100, "hp": 100, "gold": 22, "blocked": 0, "items": ["Sword", "Bow"]},
                {"stage": "2-3", "hp0": 100, "hp": 100, "gold": 32, "blocked": 0, "items": []},
                {"stage": "2-5", "hp0": 100, "hp": 90, "gold": 65, "blocked": 1, "items": []},
                {"stage": "4-1", "hp0": 90, "hp": 40, "gold": 65, "blocked": 2, "items": ["A", "B", "C", "D"]},
            ]
        }
        rews = round_rewards(game)
        self.assertEqual(len(rews), 5)
        self.assertEqual(rews[0]["hp_reference"], "stage")
        self.assertEqual(rews[0]["terminal_reward"], 0.0)
        # Round 2-3 extends win streak (len>=2) -> streak_integrity == +1.0
        self.assertEqual(rews[2]["streak_integrity"], 1.0)
        # Round 2-5 breaks 3-win streak -> streak_integrity == -1.0, invalid penalty == 0.2
        self.assertEqual(rews[3]["streak_integrity"], -1.0)
        self.assertAlmostEqual(rews[3]["invalid_action_penalty"], 0.2)
        # Round 4-1: hp<50 & gold>60 -> econ_efficiency = 1.0 - 0.3 = 0.7; 4 unspent components -> 0.2 penalty
        self.assertAlmostEqual(rews[4]["econ_efficiency"], 0.7)
        self.assertAlmostEqual(rews[4]["unspent_component_penalty"], 0.2)
        self.assertAlmostEqual(rews[4]["invalid_action_penalty"], 0.4)

    def test_actual_lobby_reference_and_terminal_reward_only_at_end(self):
        game = {"placement": 1, "rounds": [
            {"stage": "3-1", "hp0": 70, "hp": 66, "gold": 20, "lobby_hp_loss": -6},
            {"stage": "3-2", "hp0": 66, "hp": 60, "gold": 20},
        ]}
        rows = round_rewards(game)
        self.assertEqual(rows[0]["hp_reference"], "lobby")
        self.assertAlmostEqual(rows[0]["delta_hp_vs_reference"], 0.1)
        self.assertEqual(rows[0]["terminal_reward"], 0.0)
        self.assertEqual(rows[1]["terminal_reward"], 1.0)
        self.assertLessEqual(abs(rows[1]["shaped_reward"]), 0.1)
        self.assertEqual(round_rewards({"rounds": game["rounds"]})[-1]["terminal_reward"], 0.0)


if __name__ == "__main__":
    unittest.main()
