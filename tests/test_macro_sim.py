import math
import time
import unittest

from finetune.macro_sim import EnginePolicy, obs_to_prompt, rollout_value, simulate_game


class MacroSimTests(unittest.TestCase):
    def test_full_game_placements_and_pool_non_negative(self):
        policies = [EnginePolicy() for _ in range(8)]
        res = simulate_game(policies, seed=7)
        self.assertEqual(sorted(res["placements"]), list(range(1, 9)))
        self.assertTrue(all(x >= 0 for x in res["pool"]))

    def test_obs_to_prompt_and_rollout_value(self):
        prompt = obs_to_prompt({"phase": 4, "round": 2, "level": 7, "xp": 12, "gold": 44, "hp": 62, "streak": 3})
        self.assertIn("Vòng 4-2", prompt)
        self.assertIn("Chuỗi: thắng 3.", prompt)
        val = rollout_value({"stage": "3-2", "level": 6, "gold": 40, "hp": 70}, "save", n=8, seed=0)
        self.assertTrue(math.isfinite(val))

    def test_speed_above_300_games_per_min(self):
        policies = [EnginePolicy() for _ in range(8)]
        n_games = 40
        t0 = time.perf_counter()
        for i in range(n_games):
            simulate_game(policies, seed=i)
        elapsed = time.perf_counter() - t0
        gpm = (n_games / elapsed) * 60.0
        print(f"\n[MacroSim] EnginePolicy speed: {gpm:.1f} games/min ({elapsed*1000/n_games:.2f} ms/game)")
        self.assertGreaterEqual(gpm, 300.0)


if __name__ == "__main__":
    unittest.main()
