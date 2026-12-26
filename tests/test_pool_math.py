import math
import random
import unittest

from coach.pool_math import (
    contested_level,
    expected_gold_to_hit,
    expected_shops_to_hit,
    hit_distribution,
    remaining_copies,
    tier_remaining,
)


class PoolMathTests(unittest.TestCase):
    def test_hit_distribution_sums_to_one_and_monotonic(self):
        d_high = hit_distribution(level=7, cost=3, r=15, R=200)
        self.assertAlmostEqual(sum(d_high), 1.0, places=9)
        d_low = hit_distribution(level=7, cost=3, r=5, R=200)
        self.assertAlmostEqual(sum(d_low), 1.0, places=9)
        p_hit_high = 1.0 - d_high[0]
        p_hit_low = 1.0 - d_low[0]
        self.assertGreater(p_hit_high, p_hit_low)

    def test_expected_shops_impossible_cases(self):
        self.assertTrue(math.isinf(expected_shops_to_hit(level=7, cost=4, r=2, R=100, need=3)))
        self.assertTrue(math.isinf(expected_shops_to_hit(level=4, cost=5, r=9, R=70, need=1)))
        self.assertTrue(math.isinf(expected_gold_to_hit(level=7, cost=4, r=2, R=100, need=3)))

    def test_monte_carlo_matches_dp(self):
        # Level 6, 2-cost (odds=40%), r=18, R=250, need=2
        dp = expected_shops_to_hit(level=6, cost=2, r=18, R=250, need=2)
        rng = random.Random(42)
        trials = 20000
        total_shops = 0
        for _ in range(trials):
            r_cur, R_cur, rem = 18, 250, 2
            shops = 0
            while rem > 0 and r_cur >= rem:
                shops += 1
                n_tier = sum(1 for _ in range(5) if rng.random() < 0.40)
                if n_tier > 0:
                    # Sample n_tier without replacement from R_cur with r_cur targets
                    hits = 0
                    r_tmp, R_tmp = r_cur, R_cur
                    for _ in range(min(n_tier, R_tmp)):
                        if rng.random() < (r_tmp / R_tmp):
                            hits += 1
                            r_tmp -= 1
                        R_tmp -= 1
                    take = min(hits, rem)
                    rem -= take
                    r_cur -= take
                    R_cur -= take
            total_shops += shops
        mc = total_shops / trials
        rel_err = abs(mc - dp) / dp
        self.assertLess(rel_err, 0.03, f"dp={dp:.4f}, mc={mc:.4f}, rel_err={rel_err:.4f}")

    def test_contested_levels(self):
        self.assertEqual(contested_level(0, 0, 18, 15, 2), "open")
        self.assertEqual(contested_level(1, 3, 18, 12, 2), "light")
        self.assertEqual(contested_level(2, 6, 18, 9, 2), "heavy")
        self.assertEqual(contested_level(2, 16, 18, 1, 2), "dead")
        self.assertEqual(remaining_copies(4, 2, 3, {4: 10}), 5)
        self.assertEqual(tier_remaining(4, distinct=12, removed_total=20, pool_copies={4: 10}), 100)


if __name__ == "__main__":
    unittest.main()
