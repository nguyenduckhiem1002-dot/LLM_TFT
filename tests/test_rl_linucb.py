import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import numpy as np

from coach import rl_store
from coach.rl_store import CONTEXT_DIM, LinUCB, build_context


class LinUCBTests(unittest.TestCase):
    def test_sherman_morrison_matches_inv(self):
        rng = np.random.default_rng(7)
        bandit = LinUCB(d=CONTEXT_DIM, alpha=0.6, lam=1.0)
        for i in range(25):
            x = rng.uniform(0.0, 1.0, size=CONTEXT_DIM)
            x[-1] = 1.0
            bandit.update("CompA", x, float(rng.normal()))
        entry = bandit.arms["CompA"]
        exact_inv = np.linalg.inv(entry["A"])
        max_err = float(np.max(np.abs(entry["A_inv"] - exact_inv)))
        self.assertLess(max_err, 1e-8)

    def test_convergence_on_synthetic_bandit(self):
        rng = np.random.default_rng(42)
        bandit = LinUCB(d=CONTEXT_DIM, alpha=0.5, lam=1.0)
        arms = ["CompAD", "CompAP"]
        for _ in range(300):
            # item_fit high => CompAD good, low => CompAP good
            item_fit = float(rng.uniform(0, 14))
            x = build_context(item_fit=item_fit, hp=80, gold=30, stage="3-2")
            best_arm = max(arms, key=lambda a: sum(bandit.score(a, x)) * (1, bandit.alpha)[0] + bandit.alpha * bandit.score(a, x)[1])
            # Better: score explicitly
            scores = {a: bandit.score(a, x)[0] + bandit.alpha * bandit.score(a, x)[1] for a in arms}
            chosen = max(arms, key=lambda a: scores[a])
            true_best = "CompAD" if item_fit >= 7.0 else "CompAP"
            reward = 0.8 if chosen == true_best else -0.8
            bandit.update(chosen, x, reward)

        x_ad = build_context(item_fit=13.0, hp=80, gold=30, stage="3-2")
        x_ap = build_context(item_fit=1.0, hp=80, gold=30, stage="3-2")
        self.assertGreater(bandit.score("CompAD", x_ad)[0], bandit.score("CompAP", x_ad)[0])
        self.assertGreater(bandit.score("CompAP", x_ap)[0], bandit.score("CompAD", x_ap)[0])

    def test_decay_shrinks_b_and_widens_uncertainty(self):
        bandit = LinUCB(d=CONTEXT_DIM, alpha=0.6, lam=1.0)
        x = build_context(item_fit=10.0, hp=70, gold=40, stage="4-1")
        for _ in range(10):
            bandit.update("CompX", x, 0.9)
        b_before = bandit.arms["CompX"]["b"].copy()
        _, w_before = bandit.score("CompX", x)

        bandit.decay(0.3)
        b_after = bandit.arms["CompX"]["b"]
        _, w_after = bandit.score("CompX", x)
        self.assertTrue(np.allclose(b_after, 0.3 * b_before))
        self.assertGreater(w_after, w_before)

    def test_migration_unseen_zero_and_record_game_tmp(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            params_p = root / "rl_params.json"
            games_p = root / "rl_games.jsonl"
            linucb_p = root / "rl_linucb.json"
            pending_p = root / "rl_pending.json"
            params_p.write_text(json.dumps({"comp_bonus": {"OldComp": 0.4}, "games": 1}))

            with (
                patch.object(rl_store, "PARAMS_PATH", params_p),
                patch.object(rl_store, "GAMES_PATH", games_p),
                patch.object(rl_store, "LINUCB_PATH", linucb_p),
                patch.object(rl_store, "PENDING_PATH", pending_p),
                patch.object(rl_store, "_BANDIT_CACHE", None),
                patch.object(rl_store, "_BANDIT_SIG", None),
            ):
                self.assertEqual(rl_store.comp_bonus("UnseenComp"), 0.0)
                self.assertNotEqual(rl_store.comp_bonus("OldComp"), 0.0)

                x = build_context(item_fit=12.0, hp=60, gold=30, stage="3-2")
                rl_store.remember_context("NewComp", x, "3-2")
                row = rl_store.record_game("NewComp", 1, ["Buy Jhin"])
                self.assertEqual(row["placement"], 1)
                self.assertTrue(games_p.exists())
                self.assertTrue(linucb_p.exists())
                self.assertGreater(rl_store.comp_bonus("NewComp", x), 0.0)

    def test_benchmark_40_arms_under_1ms(self):
        bandit = LinUCB(d=CONTEXT_DIM, alpha=0.6, lam=1.0)
        x = build_context(item_fit=8.0, hp=60, gold=30, stage="3-5")
        for i in range(40):
            bandit.update(f"Comp_{i}", x, 0.2)
        t0 = time.perf_counter()
        iters = 200
        for _ in range(iters):
            for i in range(40):
                bandit.score(f"Comp_{i}", x)
        per_call_ms = ((time.perf_counter() - t0) / iters) * 1000.0
        self.assertLess(per_call_ms, 1.0, f"40-arm LinUCB took {per_call_ms:.3f} ms")


if __name__ == "__main__":
    unittest.main()
