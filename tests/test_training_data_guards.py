"""Regression tests for dataset splits, step counts, game constants and the eval gate."""
from collections import Counter
import json
from pathlib import Path
import re
import tempfile
import unittest

from coach import pool_math
from coach.config import DATA_DIR, load_json
from finetune import continuous as c, dpo_pairs, early_slam_data as early, prepare_data as p
from finetune.eval_gate import gate
from finetune.replay import decision

ACTIONS = {"save", "level", "roll"}


def economy(part):
    return Counter(label[1] for r in part if (label := p.action_label(r)) and label[0] == "action")


class SplitTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.rows = list(c.dataset().values())

    def test_every_split_has_every_action(self):
        for initialize in (c.initial_split, p.dedupe_and_split):
            for part in initialize(self.rows):
                self.assertEqual(set(economy(part)), ACTIONS)

    def test_uncovered_holdout_is_archived_and_replaced_once(self):
        # The layout the old per-label group_id produced: valid holds only "roll".
        by_action = {a: [r for r in self.rows if p.action_label(r) == ("action", a)] for a in ACTIONS}
        old = [by_action["roll"][:5], by_action["roll"][5:6]]
        for name, part in zip(("valid", "test"), old):
            p.write_jsonl(self.root / f"{name}.jsonl", part)
        before = (self.root / "valid.jsonl").read_bytes()
        train, valid, test = p.fixed_split(self.rows, self.root, c.initial_split)
        for part in (train, valid, test):
            self.assertEqual(set(economy(part)), ACTIONS)
        archived = list(self.root.glob("superseded-*/valid.jsonl"))
        self.assertEqual([f.read_bytes() for f in archived], [before])
        self.assertEqual(p.fixed_split(self.rows, self.root, c.initial_split), (train, valid, test))
        self.assertEqual(len(list(self.root.glob("superseded-*"))), 1)

    def test_missing_class_is_an_error(self):
        rows = [decision(f"q{i}", "r", {"action": a}) for i, a in enumerate(("save", "level", "roll"))]
        p.require_action_coverage(rows, rows, rows)
        with self.assertRaisesRegex(ValueError, "valid.*roll"):
            p.require_action_coverage(rows, rows[:2], rows)
        p.require_action_coverage([c.example("q", "a")], [], [])

    def test_partial_plans_never_reach_training(self):
        partial = [r for r in self.rows if r.get("partial_plan")]
        self.assertGreater(len(partial), 20)
        kept = p.trainable(self.rows)
        self.assertEqual(len(kept), len(self.rows) - len(partial))
        for row in kept:
            obj = p.action_label(row)
            if obj and obj[0] == "plan":
                self.assertRegex(row["messages"][-1]["content"], r'"buy": \["')


class StepTests(unittest.TestCase):
    def test_one_iteration_is_one_micro_batch(self):
        self.assertEqual(p.training_iters(258, 3, 4, 2), 194)
        self.assertEqual(p.training_iters(9, 1, 4, 2) % 2, 0)
        self.assertGreaterEqual(p.training_iters(258, 3, 4, 2) * 4, 258 * 3)


class RulesTests(unittest.TestCase):
    def test_single_source(self):
        rules = load_json(DATA_DIR / "game_rules.json", {})
        self.assertEqual({int(k): v for k, v in rules["xp_to_level"].items()}, pool_math.XP_TO_NEXT)
        self.assertEqual({int(k): tuple(v) for k, v in rules["shop_odds"].items()}, pool_math.DEFAULT_SHOP_ODDS)
        self.assertEqual({int(k): v for k, v in rules["pool_copies"].items()}, pool_math.DEFAULT_POOL_COPIES)
        self.assertEqual((pool_math.XP_TO_NEXT[7], pool_math.XP_TO_NEXT[9]), (60, 68))
        self.assertTrue(all(sum(odds) == 100 for odds in pool_math.DEFAULT_SHOP_ODDS.values()))

    def test_prompts_use_real_xp_caps(self):
        comps = load_json(DATA_DIR / "meta_comps.json", [])
        rows = list(c.dataset().values()) + early.generate_pool_econ(comps, {}) + early.generate_hard_cases(comps, {}, {})
        text = "\n".join(r["messages"][1]["content"] for r in rows)
        text += "\n".join(m["content"] for pair in dpo_pairs._synthetic_principle_pairs() for m in pair["prompt"])
        caps = {(int(l), int(n)) for l, n in re.findall(r"Level (\d+) \(XP \d+/(\d+)\)", text)}
        self.assertGreater(len(caps), 3)
        for level, need in caps:
            self.assertEqual(need, pool_math.XP_TO_NEXT[level], f"level {level}")


def report(wrong=(), n=60, **extra):
    checks = []
    for i in range(3 * n):
        gold = ("save", "level", "roll")[i % 3]
        ok = i not in wrong
        checks.append({"task": "action", "gold_action": gold, "pred_action": gold if ok else "none",
                       "metrics": {"valid_schema": 1, "primary_match": int(ok)}})
    return dict(loss=.3, decision_loss=.4, json_valid_rate=1.0, checks=checks, **extra)


class GateTests(unittest.TestCase):
    def test_one_lost_answer_does_not_veto_a_better_model(self):
        ok, reasons = gate(report(wrong=range(0, 40)), report(wrong=[100]))
        self.assertTrue(ok, reasons)

    def test_real_regression_is_rejected(self):
        self.assertFalse(gate(report(), report(wrong=range(0, 40)))[0])
        # One class collapsing is caught even if the overall score rises.
        collapsed = [i for i in range(180) if i % 3 == 2][:40]
        others = [i for i in range(180) if i % 3 != 2][:60]
        self.assertFalse(gate(report(wrong=others[:44]), report(wrong=collapsed))[0])

    def test_small_test_set_is_insufficient_not_passed(self):
        ok, reasons = gate(report(n=10), report(n=10))
        self.assertFalse(ok)
        self.assertIn("không đủ dữ liệu", " ".join(reasons))


if __name__ == "__main__":
    unittest.main()
