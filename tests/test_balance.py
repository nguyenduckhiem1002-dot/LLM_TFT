from collections import Counter
import unittest

from coach.llm_client import SYSTEM_DECISION
from finetune.balance import balance, record_bucket


def _make_action_rec(action: str, stage: str = "4-1", hp: int = 70, idx: int = 0) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_DECISION},
            {"role": "user", "content": f"Vòng {stage}. Level 7, vàng 40, máu {hp}. ID {idx}"},
            {"role": "assistant", "content": f"<think>\nok\n</think>\n\n{{\"action\": \"{action}\"}}"},
        ]
    }


class BalanceTests(unittest.TestCase):
    def test_balance_oversamples_minority_and_respects_max_dup(self):
        recs = (
            [_make_action_rec("save", "2-2", 80, i) for i in range(12)]
            + [_make_action_rec("level", "3-2", 65, i) for i in range(2)]
            + [_make_action_rec("roll", "4-1", 28, i) for i in range(2)]
        )
        out = balance(recs, seed=0, target_ratio=1.0, max_dup=4)
        counts = Counter(record_bucket(r)[0] for r in out)
        self.assertEqual(counts["save"], 12)
        self.assertEqual(counts["level"], 8)  # capped at 2 * max_dup(4)
        self.assertEqual(counts["roll"], 8)

        # Verify pivot / low-hp priority
        lvl_low = _make_action_rec("level", "3-2", 25, 99)
        lvl_plain = _make_action_rec("level", "2-2", 85, 98)
        recs2 = [_make_action_rec("save", "2-2", 80, i) for i in range(8)] + [lvl_low, lvl_plain]
        out2 = balance(recs2, seed=1, target_ratio=0.6, max_dup=4)
        c_low = sum(1 for r in out2 if "ID 99" in r["messages"][1]["content"])
        self.assertLessEqual(c_low, 4)
        self.assertGreaterEqual(c_low, 1)


if __name__ == "__main__":
    unittest.main()
