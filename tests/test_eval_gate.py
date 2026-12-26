import unittest

from finetune.eval_gate import compute_aggregate_metrics, gate


def _base_report(**overrides):
    rep = {
        "loss": 0.25,
        "decision_loss": 0.30,
        "valid": 4,
        "correct": 4,
        "json_valid_rate": 1.0,
        "economy_bacc": 0.70,
        "items_f1": 0.75,
        "carry_match": 0.80,
        "ms_per_decision": 100.0,
        "checks": [
            {"task": "plan", "gold_action": "save", "pred_action": "save", "metrics": {"valid_schema": 1, "primary_match": 1, "carry_match": 1, "items_f1": 0.75}},
            {"task": "action", "gold_action": "roll", "pred_action": "roll", "metrics": {"valid_schema": 1, "primary_match": 1}},
        ],
    }
    rep.update(overrides)
    return rep


class EvalGateTests(unittest.TestCase):
    def test_gate_passes_on_equal_or_better(self):
        old = _base_report()
        new = _base_report(loss=0.24, economy_bacc=0.75, ms_per_decision=105.0)
        ok, reasons = gate(old, new)
        self.assertTrue(ok, reasons)

    def test_gate_rejects_violations(self):
        old = _base_report()
        for bad in (
            {"json_valid_rate": 0.99},
            {"economy_bacc": 0.65},
            {"items_f1": 0.70},
            {"carry_match": 0.75},
            {"ms_per_decision": 115.0},
            {"checks": [old["checks"][0], {"task": "action", "metrics": {"valid_schema": 1, "primary_match": 0}}]},
        ):
            ok, reasons = gate(old, _base_report(**bad))
            self.assertFalse(ok, f"Expected failure for {bad}")
            self.assertTrue(reasons)

    def test_gate_rejects_hard_case_regression_or_missing_report(self):
        old = _base_report(hard_cases={"json_valid_rate": 1.0, "items_f1": 0.8})
        for new in (_base_report(),
                    _base_report(hard_cases={"json_valid_rate": 1.0, "items_f1": 0.6})):
            self.assertFalse(gate(old, new)[0])

    def test_compute_aggregate_metrics(self):
        checks = [
            {"task": "action", "gold_action": "save", "pred_action": "save", "metrics": {"valid_schema": 1}},
            {"task": "action", "gold_action": "roll", "pred_action": "save", "metrics": {"valid_schema": 1}},
        ]
        agg = compute_aggregate_metrics(checks)
        self.assertEqual(agg["json_valid_rate"], 1.0)
        self.assertAlmostEqual(agg["economy_bacc"], 0.5)


if __name__ == "__main__":
    unittest.main()
