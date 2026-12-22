import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from coach import round_learning as rl
from coach.round_history import RoundHistory
from coach.strategy_review import signals, RULES
from finetune import continuous


def situation(goal="roll", **changes):
    details = [dict(t=10+i*2, slots=3, urgent=0, reserve=0, busy=0, full_board=1, xp=12)
               for i in range(4)]
    row = dict(stage="4-5", plans=[[23,34,7,goal,"idle"] for _ in details], details=details,
               events={}, hp=0, gold=34)
    return dict(row, **changes)


def nominate(code):
    return dict(stage="4-5", code=code, confidence="high", reason="UNTRUSTED", evidence={"gold":999})


class StrategyReview(unittest.TestCase):
    def test_alternatives_and_lethal_round(self):
        for goal, code in [("save","spend"), ("level","level"), ("roll","roll")]:
            row = situation(goal)
            self.assertEqual(list(signals(row)), [code])
            row["plans"][-1][-1] = "buy"
            self.assertFalse(signals(row))
        self.assertFalse(signals(situation(hp=23)))
        self.assertFalse(signals(situation(stage="3-7")))
        self.assertFalse(signals(situation(blocked=1)))
        self.assertFalse(signals(situation(events={"timeout":1})))
        self.assertFalse(signals(situation(events={"focus":1})))

    def test_no_invention_from_missing_data_or_rapid_scans(self):
        for change in [dict(t=10),dict(busy=1),dict(full_board=0),dict(urgent=1),dict(reserve=34)]:
            row = situation()
            row["details"][1].update(change)
            self.assertFalse(signals(row))
        self.assertFalse(signals(situation(details=[])))
        row = situation("level")
        row["details"][-1].pop("xp")
        self.assertFalse(signals(row))
        row = situation(signals={"level":dict(gold=999)})
        self.assertFalse(rl.validate(dict(rounds=[row]),[nominate("level")])[0]["verified"])

    def test_legacy_rules_cannot_label_busy_frames(self):
        row = situation(hp=12)
        row["details"][-1]["busy"] = 1
        self.assertFalse(rl.supported(row,"late"))
        row["blocked"] = 3
        self.assertFalse(rl.supported(row,"bench"))

    def test_roll_cost_observed(self):
        row = situation(plans=[[80,51,7,"roll","roll"],[80,49,7,"save","idle"]],
                        details=[dict(reserve=50),{}])
        self.assertEqual(signals(row)["reserve"]["reserve"],50)
        row["plans"][1][1]=51
        self.assertFalse(signals(row))

    def test_bench_and_recipe(self):
        row = situation()
        for d in row["details"]:
            d.update(slots=9,urgent=1)
        self.assertEqual(list(signals(row)),["bench_space"])
        row["details"][-1].update(slots=8)
        self.assertFalse(signals(row))
        row["details"][0].update(recipe="Deathblade",expired=1)
        evidence = signals(row)["craft"]
        self.assertIn("Kiếm B.F. + Kiếm B.F.",rl.strategy.example("4-5","craft",evidence)[0])
        row["plans"][2][-1]="equip"
        self.assertFalse(signals(row))

    def test_history_to_training_and_backwards_compatibility(self):
        with TemporaryDirectory() as folder:
            h = RoundHistory(folder)
            root = Path(folder)/"learning"
            root.mkdir()
            (root/"since").write_text("1")
            for i in range(45):
                d = dict(t=100+i*2,slots=2,urgent=0,busy=0,full_board=1,reserve=10,
                         recipe="PRIVATE", raw="PRIVATE")
                h.record("4-5",23,34,7,"PRIVATE",False,{},{},{},[],timestamp=d["t"],
                         plan=[23,34,7,"roll","idle"],details=d)
            h.record("4-5",0,34,7,None,False,{},{},{},[],placement=6,timestamp=199)
            def teacher(payload):
                self.assertNotIn("PRIVATE",json.dumps(payload))
                r = payload["rounds"][0]
                self.assertEqual(len(r["plans"]),len(r["details"]))
                self.assertEqual(r["details"][0]["t"],110)
                return [nominate(k) for k in RULES]
            rl.tick(root,teacher)
            self.assertEqual(rl.status(root)["strategy_examples"],1)
            examples = list(rl.examples(root))
            self.assertEqual(len(examples),1)
            self.assertIn("34 vàng",examples[0][0])
            self.assertNotIn("UNTRUSTED",str(examples))
            with patch.object(continuous,"examples",return_value=examples):
                self.assertIn(examples[0][0],continuous.dataset())
            g = h.games[-1]
            g["rounds"][0].pop("details")
            self.assertFalse(rl.facts(g)["rounds"][0]["signals"])

    def test_trailing_empty_details_and_relaxed_scan_gap(self):
        details = [dict(t=10 + i * 9, slots=3, urgent=0, reserve=0, busy=0, full_board=1, xp=12)
                   for i in range(4)] + [{}]
        plans = [[23, 34, 7, "save", "idle"] for _ in range(4)] + [[23, 34, 7, "save", "idle"]]
        row = dict(stage="4-5", plans=plans, details=details, events={}, hp=0, gold=34)
        self.assertEqual(list(signals(row)), ["spend"])
        row["details"][1]["t"] = row["details"][0]["t"]
        self.assertFalse(signals(row))

    def test_bench_space_detected_from_earlier_window(self):
        bench_win = [dict(t=10 + i * 3, slots=9, urgent=1, reserve=0, busy=0, full_board=1) for i in range(4)]
        later = [dict(t=30, slots=8, urgent=0, reserve=0, busy=0, full_board=1)]
        plans = [[80, 45, 6, "save", "idle"] for _ in range(4)] + [[80, 45, 6, "save", "buy"]]
        row = dict(stage="3-2", plans=plans, details=bench_win + later, events={}, hp=70, gold=45)
        self.assertEqual(signals(row), {"bench_space": {"hp": 80, "gold": 45, "level": 6, "slots": 9}})
