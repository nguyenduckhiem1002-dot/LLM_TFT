import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from coach import round_learning as rl
from coach.round_history import RoundHistory
from finetune import continuous


class ReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"learning"
        self.root.mkdir()
        (self.root/"since").write_text("100")
        self.history = RoundHistory(self.root.parent)
        self.finding = dict(stage="4-1",code="focus",confidence="high",reason="Untrusted external answer")
        self.teacher = Mock(return_value=[self.finding])

    def record(self, ts, rank=None):
        self.history.record("4-1", 25, 41, 7, "Secret", False, {}, {}, {"private":1},
                            ["frontmost /private KEY"], rank, ts,
                            plan=[25,41,7,"roll","idle"])

    def test_only_completed_new_games_once(self):
        self.record(1, 6)
        self.record(300)
        rl.tick(self.root,self.teacher)
        self.teacher.assert_not_called()
        self.record(301,5)
        rl.tick(self.root,self.teacher)
        rl.tick(self.root,self.teacher)
        self.teacher.assert_called_once()
        payload = json.dumps(self.teacher.call_args.args[0])
        for value in ("Secret","private","KEY"):
            self.assertNotIn(value,payload)
        records = list(rl.examples(self.root))
        self.assertEqual(len(records),1)
        self.assertNotIn("Untrusted",str(records))
        with patch.object(continuous,"examples",return_value=records):
            self.assertIn(records[0][0],continuous.dataset())

    def test_failure_and_retry(self):
        self.record(300,6)
        self.teacher.side_effect=ValueError()
        rl.tick(self.root,self.teacher)
        rl.tick(self.root,self.teacher)
        self.teacher.assert_called_once()
        self.assertEqual(rl.status(self.root)["errors"],1)
        self.teacher.side_effect=None
        with patch.object(rl.time,"time",return_value=9999999999):
            rl.tick(self.root,self.teacher)
        self.assertEqual(rl.status(self.root)["errors"],0)
        self.assertEqual(rl.status(self.root)["reviewed"],1)

    def test_unverified_cannot_train(self):
        row=dict(stage="4-1",events={},plans=[],hp=10,gold=40)
        for code in ["late","focus","timeout","picker","bench","swap","other"]:
            self.assertFalse(rl.validate({"rounds":[row]},[dict(self.finding,code=code)])[0]["verified"])
        row["plans"]=[[24,40,7,"roll","idle"]]*4
        self.assertTrue(rl.supported(row,"late"))
        row["events"]["focus"]=1
        self.assertFalse(rl.supported(row,"late"))
        row["events"]["roll"]=1
        self.assertFalse(rl.supported(row,"late"))
        self.assertFalse(rl.validate({"rounds":[row]},[dict(self.finding,confidence="low")])[0]["verified"])

    def test_review_milestones_count_games_not_actions(self):
        for i in range(50):
            findings=[dict(self.finding,verified=True,code="late")]*5 if i<3 else []
            rl.atomic(self.root/"reviews"/f"{100+i}.json", dict(placement=5 if i<25 else 3,findings=findings))
            if i in (9,24,49):
                rl.rebuild(self.root)
                state=rl.status(self.root)
                self.assertEqual(state["batch"],(i+1)//25)
                self.assertEqual(state["rush"],i==9)
        self.assertEqual(state["recent25"]["top4"],25)
        self.assertEqual(state["previous25"]["top4"],0)
        self.assertEqual(state["verified_examples"],1)

    def test_live_review_closed_round_and_local_training_only(self):
        self.history.record("4-1",25,41,7,"Bodyguard Jax","Bodyguard Jax",
                            {"0.309,0.47":"Jax","0.498,0.61":"Secret"},
                            {"Jax":["hand of justice","private"]},{},["frontmost KEY"],timestamp=300)
        rl.live_tick(self.root,self.teacher)
        self.teacher.assert_not_called()
        self.history.record("4-2",25,42,7,"Secret",False,{},{},{},[],timestamp=310)
        rl.live_tick(self.root,self.teacher)
        rl.live_tick(self.root,self.teacher)
        self.teacher.assert_called_once()
        payload=self.teacher.call_args.args[0]
        self.assertEqual([r["stage"] for r in payload["rounds"]],["4-1"])
        for value in ("Secret","private","KEY"):
            self.assertNotIn(value,json.dumps(payload))
        meta=payload["rounds"][0]["meta"]
        self.assertEqual(meta["observed"]["Jax"],[15])
        self.assertEqual(meta["expected"]["Jax"],15)
        self.assertIn("hand of justice",meta["gear"]["Jax"])
        records=list(rl.examples(self.root))
        self.assertEqual(len(records),1)
        self.assertNotIn("Untrusted",str(records))
        self.assertEqual(rl.status(self.root)["reviewed"],0)

    def test_teacher_gets_tentative_composition_without_claiming_a_lock(self):
        r = dict(target="Bodyguard Jax",locked=False,board={"0.309,0.47":"Jax"},
                 items={"Jax":["hextech gunblade"]})
        meta=rl.team_evidence(r)
        self.assertEqual(meta["observed"],{"Jax":[15]})
        self.assertFalse(meta["locked"])
        self.assertEqual(rl.team_evidence(dict(r,target="private")), {})

    def test_retry_failed_live_batch_individually(self):
        for n in range(1,4):
            self.history.record(f"4-{n}",25,41,7,"Bodyguard Jax",True,{},{},{},[],timestamp=300+n)
        rl.live_tick(self.root,lambda _: (_ for _ in ()).throw(ValueError()))
        for f in (self.root/"live_errors").glob("*.json"):
            rl.atomic(f,dict(error="ValueError",retry=0))
        rl.live_tick(self.root,self.teacher)
        self.assertEqual(len(self.teacher.call_args.args[0]["rounds"]),1)

    def test_teacher_batches_backlog_without_cross_stage_findings(self):
        for n in range(1,6):
            self.history.record(f"4-{n}",25,41,7,"Bodyguard Jax",True,{},{},{},["frontmost"],timestamp=300+n)
        rl.live_tick(self.root,self.teacher)
        rows=self.teacher.call_args.args[0]["rounds"]
        self.assertEqual([r["stage"] for r in rows],["4-1","4-2","4-3","4-4"])
        files=sorted((self.root/"live").glob("*.json"))
        self.assertEqual(len(files),4)
        self.assertEqual([len(json.loads(f.read_text())["findings"]) for f in files],[1,0,0,0])
