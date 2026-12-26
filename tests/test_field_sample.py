import json
from pathlib import Path
import tempfile
import unittest
from coach import field_sample as fs, round_learning as rl
from coach.round_history import RoundHistory


class FieldTest(unittest.TestCase):
    def test_visible_only(self):
        frame=fs.collect([(.309,.425),(.365,.565)],{1,4},{(.309,.47):"Jax",(.498,.61):"Ahri"},
                         {1:"Leona",5:"Lux"},[.22,.33],{.22:"Kiếm B.F.",.44:"PRIVATE"},
                         {"Jax":["hand of justice"],"Lux":["blue buff"]})
        self.assertEqual(frame["cells"],{"15":"Jax","2":None})
        self.assertEqual(frame["bench"],{"2":"Leona","5":None})
        self.assertEqual(frame["loose"],["Kiếm B.F.",None])
        self.assertEqual(list(frame["inferred"]),["Jax"])

    def test_lesson_requires_repeated_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"round_learning"
            root.mkdir()
            (root/"since").write_text("0")
            history=RoundHistory(d)
            frame=dict(cells={"1":"Jax","2":"PRIVATE"},bench={"1":"Leona"},loose=["PRIVATE"],inferred={})
            def add(stage,t):
                history.record(stage,65,45,7,"Bodyguard Jax","Bodyguard Jax",{}, {},{},[],timestamp=t,frame=frame)
            add("3-1",110)
            r=history.games[-1]["rounds"][-1]
            self.assertFalse(fs.lesson("3-1",rl.team_evidence(r)))
            add("3-1",112)
            add("3-2",120)
            def teacher(data):
                self.assertNotIn("PRIVATE",json.dumps(data))
                return [dict(stage="3-1",code="formation",confidence="high",reason="untrusted")]
            rl.live_tick(root,teacher)
            examples=list(rl.examples(root))
            self.assertEqual(len(examples),1)
            self.assertIn("Jax",examples[0][1])
            self.assertNotIn("untrusted",str(examples))

    def test_badge_requires_two_edges(self):
        import numpy as np
        mask=np.zeros((80,110),bool)
        mask[43,32:49]=True
        self.assertEqual(fs.badges(mask,60,20),0)
        mask[30:44,32]=True
        self.assertEqual(fs.badges(mask,60,20),1)

    def test_no_duplicate_unit_lesson(self):
        meta=dict(team="Bodyguard Jax",observed={"Jax":[1,2]},inferred_gear={},
                  expected=fs.layouts()["Bodyguard Jax"]["cells"])
        self.assertFalse(fs.lesson("3-1",meta))

    def test_teacher_never_supplies_labels(self):
        from coach import formation_teacher as teacher
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            row=dict(stage="3-2",team="Bodyguard Jax",observed={"Jax":[23]},inferred_gear={},
                     expected=fs.layouts()["Bodyguard Jax"]["cells"])
            with self.assertRaises(ValueError):
                teacher.review(root,10,[row],lambda _:dict(approved=["3-3"],notes={}))
            teacher.review(root,10,[row],lambda _:dict(approved=["3-2"],notes={"3-2":"untrusted answer"}))
            teacher.review(root,10,[dict(row,stage="3-3")],lambda _:dict(approved=["3-3"],notes={"3-3":"same"}))
            examples=list(rl.examples(root))
            self.assertEqual(len(examples),1)
            self.assertIn("Jax hàng 2 cột 1",examples[0][1])
            self.assertNotIn("untrusted",str(examples))
            (root/"formation"/"10-3-3.json").unlink()
            p=root/"formation"/"10-3-2.json"
            data=json.loads(p.read_text())
            data["row"]["observed"]={"Jax":[2]}
            rl.atomic(p,data)
            self.assertEqual(list(rl.examples(root)),[])

    def test_hidden_bench_is_not_an_empty_bench(self):
        row={}
        frame=dict(cells={"1":"Jax"},bench={"2":"Leona"},loose=[],inferred={})
        fs.record(row,frame,1,"Bodyguard Jax",True)
        fs.record(row,dict(frame,bench={}),2,"Bodyguard Jax",True)
        meta=fs.evidence(row["field"])
        self.assertIsNone(meta["bench"])
        self.assertEqual(meta["previous_bench"],{"2":"Leona"})
        self.assertEqual(meta["bench_age"],1)

    def test_magnet_tooltip_is_not_a_combat_banner(self):
        from coach.autoplay import combat_banner
        self.assertTrue(combat_banner([dict(text="Giao Tranh")]))
        self.assertTrue(combat_banner([dict(text="GIAOTRANH",box=[.44,.14,.12,.04])]))
        self.assertFalse(combat_banner([dict(text="Không thể sử dụng trong khi giao tranh",box=[.03,.4,.32,.03])]))
        self.assertFalse(combat_banner([dict(text="Giao tranh",box=[.03,.4,.12,.03])]))

    def test_emblems_are_canonical_not_untrusted_text(self):
        frame=dict(cells={},stable={},team=None,locked=False,bench={},inferred={},time=1,
                   loose=["An Quan Ly","An Quan Ly SECRET","private"])
        self.assertEqual(fs.evidence(frame)["loose"],["manager emblem",None,None])

    def test_trial_balanced_and_distinct(self):
        from finetune.formation_trial import select
        from finetune.continuous import dataset,example,prompt_key,SYSTEM_DECISION
        pool=list(dataset().values())
        rows=[example(f"Vòng {i}-2. Đang thấy A","same") for i in (2,3)]
        chosen=select(pool+rows,{prompt_key(r) for r in rows})
        self.assertEqual(len(chosen),160)
        self.assertEqual(sum(r in chosen for r in rows),1)
        self.assertEqual(sum(r["messages"][0]["content"]==SYSTEM_DECISION for r in chosen),48)
        self.assertEqual(len(set(map(prompt_key,chosen))),160)
        focused=select(pool+rows,{prompt_key(r) for r in rows},repeats=6)
        self.assertEqual(len(focused),160)
        self.assertEqual(sum(r in rows for r in focused),6)
        self.assertEqual(sum(r["messages"][0]["content"]==SYSTEM_DECISION for r in focused),48)
        replay=select(pool+rows,{prompt_key(r) for r in rows},repeats=6,extra_holders=16)
        self.assertEqual(len(replay),160)
        self.assertEqual(sum(r["messages"][0]["content"]==SYSTEM_DECISION for r in replay),64)
