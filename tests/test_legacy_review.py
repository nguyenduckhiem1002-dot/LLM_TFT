import unittest
from finetune import legacy_review as lr


class LegacyReview(unittest.TestCase):
    def test_reject_invalid_reply(self):
        for reply in ('{}','{"approved":[1,1]}','{"approved":[99]}','{"approved":[true]}'):
            with self.assertRaises(ValueError):
                lr.check(reply, {1,2})
        self.assertEqual(lr.check('{"approved":[1]}',{1,2}),[1])

    def test_local_veto(self):
        self.assertTrue(lr.safe(["2-3",4,2,10,14,90,4,"save"]))
        for sample in [["4-5",8,4,68,46,9,8,"save"],["3-1",7,4,36,55,60,7,"level"],
                       ["4-3",7,4,60,0,25,7,"roll"],["2-3",4,2,10,14,90,4,"level"]]:
            self.assertFalse(lr.safe(sample))

    def test_review_is_bound_to_batch_and_source(self):
        import tempfile
        from pathlib import Path
        from finetune.replay import decision
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            prompt=("Kế hoạch vòng chuẩn bị: x\nVòng 2-3. Level 4 (XP 2/10), vàng 14, máu 90, ra sân tối đa 4."
                    "\nĐội: x.\nTrên sân: chưa rõ.\nHàng chờ: trống.\nĐồ chờ: không có.")
            row=decision(prompt,"private",dict(lr.SCHEMA,items={"A":"X (Gậy+Gậy)"}))
            lr.write_jsonl(root/'source.jsonl',[row,row])
            rows,groups=lr.snapshot(root/'source.jsonl')
            self.assertEqual(rows[0]["plan"]["items"],{"A":["X"]})
            self.assertEqual(len(groups),1)
            self.assertEqual(lr.approved_pool(root,[]),[])
            key,_,_=next(lr.batches(groups))
            lr.atomic(root/'reviews'/(key+'.json'),dict(approved=[1]))
            self.assertEqual(lr.approved_pool(root,[]),[])
            lr.finalize(root,[])
            pool=lr.approved_pool(root,[])
            self.assertEqual(len(pool),1)
            self.assertNotIn("private",str(pool))
            self.assertNotIn("items",str(pool))
            (root/'approved.jsonl').write_text('tamper')
            with self.assertRaises(ValueError):
                lr.approved_pool(root,[])
            lr.finalize(root,[row])
            self.assertEqual(lr.approved_pool(root,[row]),[])

    def test_replay_cap_and_rotation(self):
        from finetune.continuous import mix_legacy, example
        from finetune.replay import decision
        train=[example(str(i),"answer") for i in range(70)]
        pool=[decision(str(i+70),"ok",dict(action="save")) for i in range(60)]
        a=mix_legacy(train,[],pool,0)
        b=mix_legacy(train,[],pool,1)
        self.assertEqual(len(a),100)
        self.assertFalse(set(map(lr.prompt_key,a[70:])) & set(map(lr.prompt_key,b[70:])))
        self.assertNotIn(pool[0],mix_legacy(train,[pool[0]],pool,0))

    def test_never_load_raw_plans(self):
        from finetune.prepare_data import training_record
        from finetune.replay import decision
        raw=decision("Trên sân: chưa rõ.","raw",dict(lr.SCHEMA,items={"A":"X"},reserve=20))
        with self.assertRaises(ValueError):
            training_record(raw)
        clean=decision("Trên sân: A.","ok",dict(action="save"))
        self.assertEqual(training_record(clean)["messages"][1]["content"],"Trên sàn: A.")

    def test_conflicts_and_incomplete_review_are_blocked(self):
        import tempfile
        from pathlib import Path
        from finetune.replay import decision
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            prompt=("Kế hoạch vòng chuẩn bị: x\nVòng 2-3. Level 4 (XP 2/10), vàng 14, máu 90, ra sân tối đa 4."
                    "\nĐội: x.\nTrên sân: chưa rõ.\nHàng chờ: trống.\nĐồ chờ: không có.")
            lr.write_jsonl(root/'source.jsonl',[decision(prompt,"",dict(lr.SCHEMA,action=a))
                                               for a in ("save","roll")])
            with self.assertRaises(FileNotFoundError):
                lr.finalize(root,[])
            key,_,_=next(lr.batches(lr.snapshot(root/'source.jsonl')[1]))
            lr.atomic(root/'reviews'/(key+'.json'),dict(approved=[1,2]))
            self.assertEqual(lr.finalize(root,[])['verdicts'],{'conflict':2})
            self.assertEqual(lr.approved_pool(root,[]),[])
