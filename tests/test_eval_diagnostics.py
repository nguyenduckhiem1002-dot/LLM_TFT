import json
import unittest
from finetune.eval_model import diagnostics


class Diagnostics(unittest.TestCase):
    def test_plan(self):
        ref = dict(action="save", carry="Ekko", front=["A","B"], buy=[],
                   items={"A":["X","Y"]})
        messages = [{"content":json.dumps(ref)}]
        out = dict(ref,action="roll",front=["B","A"],items={"B":["X","Y"]})
        task, scores = diagnostics(messages, json.dumps(out))
        self.assertEqual(task,"plan")
        self.assertEqual(scores["primary_match"],0)
        self.assertEqual(scores["front_f1"],1)
        self.assertEqual(scores["items_f1"],0)
        self.assertNotIn("buy_f1",scores)

    def test_malformed(self):
        messages = [{"content":'{"pick":1}'}]
        for output in ('{} {"pick":1}', '{"pick":true}', '{"pick":1,"other":2}',
                       '{"pick":3,"pick":1}', 'missing'):
            _, scores = diagnostics(messages,output)
            self.assertEqual(scores["valid_schema"],0)
            self.assertEqual(scores["primary_match"],0)
        self.assertEqual(diagnostics(messages,'<think>x</think>{"pick":1}')[1]["primary_match"],1)

    def test_knowledge(self):
        self.assertEqual(diagnostics([{"content":"Giữ vàng"}],"giữ vàng"),
                         ("knowledge",{"word_f1":1.0}))

    def test_legacy_item_format_excluded(self):
        ref = dict(action="save",items={"A":"X"})
        self.assertEqual(diagnostics([{"content":json.dumps(ref)}],json.dumps(ref))[0],"excluded")

    def test_different_errors_cannot_cancel(self):
        from finetune.score import passes
        def report(wrong):
            return dict(loss=.3,decision_loss=.4,json_valid_rate=1.0,checks=[
                dict(task="action",gold_action=a,pred_action="none" if a==wrong else a,
                     metrics=dict(primary_match=int(a!=wrong),valid_schema=1))
                for a in ("save","level","roll") for _ in range(50)])
        old=report("roll")
        self.assertFalse(passes(old,dict(old,checks=list(reversed(old['checks'])))))
        # Fixing one action by breaking another leaves the average unchanged but is not proven safe.
        self.assertFalse(passes(report("roll"),dict(report("save"))))
        self.assertTrue(passes(old,old))
