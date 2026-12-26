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
        old=dict(loss=.3,decision_loss=.4,correct=2,valid=4,checks=[
            dict(task="plan",metrics=dict(primary_match=1,valid_schema=1,carry_match=1)),
            dict(task="action",metrics=dict(primary_match=0,valid_schema=1))])
        new=dict(old,checks=list(reversed(old['checks'])))
        self.assertFalse(passes(old,new))
        new['checks']=[dict(task='plan',metrics=dict(primary_match=0,valid_schema=1,carry_match=1)),
                       dict(task='action',metrics=dict(primary_match=1,valid_schema=1))]
        self.assertFalse(passes(old,new))
        self.assertTrue(passes(old,old))
