import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from finetune import continuous as c, prepare_data as p
from coach import round_learning as rl


class Guard(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_no_evidence_no_promotion(self):
        (self.root/'0000010_adapters.safetensors').write_bytes(b'x')
        for losses in ({}, {1:.2}, {10:.1}, {1:.2,10:float('nan')}):
            self.assertFalse(c.select_best_checkpoint(self.root, losses)['accepted'])

    def test_frozen(self):
        rows = [c.example(f'Trên sân: {i}', 'old') for i in range(30)]
        _, val, test = p.fixed_split(rows, self.root)
        more = [c.example(f'Trên sàn: {i}', 'new') for i in range(60)]
        train, v, t = p.fixed_split(more, self.root)
        self.assertEqual((val,test),(v,t))
        self.assertEqual(len(train),54)
        (self.root/'test.jsonl').write_text('')
        with self.assertRaises(ValueError):
            p.fixed_split(more,self.root)

    def test_replay(self):
        rows = c.dataset()
        decisions = [json.loads(r['messages'][-1]['content'].split('</think>')[-1])
                     for r in rows.values() if r['messages'][0]['content']==p.SYSTEM_DECISION]
        self.assertGreater(len(decisions),100)
        self.assertTrue(all(any(k in d for d in decisions) for k in ('pick','holder','front','action')))
        self.assertFalse(any('Trên sân:' in q for q in rows))

    def test_watch_and_test_gate(self):
        def train(cmd, **kwargs):
            path = Path(cmd[cmd.index('--adapter-path')+1])
            path.mkdir()
            (path/'0000010_adapters.safetensors').write_bytes(b'a')
            return type('Log',(),dict(stdout='1 val 0.3\n10 val 0.2\n'))
        short = {'roll': 1}
        with patch.object(c,'RUNS',self.root), patch.object(c,'learning_status') as status, \
             patch.object(c.subprocess,'run',side_effect=train) as runner, \
             patch.object(c,'action_shortage',side_effect=lambda _: short), \
             patch.object(c,'score',side_effect=[dict(loss=.2,decision_loss=.2,valid=4,correct=4),dict(loss=.3,decision_loss=.2,valid=4,correct=4)]):
            status.return_value={'batch':0}
            c.run(10,1,watch=True)
            runner.assert_not_called()
            status.return_value={'batch':1}
            c.run(10,1,watch=True)
            runner.assert_not_called()
            self.assertEqual(json.loads((self.root/'status.json').read_text())['phase'],'insufficient_data')
            short = {}
            c.run(10,1,watch=True)
            self.assertIn('last_rejected',json.loads((self.root/'latest.json').read_text()))

    def test_attempts(self):
        for i in range(100):
            rl.atomic(self.root/'attempts'/f'{100+i}.json',dict(version='a' if i<50 else 'b',
                      assisted=i<5,placement=1 if i<60 else 6,gold=35))
        s=rl.performance(self.root)
        self.assertEqual((s['autonomous'],s['top4'],s['stranded']),(95,55,40))
        self.assertTrue(s['rate_targets_met'])
        self.assertEqual(s['versions']['previous']['version'],'a')

    def test_verified_decision_from_round(self):
        from finetune.replay import corrections
        rl.atomic(self.root/'strategy.json', [['4-1','roll',dict(hp=19,gold=32,level=7,reserve=10)],
                                               ['4-3','craft',dict(hp=25,gold=33,level=6)]])
        rows=list(corrections(self.root))
        self.assertEqual(len(rows),1)
        self.assertIn('32',rows[0]['messages'][1]['content'])
        self.assertEqual(c.answer(rows[0]['messages'][-1]['content']),{'action':'roll'})

    def test_live_late_and_ledger(self):
        from coach.round_history import RoundHistory
        h=RoundHistory(self.root)
        root=self.root/'round_learning'
        root.mkdir()
        (root/'since').write_text('0')
        def record(stage,ts,rank=None):
            h.record(stage,20,35,7,None,None,{},{},{},['frontmost'],rank,ts)
        record('1-2',100)
        record('4-1',101,5)
        record('1-2',500)
        rl.tick(root,lambda data:[])
        rl.live_tick(root,lambda data:[dict(stage='1-2',code='focus',confidence='high',reason='focus')])
        rl.tick(root,lambda data:[])
        self.assertEqual(rl.status(root)['verified_examples'],1)
        self.assertEqual(rl.performance(root)['autonomous'],1)
        self.assertTrue(h.mark_assisted(100))
        self.assertEqual(rl.performance(root)['autonomous'],0)
        self.assertEqual(rl.performance(root)['attempts'],2)

    def test_bad_json_blocks_promotion(self):
        from finetune.score import passes, valid_shape
        baseline=dict(loss=.3,decision_loss=.4,json_valid_rate=1.0,checks=[
            dict(task='action',gold_action=a,pred_action=a,metrics=dict(primary_match=1))
            for a in ('save','level','roll') for _ in range(50)])
        self.assertTrue(passes(baseline,baseline))
        for field in [dict(json_valid_rate=.98),dict(checks=[]),dict(loss=float('nan'))]:
            self.assertFalse(passes(baseline,dict(baseline,**field)))
        self.assertFalse(valid_shape(dict(pick=True),dict(pick=1)))
        self.assertFalse(valid_shape(dict(action='spam'),dict(action='save')))
