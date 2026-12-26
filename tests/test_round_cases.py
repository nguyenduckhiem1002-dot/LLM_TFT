import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from finetune.round_cases import cases


class RoundCases(unittest.TestCase):
    def test_audit_pairs_only_same_game_and_stage(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            live=p/'live'
            live.mkdir()
            drag='Thử lắp Giáp Lưới → Nasus'
            game=dict(start=100,placement=8,assisted=True,rounds=[
                dict(stage='4-1',actions=[drag,drag],plans=[[76,42,7,'save','equip']]),
                dict(stage='4-2',hp0=32,gold0=52,plans=[[32,52,7,'roll','idle']])])
            (p/'100.json').write_text(json.dumps(game))
            (live/'100-4-1.json').write_text(json.dumps(dict(findings=[
                dict(stage='4-1',code='craft'),dict(stage='4-2',code='roll')])))
            first,last=cases(p,live)
            self.assertEqual(first['repeated_attempts'],{drag:2})
            self.assertEqual(first['next_observed']['hp0'],32)
            self.assertEqual(first['findings'],[dict(stage='4-1',code='craft')])
            self.assertTrue(first['assisted'] and first['review_only'])
            self.assertEqual(last['pressure_indices'],[0])
            self.assertIsNone(last['next_observed'])
            self.assertIsNone(last['findings'])
