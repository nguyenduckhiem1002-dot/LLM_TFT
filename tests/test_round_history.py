from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from coach.round_history import RoundHistory
from coach.parser import GameState, parse_ocr_to_state


class Timeline(unittest.TestCase):
    def test_partial_next_game_and_restart(self):
        with TemporaryDirectory() as d:
            h=RoundHistory(d)
            def add(stage,ts,actions,place=None):
                h.record(stage,19,35,6,"Annie",True,{}, {},{},actions,place,ts)
            add('4-2',100,['Roll'])
            add('4-2',102,['Roll','Roll'])
            add('4-2',103,['Roll','Roll'],6)
            add('4-2',104,[])
            self.assertEqual(h.games[0]['rounds'][0]['actions'],['Roll','Roll'])
            self.assertEqual(h.games[0]['rounds'][0]['hp'],0)
            add('3-2',10000,['Mua'])
            self.assertEqual(len(RoundHistory(Path(d)).games),2)
            self.assertEqual(h.games[-1]['rounds'][0]['stage'],'3-2')

    def test_misread_round_does_not_reset_hp(self):
        prev=GameState(stage='4-2',hp=19,level=6,locked_comp='Annie',screen_mode='planning_or_combat')
        for stage in ['4-9','4-2','4-1','4-2']:
            prev=parse_ocr_to_state({'rois':{'stage':{'text':stage}}},prev)
            self.assertEqual((prev.stage,prev.hp,prev.locked_comp),('4-2',19,'Annie'))
