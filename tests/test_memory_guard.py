import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from coach import timed_session as session


class MemoryTests(unittest.TestCase):
    def test_footprint_uses_top_mem_not_resident_or_compressed(self):
        from coach.memory_guard import footprint_mib
        raw = 'PID COMMAND MEM CMPRS\n12 TFT 22G 9142M\n'
        self.assertEqual(footprint_mib(raw, 12), 22528)
        self.assertEqual(footprint_mib('PID MEM\n2 1315M\n', 2), 1315)
        self.assertEqual(footprint_mib('PID MEM\n2 2.5G+\n', 2), 2560)
        self.assertIsNone(footprint_mib(raw, 1))

    def test_pressure_or_large_client_blocks_next_queue(self):
        from coach.memory_guard import over_budget
        self.assertTrue(over_budget(22528, 16384, 1))
        self.assertTrue(over_budget(10240, 16384, 1))
        self.assertTrue(over_budget(3500, 16384, 2))
        self.assertTrue(over_budget(3500, 16384, 4))
        self.assertFalse(over_budget(3500, 16384, 1))
        self.assertFalse(over_budget(10240, 32768, 1))

    def test_session_holds_start_until_game_memory_recovers(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'rounds.json').write_text(json.dumps([dict(start=101,rounds=[dict(stage='5-2')],placement=3)]))
            folder=root/'session-99'
            phases=[]
            def sleep(seconds):
                phases.append(json.loads((folder/'status.json').read_text())['mode'])
                if len(phases)==2:
                    (folder/'STOP').touch()
            with (
                patch.object(session, 'RUNTIME', root),
                patch.object(session, 'screen', return_value=(1, ('start', .87, .91), True)),
                patch.object(session, 'api', return_value=dict(enabled=False, last_action='')),
                patch.object(session, 'native', return_value={'ok':True}) as click,
                patch.object(session.subprocess, 'Popen'),
                patch.object(session.time, 'sleep', side_effect=sleep),
                patch.object(session, 'memory_sample', side_effect=[dict(blocked=True), dict(blocked=False)]),
            ):
                session.run(9999999999,99,ranked=True,games_limit=2)
            self.assertEqual(phases,['memory_pause','lobby'])
            self.assertEqual(click.call_count,1)

    def test_unavailable_or_ambiguous_mac_client_never_opens_queue(self):
        from coach import memory_guard
        with patch.object(memory_guard.sys, 'platform', 'darwin'):
            with patch.object(memory_guard, '_read', return_value='12\n13'):
                self.assertTrue(memory_guard.memory_sample()['blocked'])
            with patch.object(memory_guard, '_read', side_effect=['12', '17179869184', '1', 'PID MEM\n12 7G']):
                sample = memory_guard.memory_sample()
                self.assertEqual(sample['game_mib'], 7168)
                self.assertFalse(sample['blocked'])
