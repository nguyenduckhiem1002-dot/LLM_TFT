import json
import os
from pathlib import Path
import runpy
from contextlib import chdir
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import requests


class ShopTests(unittest.TestCase):
    def test_unchanged_frames_do_not_write_images_but_rolls_keep_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)/'.runtime'
            root.mkdir()
            (root/'rounds.json').write_text('[{"start":1}]')
            capture = root/'latest_capture.png'
            stamps = iter([1,2,3,4])
            def next_frame(_):
                stamp = next(stamps)
                Image.new('RGB',(100,100), 'red').save(capture)
                os.utime(capture, (stamp,stamp))
            actions = iter(['Mua','Mua','Roll (giữ 0v)',None])
            def get(url,timeout):
                if url.endswith('/autoplay'):
                    action=next(actions)
                    data=dict(enabled=bool(action),log=[action])
                else:
                    data=dict(state={},top_comps=[],tracker=dict(owned={}),shop_marks=[])
                response=requests.Response()
                response._content=json.dumps(data).encode()
                return response
            with patch('sys.argv',['session_shop','1','9999999999','99']), patch('time.sleep',side_effect=next_frame), patch('requests.Session') as client:
                client.return_value.get.side_effect=get
                with chdir(directory):
                    runpy.run_module('coach.session_shop',run_name='__main__')
            out=root/'shop-watch-1'
            rows=[json.loads(line) for line in (out/'actions.jsonl').read_text().splitlines()]
            self.assertEqual([r['frame'] for r in rows],[1000000000,3000000000])
            self.assertEqual({f.stem for f in out.glob('*.jpg')},{'1000000000','3000000000'})


class IdleTests(unittest.TestCase):
    def test_lazy_mode_reuses_one_server_and_releases_after_idle(self):
        from coach.lazy_mlx import ManagedMLX
        with patch('subprocess.Popen') as launch, patch('threading.Timer') as timer:
            proc = launch.return_value
            proc.poll.return_value = None
            manager = ManagedMLX(['server'],lambda: True)
            self.assertFalse(manager.running())
            with manager.request():
                self.assertTrue(manager.running())
            with manager.request():
                pass
            self.assertEqual(launch.call_count,1)
            timer.call_args.args[1]()
            self.assertFalse(manager.running())
            proc.terminate.assert_called_once()

    def test_failed_loading_releases_child(self):
        from coach.lazy_mlx import ManagedMLX
        with patch('subprocess.Popen') as launch:
            launch.return_value.poll.return_value=None
            def fail():
                raise RuntimeError('failed')
            manager=ManagedMLX(['server'],fail)
            with self.assertRaises(RuntimeError), manager.request():
                self.fail('should not dispatch')
            self.assertFalse(manager.running())
            launch.return_value.terminate.assert_called_once()


class WindowTests(unittest.TestCase):
    def test_new_single_game_forgets_old_tft_window_after_relaunch(self):
        from coach import server
        s=server.SessionStore()
        s.window_id=132
        with patch.object(server,'SESSION',s), patch.dict(os.environ,TFT_SINGLE_GAME='1'):
            server.api_new_game()
            self.assertIsNone(s.window_id)

    def test_single_game_never_picks_an_ambiguous_window(self):
        from coach import server
        other=dict(is_tft_candidate=True,owner='League of Legends',id=5)
        tft=dict(is_tft_candidate=True,owner='TFTClient-Mac-Shipping',id=1654)
        with patch.dict(os.environ,TFT_SINGLE_GAME='1'):
            self.assertEqual(server._auto_window_id([other,tft]),1654)
            self.assertIsNone(server._auto_window_id([other]))
            self.assertIsNone(server._auto_window_id([tft,dict(tft,id=42)]))
