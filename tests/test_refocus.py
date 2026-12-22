import json
import unittest
from unittest.mock import patch, Mock

from coach.autoplay import AutoPlayer
from coach.refocus import Refocus


class TestRefocus(unittest.TestCase):
    windows = json.dumps({"windows":[dict(id=42,is_tft_candidate=True,owner="TFTClient-Mac-Shipping")]})

    @patch("coach.refocus.output")
    def test_busy_or_wrong_window(self, output):
        output.side_effect=[self.windows,self.windows,"123",'"HIDIdleTime" = 3000000000']
        self.assertFalse(Refocus().attempt(43))
        self.assertFalse(Refocus().attempt(42))
        self.assertEqual(output.call_count,4)

    @patch.dict("os.environ", TFT_AUTO_REFOCUS="1")
    @patch("coach.refocus.output")
    def test_recovery_waits_for_fresh_scan(self, output):
        output.side_effect=[self.windows,"123",'"HIDIdleTime" = 16000000000',""]
        bot=AutoPlayer()
        bot.set_enabled(True)
        bot._run_input=Mock(return_value=(False,"not frontmost"))
        self.assertFalse(bot.focus_ready(42))
        self.assertFalse(bot.focus_ready(42))
        self.assertEqual(output.call_count,4)
        self.assertIn("unix id is 123",output.call_args.args[-1])
        bot._run_input.return_value=(True,"")
        self.assertFalse(bot.focus_ready(42))
        self.assertTrue(bot.focus_ready(42))
