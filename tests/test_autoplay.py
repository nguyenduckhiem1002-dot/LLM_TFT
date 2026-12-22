"""Unit tests for the AutoPlayer action planner (no real input injected)."""

from pathlib import Path
import sys
import unittest
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coach.autoplay import AutoPlayer
from coach.parser import GameState, ShopSlot

ROIS = {
    "shop_1": {"x": 0.25, "y": 0.95, "w": 0.10, "h": 0.045},
    "aug_1": {"x": 0.16, "y": 0.23, "w": 0.22, "h": 0.48},
    "aug_2": {"x": 0.39, "y": 0.23, "w": 0.22, "h": 0.48},
    "aug_3": {"x": 0.62, "y": 0.23, "w": 0.22, "h": 0.48},
}


class TestAutoPlayer(unittest.TestCase):
    def setUp(self) -> None:
        self.ap = AutoPlayer()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.ap._identity_path = Path(directory.name) / "identity.json"
        self.ap.set_enabled(True)
        self.calls = []
        self.ap._run_input = lambda args: (self.calls.append(args) or (True, ""))
        self._p = patch("coach.autoplay.load_rois", return_value=ROIS)
        self._p.start()

    def tearDown(self) -> None:
        self._p.stop()

    def test_disabled_does_nothing(self) -> None:
        self.ap.set_enabled(False)
        st = GameState(screen_mode="planning_or_combat", gold=20)
        self.assertIsNone(self.ap.step(st, {}, None, None, [], 123))
        self.assertEqual(self.calls, [])

    def test_buys_marked_shop_slot(self) -> None:
        st = GameState(screen_mode="planning_or_combat", stage="2-1", gold=10,
                       shop=[ShopSlot(slot=1, name="Jhin", cost=2)])
        extras = {"shop_marks": [{"slot": 1, "name": "Jhin", "mark": "buy", "affordable": True}], "econ": {"action": "save"}}
        full = [{"text": "Chiến Đấu", "box": [0.81, 0.9, 0.06, 0.03]}]
        with patch("coach.autoplay.load_json", return_value={"board_drag": False}):
            act = self.ap.step(st, extras, None, None, full, 123, now=100.0)
        self.assertTrue(act["ok"])
        self.assertEqual(self.calls[0][0], "click")
        self.assertAlmostEqual(float(self.calls[0][4]), 0.30, places=3)

    def test_augment_and_anvil_pick_card_center(self) -> None:
        st = GameState(screen_mode="augment", stage="2-1", augments=["A: x", "B: y", "C: z"])
        act = self.ap.step(st, {}, None, {"plan": {"pick": 2}}, [], 123, now=100.0)
        self.assertIn("Chọn lõi #2", act["action"])
        self.assertAlmostEqual(float(self.calls[0][4]), 0.50, places=3)
        # Repeat within cooldown is skipped
        self.assertIsNone(self.ap.step(st, {}, None, {"plan": {"pick": 2}}, [], 123, now=101.0))

    def test_level_uses_button_or_hotkey(self) -> None:
        st = GameState(screen_mode="planning_or_combat", stage="3-2", level=6, gold=40,
                       shop=[ShopSlot(slot=1, name="Neeko", cost=1)])
        extras = {"shop_marks": [], "econ": {"action": "level", "level_target": 7}}
        fight = [{"text": "Chiến Đấu", "box": [0.81, 0.9, 0.06, 0.03]}]
        with patch("coach.autoplay.load_json", return_value={"board_drag": False}):
            self.ap.step(st, extras, None, None, fight, 123, now=100.0)
        self.assertEqual(self.calls[-1][:2], ["key", "--window-id"])
        self.assertIn("f", self.calls[-1])

        full = fight + [{"text": "Mua XP", "box": [0.1, 0.8, 0.08, 0.04]}]
        with patch("coach.autoplay.load_json", return_value={"board_drag": False}):
            self.ap.step(st, extras, None, None, full, 123, now=102.0)
        self.assertEqual(self.calls[-1][0], "click")
        self.assertAlmostEqual(float(self.calls[-1][6]), 0.82, places=2)

    def test_queue_button_by_full_ocr(self) -> None:
        st = GameState(screen_mode="non_match_or_uncertain")
        full = [
            {"text": "CHƠI QUÁ 180 PHÚT", "box": [0.05, 0.9, 0.1, 0.05]},
            {"text": "NHỚ CHÚ Ý TÌM TRANG BỊ", "box": [0.2, 0.3, 0.2, 0.04]},
            {"text": "CHƠI", "box": [0.78, 0.85, 0.14, 0.08]},
        ]
        act = self.ap.step(st, {}, None, None, full, 123, now=100.0)
        self.assertIn("CHƠI", act["action"])
        self.assertNotIn("180", act["action"])
        self.assertEqual(self.calls[-1][0], "click")
        self.assertAlmostEqual(float(self.calls[-1][4]), 0.85, places=2)

        full2 = [
            {"text": "NHỚ CHÚ Ý TÌM TRANG BỊ", "box": [0.2, 0.3, 0.2, 0.04]},
            {"text": "BẠN HÃY CHUẨN BỊ SẴN SÀNG CHO TRẬN ĐẤU TIẾP THEO TRONG SẢNH", "box": [0.1, 0.5, 0.5, 0.04]},
            {"text": "TÌM TRẬN", "box": [0.4, 0.85, 0.1, 0.05]},
        ]
        act2 = self.ap.step(st, {}, None, None, full2, 123, now=120.0)
        self.assertIn("TÌM TRẬN", act2["action"])
        self.assertAlmostEqual(float(self.calls[-1][4]), 0.45, places=2)

        full3 = [{"text": "CHẤP NHẬN!", "box": [0.45, 0.5, 0.1, 0.04]}]
        act3 = self.ap.step(st, {}, None, None, full3, 123, now=140.0)
        self.assertIn("CHẤP NHẬN!", act3["action"])

    def test_non_frontmost_failure_caps_retries(self) -> None:
        self.ap._run_input = lambda args: (False, "input failed")
        st = GameState(screen_mode="non_match_or_uncertain")
        full = [{"text": "CHƠI", "box": [0.78, 0.85, 0.14, 0.08]}]
        for i in range(3):
            self.ap.step(st, {}, None, None, full, 123, now=100.0 + i * 5)
        self.assertIsNone(self.ap.step(st, {}, None, None, full, 123, now=120.0))

    def test_transient_permission_error_does_not_cap_retries(self) -> None:
        self.ap._run_input = lambda args: (False, "Accessibility permission not granted")
        st = GameState(screen_mode="non_match_or_uncertain")
        full = [{"text": "CHƠI", "box": [0.78, 0.85, 0.14, 0.08]}]
        for i in range(5):
            self.assertIsNotNone(self.ap.step(st, {}, None, None, full, 123, now=100.0 + i * 5))


if __name__ == "__main__":
    unittest.main()
