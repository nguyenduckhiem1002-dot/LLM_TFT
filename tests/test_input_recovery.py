"""Regression tests using synthetic scans only. No input events are sent."""
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from coach import server
from coach.autoplay import AutoPlayer
from coach.parser import GameState, parse_ocr_to_state


PANEL = [{"text": "Draven", "box": [.88, .349, .03, .01]},
         {"text": "750 / 750", "box": [.91, .369, .05, .01]}]


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.bot = AutoPlayer()
        self.bot.set_enabled(True)
        self.bot._run_input = Mock(return_value=(True, ""))
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.bot._identity_path = Path(folder.name) / "ids"
        self.state = GameState(screen_mode="planning_or_combat", stage="4-1", level=6,
                               gold=109, hp=29)

    def play(self, action, lines=None, now=100):
        extras = {"econ": {"action": action, "rolls": 1}}
        return self.bot.step(self.state, extras, None, None, lines or [], 123, now=now)

    def test_focus_pauses_and_requires_new_scan(self):
        self.bot._slot_check = {"kind": "sell"}
        self.bot._run_input.return_value = (False, "not frontmost")
        for _ in range(8):
            self.assertFalse(self.bot.focus_ready(123))
        self.assertIsNone(self.bot._slot_check)
        self.assertEqual(len(self.bot.log), 1)
        self.bot._run_input.return_value = (True, "")
        self.assertFalse(self.bot.focus_ready(123))
        self.assertTrue(self.bot.focus_ready(123))
        self.assertTrue(all(c.args[0][0] == "focus" for c in self.bot._run_input.call_args_list))

    def test_lost_focus_does_not_spend_action_budget(self):
        self.bot._run_input.return_value = (False, "not frontmost")
        for action in ["level", "roll"]:
            self.assertFalse(self.play(action)["ok"])
        self.assertFalse(self.bot._xp_budget or self.bot._roll_budget)

    def test_missing_numbers_do_not_trigger_spending(self):
        for field in ("hp_fresh", "gold_fresh"):
            setattr(self.state, field, False)
            for action in ["level", "roll"]:
                self.assertFalse(self.play(action)["ok"])
            setattr(self.state, field, True)
        self.bot._run_input.assert_not_called()

    def test_panel_masks_hp_and_dismisses_once(self):
        rois = {"stage": {"text": "4-1"}, "gold": {"text": "0"},
                "full": {"lines": PANEL}, "hp_panel": {"text": "75"}}
        server._recover_small_hp(None, rois)
        self.state = parse_ocr_to_state({"rois": rois}, self.state)
        self.assertEqual((self.state.hp, self.state.hp_fresh), (29, False))
        self.assertEqual((self.state.gold, self.state.gold_fresh), (0, True))
        self.play("level", PANEL)
        self.play("level", PANEL, 101)
        self.bot._run_input.assert_called_once_with(["click","--button","right","--window-id","123",
                                                     "--nx","0.7600","--ny","0.5500"])
        rois.update(hp_panel={"text": "13"}, full={"lines": []})
        fresh = parse_ocr_to_state({"rois": rois}, self.state)
        self.assertEqual((fresh.hp, fresh.hp_fresh), (13, True))
        self.assertNotEqual(self.state.fingerprint(), fresh.fingerprint())

    def test_deselect_does_not_replay_shop_or_escape(self):
        self.bot._click(123,.5,.912,"Về sân nhà","home",0)
        self.bot._run_input.reset_mock()
        self.play("roll",[{"text":"Bán được 2 vàng","box":[.4,.9,.1,.01]}])
        self.bot._run_input.assert_called_once_with(["click","--button","right","--window-id","123",
                                                     "--nx","0.7600","--ny","0.5500"])

    def test_never_touch_settings_after_dismissal(self):
        self.state.hp_fresh = False
        self.play("save",PANEL)
        self.bot._run_input.reset_mock()
        self.play("save",[{"text":"Cài đặt Âm thanh Đồ họa"}],101)
        self.bot._run_input.assert_not_called()

    def test_no_left_click_on_gear(self):
        for method in (self.bot._click, self.bot._double_click):
            self.assertFalse(method(123,.889,.058,"OCR","gear",100)["ok"])
        self.bot._run_input.assert_not_called()

    def verify(self, lines):
        return self.bot._manage_roster(123, self.state, {}, lines, None, {1}, False, False, 100)

    def begin_swap(self):
        self.bot._check_slot(123, "verify", 1, pos=(.5, .4), incoming="Draven", outgoing="Jax")

    def test_late_panel_never_repeats_drag(self):
        self.begin_swap()
        self.assertFalse(self.verify([])["ok"])
        self.assertTrue(self.verify(PANEL)["ok"])
        self.assertEqual(self.bot._board_names[(.5, .4)], "Draven")
        self.assertNotIn(1, self.bot._bench_names)
        self.assertTrue(all(c.args[0][0] == "click" for c in self.bot._run_input.call_args_list))

    def test_blank_panel_has_bounded_retry(self):
        self.begin_swap()
        for _ in range(3):
            result = self.verify([])
        self.assertFalse(result["ok"])
        self.assertIn("tên trống", result["error"])
        self.assertIsNone(self.bot._slot_check)
        self.assertEqual(self.bot._run_input.call_count, 2)
        self.assertFalse(self.bot._board_names)

    def test_wrong_name_cannot_confirm(self):
        self.begin_swap()
        result = self.verify([dict(PANEL[0], text="Jax"), PANEL[1]])
        self.assertFalse(result["ok"])
        self.assertIn("Jax", result["error"])
        self.assertIsNone(self.bot._slot_check)

    @patch.object(server, "_run_vision")
    def test_timeout_recaptures_before_ocr(self, vision):
        vision.side_effect = [{}, subprocess.TimeoutExpired("ocr", 4), {}, {"rois": {}}]
        self.assertEqual(server._capture_ocr(123, "test.png", "full"), {"rois": {}})
        self.assertEqual([c.args[0][0] for c in vision.call_args_list],
                         ["capture", "ocr", "capture", "ocr"])

    @patch.object(server, "_run_vision")
    def test_second_timeout_drops_frame(self, vision):
        vision.side_effect = [{}, subprocess.TimeoutExpired("ocr", 4)] * 2
        with self.assertRaises(server.HTTPException) as exc:
            server._capture_ocr(123, "test.png", "full")
        self.assertEqual(exc.exception.status_code, 504)

    def test_no_repeated_xp_until_response(self):
        self.assertTrue(self.play("level")["ok"])
        self.assertFalse(self.play("level", now=101)["ok"])
        self.assertTrue(self.play("level", now=102)["ok"])
        self.assertFalse(self.play("level", now=105)["ok"])
        self.assertEqual(self.bot._run_input.call_count, 2)
        self.state.xp = "4/36"
        self.assertTrue(self.play("level", now=106)["ok"])

    @patch("coach.autoplay.time.sleep")
    def test_roll_waits_for_fresh_gold(self, sleep):
        self.assertTrue(self.play("roll")["ok"])
        self.state.gold -= 2
        self.state.gold_fresh = False
        self.assertFalse(self.play("roll", now=100.5)["ok"])
        self.assertIsNotNone(self.bot._pending_econ)
        self.state.gold_fresh = True
        self.assertTrue(self.play("roll", now=101)["ok"])
        self.assertEqual(self.bot._pending_econ["attempts"], 1)

    def test_hp_outlier_requires_second_scan(self):
        self.state.hp = 95
        rois = {"stage": {"text": "4-1"}, "gold": {"text": "10"}, "hp_panel": {"text": "5"}}
        first = parse_ocr_to_state({"rois": rois}, self.state)
        self.assertEqual((first.hp, first.hp_fresh), (95, False))
        second = parse_ocr_to_state({"rois": rois}, first)
        self.assertEqual((second.hp, second.hp_fresh), (5, True))
        rois["hp_panel"]["text"] = "95"
        recovered = parse_ocr_to_state({"rois": rois}, first)
        self.assertEqual((recovered.hp, recovered.hp_fresh), (95, True))

    def test_regular_opening_does_not_drag_empty_bench(self):
        rois = {"stage": {"text": "1-2"}}
        self.state = parse_ocr_to_state({"rois": rois})
        self.assertEqual(self.state.screen_mode, "opening")
        self.play("save")
        self.bot._run_input.assert_not_called()
        rois["full"] = {"lines": [{"text": "Hướng dẫn kéo tướng"}]}
        self.assertEqual(parse_ocr_to_state({"rois": rois}).screen_mode, "tutorial")

    def test_yunara_panel_with_missing_slash(self):
        lines = [dict(PANEL[0], text="Yunara"), dict(PANEL[1], text="0 600")]
        self.assertEqual(self.bot._panel_name(lines), "Yunara")

    def test_coin_mistaken_for_eight(self):
        from PIL import Image
        path = self.bot._identity_path.with_suffix(".png")
        im = Image.new("RGB", (1280, 752))
        im.paste("white", (640, 628, 646, 632))
        im.save(path)
        rois = {"gold": {"text": "87"}, "level_xp": {"text": "Cấp 4"}}
        server._recover_small_gold(path, rois)
        self.assertEqual(rois["gold"]["text"], "7")
        im.paste("white", (637, 628, 639, 632))
        im.save(path)
        rois["gold"] = {"text": "87"}
        server._recover_small_gold(path, rois)
        self.assertEqual(rois["gold"]["text"], "87")

    def test_damage_total_is_not_hp(self):
        rois = {"hp_panel": {"text": "Sát Thương Gây Ra", "lines": [
            {"text": "99", "box": [.46, .48, .1, .025]},
            {"text": "89", "box": [.46, .06, .1, .025]}]}}
        server._recover_small_hp(None, rois)
        self.assertEqual([x["text"] for x in rois["hp_panel"]["lines"]], ["89"])

    def test_gold_ring_distinct_from_solid_light(self):
        from PIL import Image, ImageDraw
        path = self.bot._identity_path.with_suffix(".png")
        img = Image.new("RGB", (1280, 752), (50, 70, 90))
        draw = ImageDraw.Draw(img)
        draw.ellipse((336, 146, 384, 194), outline=(250, 198, 50), width=5)
        draw.rectangle((358, 164, 362, 174), fill=(255, 227, 66))
        draw.ellipse((560, 200, 620, 260), fill=(250, 212, 72))
        img.save(path)
        found = self.bot.detect_gold_orbs(path)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0][0], .281, delta=.01)
        self.assertAlmostEqual(found[0][1], .226, delta=.01)
        draw.rectangle((330, 135, 390, 200), fill="black")
        img.save(path)
        self.assertEqual(self.bot.detect_gold_orbs(path), [])

    def test_replay_gold_orb_and_missing_digits(self):
        import json
        root = Path(__file__).resolve().parents[1] / ".runtime/trial22"
        if not (root / "events").exists():
            self.skipTest("Local trial unavailable")
        for t, visible in [(1797902513312, True), (1797902894451, True),
                           (1797902913139, False), (1797902917126, False)]:
            points = self.bot.safe_treasure_orbs(root / f"{t}.jpg")
            self.assertEqual(any(abs(x-.28)<.015 and abs(y-.225)<.015 for x,y in points), visible)
        for line in (root / "events").read_text().splitlines():
            t, stage, mode, _, _, _, fresh, *_ = json.loads(line)
            if stage in ("1-3", "2-1") and mode == "planning_or_combat" and not fresh:
                rois = {"level_xp": {"text": "Cấp 3"}, "gold": {"text": ""}}
                server._recover_small_gold(root / f"{t}.jpg", rois)
                self.assertEqual(rois["gold"]["text"], "2" if stage == "1-3" else "9")

    def test_single_game_stops_at_placement(self):
        from types import SimpleNamespace
        import os
        session = SimpleNamespace(autoplay=self.bot, window_id=123, state=self.state,
                                  game_ops=["XP"], placement_logged=False)
        result = {"rois": {"full": {"lines": [{"text": "Hạng 6"}]}}}
        with patch.dict(os.environ, {"TFT_SINGLE_GAME": "1"}), patch.object(server, "SESSION", session), \
                patch.object(server, "LATEST_CAPTURE_PATH", self.bot._identity_path), \
                patch.object(server, "record_rl_game"), patch.object(server, "HISTORY"), \
                patch.object(self.bot, "step") as step:
            server._autoplay_step(result, {})
            self.assertFalse(self.bot.enabled)
            step.assert_not_called()

    def test_four_item_cards_follow_label_centers(self):
        lines = [dict(text="Chọn Một", box=[.45,.78,.10,.02])]
        for x, text in zip((.312,.437,.563,.688),
                           ("Đao Chớp","Chùy Bạch Ngân","Thần Bùa Tiến Công","Giáp Tay Seeker")):
            lines.append(dict(text=text, box=[x-.04,.91,.08,.02]))
        state = parse_ocr_to_state({"rois":{"full":{"lines":lines}}})
        self.assertEqual(state.screen_mode, "item_anvil")
        self.assertEqual(len(state.anvil_items), 4)
        for pick, cx in [(1,.312),(4,.688)]:
            extra = {"item_advice":{"anvil_pick":{"pick":pick}}}
            self.bot.step(state, extra, None, None, lines, 123, now=100+pick*3)
            self.assertAlmostEqual(float(self.bot._run_input.call_args.args[0][4]),cx)
        lines[0]["box"][1] = .18
        state = parse_ocr_to_state({"rois":{"full":{"lines":lines}}})
        self.assertNotEqual(state.screen_mode, "item_anvil")

    @patch("coach.autoplay.package_icon", side_effect=lambda p,i: i==8)
    def test_package_requires_current_tooltip_and_free_slot(self, icon):
        lines = [dict(text="Gói Trang Bị Thành", box=[.8,.66,.10,.02]),
                 dict(text="Kéo vào Cửa Hàng để mở ra Kho Vũ Khí", box=[.76,.73,.15,.02])]
        for reading, elapsed, occupied, drag in [
                ([],1,False,False), (lines,6,False,False), (lines,1,True,False),
                (lines,1,False,True)]:
            self.bot._package_checks.clear()
            self.bot._run_input.reset_mock()
            self.bot._check_package(123, [], "frame", set(range(8)), 100)
            self.bot._check_package(123, reading, "frame", set(range(9 if occupied else 8)), 100+elapsed)
            inputs = [c.args[0][0] for c in self.bot._run_input.call_args_list]
            self.assertEqual(inputs, ["click","drag"] if drag else ["click"])

    def test_full_message_with_eight_bars_checks_surplus(self):
        self.bot._bench_full_stage = self.state.stage
        self.bot._bench_names = {2:"Lillia"}
        with patch("coach.autoplay.load_json",return_value={"Lillia":1}):
            self.bot._manage_roster(123, self.state, {"top_comps":[{"units":["Galio"]}]},
                                    [], None, set(range(8)),False,True,100)
        self.assertEqual(self.bot._slot_check["kind"],"sell")
        self.assertEqual(self.bot._slot_check["expected"],"Lillia")
        self.assertEqual(self.bot._run_input.call_args.args[0][0],"click")

    def test_joined_vietnamese_reroll_label(self):
        from coach.autoplay import ROLL_LABELS
        line=dict(text="Doilai",box=[.151,.943,.034,.024])
        self.assertIsNotNone(self.bot._find_button([line],ROLL_LABELS))
