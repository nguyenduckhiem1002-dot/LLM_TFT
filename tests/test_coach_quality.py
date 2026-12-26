"""Isolated unit tests for TFT Coach state recognition, scoring, grounding, and concurrency."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coach.augment_advisor import score_augments_instant
from coach.item_advisor import recommend_item_holder_instant, recommend_items
from coach.llm_client import (
    _extract_think_and_json,
    advise_augment,
    advise_round_plan,
    sanitize_round_plan,
)
from coach.meta_scorer import score_comps
from coach.parser import GameState, ShopSlot, parse_ocr_to_state
from coach.vi_en_map import mapper
from coach import server


class TestChampionMatching(unittest.TestCase):
    def test_strict_champion_matching(self) -> None:
        self.assertEqual(mapper.match_champion_strict("Renata Glasc"), "Renata Glasc")
        self.assertEqual(mapper.match_champion_strict("Xayah"), "Xayah")
        self.assertEqual(mapper.match_champion_strict("Sona"), "Sona")
        self.assertEqual(mapper.match_champion_strict("Kavn"), "Kayn")
        self.assertEqual(mapper.match_champion_strict("K’Sante"), "K'Sante")
        self.assertEqual(mapper.match_champion_strict("KSante"), "K'Sante")
        self.assertEqual(mapper.match_champion_strict("Kai’Sa"), "Kai'Sa")
        self.assertEqual(mapper.match_champion_strict("RenataGlasc"), "Renata Glasc")
        # Lobby / UI garbage must not match
        self.assertIsNone(mapper.match_champion_strict("BẮT ĐẦU"))
        self.assertIsNone(mapper.match_champion_strict("ĐỒNG IV"))
        self.assertIsNone(mapper.match_champion_strict("• 3"))


class TestParserModesAndResets(unittest.TestCase):
    def test_lobby_screen_preserves_prior_match_and_marks_uncertain(self) -> None:
        prior = GameState(
            stage="4-7",
            level=8,
            xp="8/68",
            gold=46,
            hp=59,
            max_board=8,
            traits={"Classical": 4, "Jazz": 2},
            shop=[ShopSlot(name="Lucian", cost=2)],
            screen_mode="planning_or_combat",
        )
        lobby_ocr = {
            "rois": {
                "stage": {"text": ""},
                "gold": {"text": "22 ĐNG"},
                "level_xp": {"text": ""},
                "hp_panel": {"text": ""},
                "traits": {"text": ""},
                "shop_1": {"text": ""},
                "shop_2": {"text": ""},
                "shop_3": {"text": ""},
                "shop_4": {"text": ""},
                "shop_5": {"text": "BẮT ĐẦU"},
            }
        }
        nxt = parse_ocr_to_state(lobby_ocr, prev=prior)
        self.assertEqual(nxt.screen_mode, "non_match_or_uncertain")
        self.assertEqual(nxt.ocr_confidence, "low")
        self.assertEqual(nxt.gold, 46)
        self.assertEqual(nxt.stage, "4-7")
        self.assertTrue(nxt.warnings)

    def test_new_match_stage_regression_resets_session_state(self) -> None:
        prior = GameState(
            stage="4-7",
            level=8,
            gold=46,
            hp=22,
            board=["Thresh 2★"],
            bench=["Jhin 1★"],
            items=["B.F. Sword"],
            traits={"Classical": 4},
            locked_comp="Classical Thresh",
            locked_carry="Jhin",
            screen_mode="planning_or_combat",
        )
        new_match_ocr = {
            "rois": {
                "stage": {"text": "1-2"},
                "gold": {"text": "4"},
                "level_xp": {"text": "Cấp 2\n0/2"},
                "traits": {"text": ""},
                "shop_1": {"text": "Neeko\n1"},
            }
        }
        nxt = parse_ocr_to_state(new_match_ocr, prev=prior)
        self.assertEqual(nxt.screen_mode, "planning_or_combat")
        self.assertEqual(nxt.stage, "1-2")
        self.assertEqual(nxt.board, [])
        self.assertEqual(nxt.bench, [])
        self.assertEqual(nxt.items, [])
        self.assertEqual(nxt.traits, {})
        self.assertIsNone(nxt.locked_comp)
        self.assertIsNone(nxt.locked_carry)
        self.assertEqual(nxt.hp, 100)

    def test_tooltip_occluding_traits_preserves_with_warning(self) -> None:
        prior = GameState(
            stage="2-2",
            level=4,
            gold=10,
            traits={"Classical": 3, "Bodyguard": 2},
            screen_mode="planning_or_combat",
        )
        tooltip_ocr = {
            "rois": {
                "stage": {"text": "2-2"},
                "gold": {"text": "10"},
                "level_xp": {"text": "Cấp 4\n2/10"},
                "traits": {"text": "Các tướng Cổ Điển sẽ Mê Hoặc kẻ địch"},
                "shop_1": {"text": "Neeko\n1"},
            }
        }
        nxt = parse_ocr_to_state(tooltip_ocr, prev=prior)
        self.assertEqual(nxt.traits, {"Classical": 3, "Bodyguard": 2})
        self.assertTrue(any("bị che" in w for w in nxt.warnings))

    def test_bought_out_shop_clears_and_augment_strips_reroll(self) -> None:
        prior = GameState(
            stage="3-5",
            level=6,
            gold=20,
            shop=[ShopSlot(name="Lucian", cost=2)],
            screen_mode="planning_or_combat",
        )
        empty_shop_ocr = {
            "rois": {
                "stage": {"text": "3-5"},
                "gold": {"text": "18"},
                "level_xp": {"text": "Cấp 6\n4/36"},
                "traits": {"text": "4 Cổ Điển"},
                "shop_1": {"text": ""},
                "shop_2": {"text": ""},
                "shop_3": {"text": ""},
                "shop_4": {"text": ""},
                "shop_5": {"text": ""},
            }
        }
        nxt = parse_ocr_to_state(empty_shop_ocr, prev=prior)
        self.assertEqual(nxt.shop, [])

        aug_ocr = {
            "rois": {
                "aug_header": {"text": "CHỌN MỘT NÂNG CẤP"},
                "aug_1": {"text": "Tích Trữ\nĐổi lại"},
                "aug_2": {"text": "Jeweled Lotus\nĐổi lại"},
                "aug_3": {"text": "Vương Miện Cổ Điển\nNhận 1 Ấn Cổ Điển\nĐổi lại"},
            }
        }
        aug_st = parse_ocr_to_state(aug_ocr)
        self.assertEqual(aug_st.screen_mode, "augment")
        self.assertEqual(len(aug_st.augments), 3)
        self.assertFalse(any("Đổi lại" in a for a in aug_st.augments))

        anvil_ocr = {
            "rois": {
                "aug_header": {"text": "CHỌN TRANG BỊ"},
                "aug_1": {"text": "Kiếm Vô Cực"},
                "aug_2": {"text": "Giáo Shojin"},
                "aug_3": {"text": "Giáp Máu Warmog"},
            }
        }
        anvil_st = parse_ocr_to_state(anvil_ocr)
        self.assertEqual(anvil_st.screen_mode, "item_anvil")
        self.assertEqual(anvil_st.anvil_items, ["Infinity Edge", "Spear of Shojin", "Warmog's Armor"])


class TestMetaScorerAndGrounding(unittest.TestCase):
    def test_low_fit_and_hysteresis(self) -> None:
        low = score_comps([], [], [], {}, [])
        self.assertEqual(low[0]["fit_level"], "low")

        # Classical Thresh & Jazz Ahri both get hysteresis when current_target is set
        res = score_comps(
            board=["Lucian"],
            bench=[],
            shop=[],
            traits={"Jazz": 2, "Frontman": 2},
            items=[],
            current_target="Jazz Ahri",
        )
        jazz_ahri = next(c for c in res if c["name"] == "Jazz Ahri")
        self.assertIn(jazz_ahri["fit_level"], ("medium", "strong"))

    def test_balanced_json_extraction_and_sanitization(self) -> None:
        raw = (
            "<think>Nghĩ ngắn</think>\n"
            '{"draft": true}\n'
            '{"action": "level", "buy": ["GhostChamp", "Lucian"], "sell": ["GhostBench"], "in": [], "out": ["GhostBoard"], "carry": "Mel",}'
        )
        think, obj = _extract_think_and_json(raw)
        self.assertEqual(think, "Nghĩ ngắn")
        self.assertIsNotNone(obj)

        st = GameState(
            stage="2-3",
            level=4,
            gold=2,  # cannot level (needs 4g)
            hp=85,
            shop=[ShopSlot(name="Lucian", cost=2), ShopSlot(name="Katarina", cost=1)],
            board=["Thresh 1★"],
            bench=[],
        )
        clean, is_fb, notes = sanitize_round_plan(obj, st)
        self.assertFalse(is_fb)
        self.assertEqual(clean["action"], "save")
        self.assertEqual(clean["buy"], ["Lucian"])
        self.assertEqual(clean["sell"], [])
        self.assertEqual(clean["out"], [])
        self.assertTrue(any("4 vàng" in n for n in notes))

        uncertain = st.model_copy(update={"gold": 30, "gold_fresh": False})
        masked, _, _ = sanitize_round_plan({"action": "roll"}, uncertain)
        self.assertEqual(masked["action"], "save")

    def test_llm_error_falls_back_deterministically(self) -> None:
        st = GameState(
            stage="3-2",
            level=6,
            gold=52,
            hp=80,
            target_comp="Classical Thresh",
            target_comp_units=["Thresh", "Jhin", "Lucian"],
            shop=[ShopSlot(name="Lucian", cost=2), ShopSlot(name="Neeko", cost=1)],
        )
        with patch("coach.llm_client.call_chat", side_effect=RuntimeError("offline")):
            adv = advise_round_plan(st)
        self.assertTrue(adv["is_fallback"])
        self.assertEqual(adv["plan"]["action"], "level")
        self.assertEqual(adv["plan"]["buy"], ["Lucian"])

    def test_augment_uncertain_handling(self) -> None:
        st = GameState(stage="2-1")
        with patch("coach.llm_client.call_chat", return_value={"raw": "<think>Hmm</think>\n{}", "llm_ms": 10.0, "tokens_per_sec": 50.0}):
            res = advise_augment(st, ["Aug A", "Aug B", "Aug C"])
        self.assertTrue(res["uncertain"])
        self.assertIsNone(res["plan"]["pick"])

    def test_instant_augment_and_item_advisors(self) -> None:
        st = GameState(stage="3-2", level=6, gold=30, traits={"Classical": 4, "Bodyguard": 2})
        top = score_comps([], [], [], st.traits, [])
        aug_res = score_augments_instant(
            st,
            [
                "Cognitive Tax: Gain 8 gold",
                "Classical Crest: Nhận 1 Ấn Cổ Điển và 1 tướng Cổ Điển",
                "Random Econ: Gain 10 gold",
            ],
            top,
        )
        self.assertEqual(aug_res["pick"], 2)
        self.assertLess(aug_res["instant_ms"], 50.0)

        ia = recommend_items(["B.F. Sword", "Sparring Gloves"], top, anvil_items=["Warmog's Armor", "Infinity Edge", "Blue Buff"])
        self.assertTrue(ia["auto_slam_guide"])
        self.assertIn("short_recipe", ia["craftable"][0])
        self.assertIn("B.F. Sword|Sparring Gloves", ia["recipe_map"])
        self.assertEqual(ia["anvil_pick"]["pick"], 2)

        holder = recommend_item_holder_instant("Vô Cực Kiếm", ["Jhin 2★", "Thresh 2★"], top)
        self.assertEqual(holder["plan"]["holder"], "Jhin 2★")
        self.assertLess(holder["llm_ms"], 50.0)


class TestServerSafetyAndLocking(unittest.TestCase):
    def setUp(self) -> None:
        self.orig_state = server.SESSION.state.model_copy(deep=True)
        self.orig_fp = server.SESSION.last_fingerprint
        self.orig_adv = server.SESSION.last_advice
        self.orig_aug = server.SESSION.last_augment_advice
        from coach import sample_log
        self._sample_log = sample_log
        self._orig_log_path = sample_log.LOG_PATH
        self._tmpdir = tempfile.TemporaryDirectory()
        sample_log.LOG_PATH = Path(self._tmpdir.name) / "finetune_log.jsonl"

    def tearDown(self) -> None:
        server.SESSION.state = self.orig_state
        server.SESSION.last_fingerprint = self.orig_fp
        server.SESSION.last_advice = self.orig_adv
        server.SESSION.last_augment_advice = self.orig_aug
        self._sample_log.LOG_PATH = self._orig_log_path
        self._tmpdir.cleanup()

    def test_endpoints_include_shop_fits(self) -> None:
        demo = server.load_demo_state()
        self.assertIn("shop_fits", demo)
        items_res = server.update_items(server.ItemsRequest(action="add", item="B.F. Sword"))
        self.assertIn("shop_fits", items_res)
        buy_res = server.buy_unit(server.BuyUnitRequest(name="Neeko", cost=1))
        self.assertIn("shop_fits", buy_res)

    def test_scan_skips_llm_on_lobby_and_respects_lock(self) -> None:
        server.SESSION.state = GameState(stage="4-7", gold=46, screen_mode="planning_or_combat")
        lobby_ocr = {
            "rois": {
                "stage": {"text": ""},
                "gold": {"text": "22 ĐNG"},
                "level_xp": {"text": ""},
                "traits": {"text": ""},
                "shop_5": {"text": "BẮT ĐẦU"},
            }
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cap = Path(tmpdir) / "latest.png"
            with patch.object(server, "LATEST_CAPTURE_PATH", tmp_cap), \
                 patch.object(server, "_run_vision", side_effect=[{"ok": True}, lobby_ocr]), \
                 patch("coach.server.advise_round_plan") as mock_llm:
                res = server.scan_window(server.ScanRequest(window_id=123, skip_if_unchanged=False, run_llm=True))
                self.assertTrue(res["paused"])
                self.assertEqual(res["state"]["screen_mode"], "non_match_or_uncertain")
                self.assertEqual(res["state"]["gold"], 46)
                mock_llm.assert_not_called()

        # Verify busy return when SCAN_LOCK is held during auto-scan
        acquired = server.SCAN_LOCK.acquire(blocking=False)
        self.assertTrue(acquired)
        try:
            busy_res = server.scan_window(server.ScanRequest(window_id=123, skip_if_unchanged=True, run_llm=True))
            self.assertTrue(busy_res.get("busy"))
            self.assertTrue(busy_res.get("unchanged"))
        finally:
            server.SCAN_LOCK.release()

    def test_gated_ocr_skips_aug_boxes_on_normal_stage(self) -> None:
        server.SESSION.state = GameState(stage="3-5", level=6, gold=30, screen_mode="planning_or_combat")
        calls = []

        def fake_vision(args):
            calls.append(args)
            if args[0] == "capture":
                return {"ok": True}
            return {
                "rois": {
                    "stage": {"text": "3-5"},
                    "gold": {"text": "30"},
                    "level_xp": {"text": "Cấp 6\n10/36"},
                    "hp_panel": {"text": "80"},
                    "traits": {"text": "4 Cổ Điển"},
                    "shop_1": {"text": "Neeko\n1"},
                    "shop_2": {"text": "Taric\n1"},
                    "shop_3": {"text": "Olaf\n2"},
                    "shop_4": {"text": "Kayn\n4"},
                    "shop_5": {"text": "Lucian\n2"},
                    "aug_header": {"text": ""},
                }
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cap = Path(tmpdir) / "latest.png"
            with patch.object(server, "LATEST_CAPTURE_PATH", tmp_cap), \
                 patch.object(server, "_run_vision", side_effect=fake_vision):
                res = server.scan_window(server.ScanRequest(window_id=123, skip_if_unchanged=False, run_llm=False))
                self.assertTrue(res["ok"])
                self.assertEqual(len(calls), 2)
                self.assertNotIn("aug_1", calls[1][calls[1].index("--only") + 1])


if __name__ == "__main__":
    unittest.main()
