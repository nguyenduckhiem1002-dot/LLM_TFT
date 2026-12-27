"""Unit tests for GameTracker, deterministic decision engine, pool scoring, and overlay."""

from collections import Counter
from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coach import server
from coach.decision_engine import econ_decision, shop_marks, legal_econ_actions, plan_type
from coach.game_tracker import GameTracker
from coach.meta_scorer import score_comps
from coach.parser import GameState, ShopSlot


def _make_shop(items):
    return [ShopSlot(slot=idx, name=name, cost=cost) for idx, (name, cost) in enumerate(items, start=1)]


class TestGameTracker(unittest.TestCase):
    def test_purchase_and_no_false_purchase(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            trk = GameTracker(costs_path=Path(tmpdir) / "costs.json")
            s1 = GameState(
                stage="3-2",
                level=6,
                gold=30,
                screen_mode="planning_or_combat",
                shop=_make_shop([
                    ("Ashe", 2),
                    ("Lucian", 2),
                    ("Taric", 1),
                    ("Jhin", 4),
                    ("Braum", 3),
                ]),
            )
            trk.observe(s1, now=100.0)
            self.assertEqual(trk.shops_counted, 1)

            # Slot 2 (Lucian, cost 2) vanished and gold dropped by 2 -> auto purchase
            s2 = GameState(
                stage="3-2",
                level=6,
                gold=28,
                screen_mode="planning_or_combat",
                shop=[
                    ShopSlot(slot=1, name="Ashe", cost=2),
                    ShopSlot(slot=3, name="Taric", cost=1),
                    ShopSlot(slot=4, name="Jhin", cost=4),
                    ShopSlot(slot=5, name="Braum", cost=3),
                ],
            )
            evs = trk.observe(s2, now=101.0)
            self.assertEqual(trk.owned["Lucian"], 1)
            self.assertEqual(trk.shops_counted, 1)
            self.assertEqual(len(evs), 1)

            # Slot 3 vanished but gold unchanged -> no false purchase
            s3 = GameState(
                stage="3-2",
                level=6,
                gold=28,
                screen_mode="planning_or_combat",
                shop=[
                    ShopSlot(slot=1, name="Ashe", cost=2),
                    ShopSlot(slot=4, name="Jhin", cost=4),
                    ShopSlot(slot=5, name="Braum", cost=3),
                ],
            )
            evs2 = trk.observe(s3, now=102.0)
            self.assertEqual(trk.owned["Taric"], 0)
            self.assertEqual(evs2, [])

    def test_refresh_counting_and_no_double_count_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            trk = GameTracker(costs_path=Path(tmpdir) / "costs.json")
            s1 = GameState(
                stage="3-2",
                level=6,
                gold=30,
                screen_mode="planning_or_combat",
                shop=_make_shop([("Ashe", 2), ("Lucian", 2), ("Taric", 1), ("Jhin", 4), ("Braum", 3)]),
            )
            trk.observe(s1, now=100.0)
            self.assertEqual(trk.shops_counted, 1)

            # Only 1 slot changed -> not counted as a refresh
            s_one = GameState(
                stage="3-2",
                level=6,
                gold=30,
                screen_mode="planning_or_combat",
                shop=_make_shop([("Neeko", 1), ("Lucian", 2), ("Taric", 1), ("Jhin", 4), ("Braum", 3)]),
            )
            trk.observe(s_one, now=101.0)
            self.assertEqual(trk.shops_counted, 1)

            # >= 2 changed -> counted as a refresh
            s_ref = GameState(
                stage="3-2",
                level=6,
                gold=28,
                screen_mode="planning_or_combat",
                shop=_make_shop([("Ekko", 3), ("Zac", 3), ("Taric", 1), ("Jhin", 4), ("Braum", 3)]),
            )
            trk.observe(s_ref, now=102.0)
            self.assertEqual(trk.shops_counted, 2)

            # Stage change -> counted
            s_stg = GameState(
                stage="3-3",
                level=6,
                gold=33,
                screen_mode="planning_or_combat",
                shop=_make_shop([("Ekko", 3), ("Zac", 3), ("Taric", 1), ("Jhin", 4), ("Braum", 3)]),
            )
            trk.observe(s_stg, now=103.0)
            self.assertEqual(trk.shops_counted, 3)

            # Manual buy then auto-detect same unit within 10s -> no double count
            trk.add_owned("Ekko", manual=True)
            s_after_buy = GameState(
                stage="3-3",
                level=6,
                gold=30,
                screen_mode="planning_or_combat",
                shop=[
                    ShopSlot(slot=2, name="Zac", cost=3),
                    ShopSlot(slot=3, name="Taric", cost=1),
                    ShopSlot(slot=4, name="Jhin", cost=4),
                    ShopSlot(slot=5, name="Braum", cost=3),
                ],
            )
            trk.observe(s_after_buy, now=time.time())
            self.assertEqual(trk.owned["Ekko"], 1)

            # Stage regression 4-5 -> 1-2 resets owned
            s_late = GameState(stage="4-5", level=8, gold=20, screen_mode="planning_or_combat", shop=[])
            trk.observe(s_late, now=200.0)
            s_new = GameState(
                stage="1-2",
                level=2,
                gold=4,
                screen_mode="planning_or_combat",
                shop=_make_shop([("Neeko", 1)]),
            )
            trk.observe(s_new, now=201.0)
            self.assertEqual(trk.owned["Ekko"], 0)
            self.assertEqual(trk.shops_counted, 1)


class TestDecisionEngine(unittest.TestCase):
    def test_econ_rules(self) -> None:
        # 1-3 -> save
        r1 = econ_decision(GameState(stage="1-3", level=2, gold=6, hp=100), None)
        self.assertEqual(r1["action"], "save")

        # hp 18, gold 40 -> roll, reserve 0
        r2 = econ_decision(GameState(stage="4-3", level=7, gold=40, hp=18), None)
        self.assertEqual(r2["action"], "roll")
        self.assertEqual(r2["reserve"], 0)

        # reroll-6 comp at 3-2, level 6, gold 62 -> roll, reserve 50, rolls 6
        reroll_comp = {"name": "Juggernaut Ashe", "playstyle": "lvl 6", "fit_level": "strong"}
        r3 = econ_decision(GameState(stage="3-2", level=6, gold=62, hp=80), reroll_comp)
        self.assertEqual(r3["action"], "roll")
        self.assertEqual(r3["reserve"], 50)
        self.assertEqual(r3["rolls"], 6)

        # fast-8 comp at 4-2, level 7, xp 10/48 -> xp_cost 40, gold 60 -> level
        fast8_comp = {"name": "Classical Thresh", "playstyle": "Fast 8", "fit_level": "strong"}
        r4 = econ_decision(GameState(stage="4-2", level=7, xp="10/48", gold=60, hp=75), fast8_comp)
        self.assertEqual(r4["action"], "level")

        # same at level 8 -> roll, reserve in (10, 20)
        r5 = econ_decision(GameState(stage="4-2", level=8, xp="0/68", gold=40, hp=75), fast8_comp)
        self.assertEqual(r5["action"], "roll")
        self.assertIn(r5["reserve"], (10, 20))

    def test_shop_marks(self) -> None:
        top_comps = [
            {"name": "Comp1", "fit_level": "strong", "units": ["Jhin", "Thresh"], "carry": "Jhin", "front": ["Thresh"], "three_star": []},
            {"name": "Comp2", "fit_level": "medium", "units": ["Ahri", "Garen"], "carry": "Ahri", "front": ["Garen"], "three_star": []},
        ]
        st = GameState(
            stage="2-5",
            level=5,
            gold=1,
            shop=[
                ShopSlot(slot=1, name="Jhin", cost=3),
                ShopSlot(slot=2, name="Ahri", cost=4),
                ShopSlot(slot=3, name="Neeko", cost=1),
                ShopSlot(slot=4, name="Olaf", cost=2),
            ],
        )
        marks = shop_marks(st, top_comps, Counter({"Neeko": 1}), lambda _: None)
        by_name = {m["name"]: m for m in marks}
        self.assertEqual(by_name["Jhin"]["mark"], "buy")
        self.assertFalse(by_name["Jhin"]["affordable"])
        self.assertEqual(by_name["Ahri"]["mark"], "flex")
        self.assertEqual(by_name["Neeko"]["mark"], "pair")
        self.assertTrue(by_name["Neeko"]["affordable"])
        self.assertEqual(by_name["Olaf"]["mark"], "skip")

    def test_engine_advice_suggests_items_without_held_components(self) -> None:
        from coach.decision_engine import build_engine_advice
        from coach.game_tracker import GameTracker

        comp = {"name": "Demo", "fit_level": "strong", "units": ["Jhin"], "carry": "Jhin", "front": []}
        ia = {
            "craftable": [],
            "auto_slam_guide": [
                {"holder": "Jhin", "items": [{"name": "Infinity Edge", "short_recipe": "Kiếm+Găng"}]}
            ],
        }
        st = GameState(stage="3-2", level=6, gold=20, screen_mode="planning_or_combat")
        adv = build_engine_advice(st, [comp], GameTracker(costs_path=Path(tempfile.gettempdir()) / "no_costs.json"), ia)
        self.assertIn("Jhin", adv["plan"]["items"])
        self.assertIn("Infinity Edge", adv["plan"]["items"]["Jhin"])

    def test_score_comps_pool_bonus(self) -> None:
        import json as _json
        base = score_comps([], [], [], {}, [])
        _json.dumps(base)  # must be JSON-serializable without _ctx ndarray
        target_name = base[1]["name"]
        pool_sig = {u: 2.0 for u in base[1]["units"]}
        boosted = score_comps([], [], [], {}, [], pool_signal=pool_sig)
        b_base = next(c for c in base if c["name"] == target_name)
        b_new = next(c for c in boosted if c["name"] == target_name)
        self.assertGreater(b_new["score"], b_base["score"])
        self.assertGreater(b_new["pool_bonus"], 0.0)

    def test_engine_advice_pool_and_dead_pool_guard(self) -> None:
        from coach.decision_engine import build_engine_advice
        from coach.game_tracker import GameTracker

        reroll = {
            "name": "Reroll Kayle",
            "playstyle": "lvl 6",
            "fit_level": "strong",
            "units": ["Kayle", "Garen"],
            "carry": "Kayle",
            "three_star": ["Kayle"],
            "front": ["Garen"],
        }
        st = GameState(stage="3-2", level=6, gold=60, hp=80, screen_mode="planning_or_combat")
        trk = GameTracker(costs_path=Path(tempfile.gettempdir()) / "no_costs.json")
        trk.learned_costs["Kayle"] = 1
        trk.owned["Kayle"] = 4
        # 1-cost pool=30, owned=4, scouted=22 -> remaining=4 < need(5) -> dead!
        adv = build_engine_advice(
            st,
            [reroll],
            trk,
            scout_counts=(Counter({"Kayle": 22}), Counter({"Kayle": 3})),
        )
        self.assertIn("pool", adv)
        self.assertEqual(adv["pool"]["contested_level"], "dead")
        self.assertEqual(adv["plan"]["action"], "save")
        self.assertTrue(adv["plan"].get("pivot_hint"))


class TestOverlayEndpoint(unittest.TestCase):
    def setUp(self) -> None:
        self.orig_state = server.SESSION.state.model_copy(deep=True)
        self.orig_fp = server.SESSION.last_fingerprint
        self.orig_adv = server.SESSION.last_advice
        self.orig_aug = server.SESSION.last_augment_advice
        self.orig_wid = server.SESSION.window_id
        self.orig_ts = server.SESSION.last_scan_ts
        self.orig_ov = server.SESSION.overlay_enabled
        self.orig_extras = dict(server.SESSION.last_extras)

    def tearDown(self) -> None:
        server.SESSION.state = self.orig_state
        server.SESSION.last_fingerprint = self.orig_fp
        server.SESSION.last_advice = self.orig_adv
        server.SESSION.last_augment_advice = self.orig_aug
        server.SESSION.window_id = self.orig_wid
        server.SESSION.last_scan_ts = self.orig_ts
        server.SESSION.overlay_enabled = self.orig_ov
        server.SESSION.last_extras = self.orig_extras

    def test_overlay_boxes_and_visibility(self) -> None:
        server.load_demo_state()
        server.SESSION.state.screen_mode = "planning_or_combat"
        server.SESSION.window_id = 999
        server.SESSION.last_scan_ts = time.time()
        server.SESSION.overlay_enabled = True
        server._build_response_extras(server.SESSION.state, server._compute_top_comps(server.SESSION.state))

        ov = server.get_overlay()
        self.assertTrue(ov["visible"])
        self.assertEqual(ov["window_id"], 999)
        self.assertTrue(any("ĐỒ:" in ln or "GHÉP NGAY:" in ln for ln in ov["lines"]))
        rois = server.load_rois()
        shop1_y = rois["shop_1"]["y"]
        shop_boxes = [b for b in ov["boxes"] if b["color"] in ("green", "blue", "yellow") and b["y"] < shop1_y]
        self.assertTrue(len(shop_boxes) >= 1)

        server.SESSION.state.screen_mode = "augment"
        server.SESSION.last_augment_advice = {
            "augments": ["Tích Trữ: +8 vàng", "Vương Miện Cổ Điển: Ấn", "Jeweled Lotus: chí mạng"],
            "plan": {"pick": 2},
            "instant_reasons": ["Kinh tế", "Hợp tộc", "Chí mạng"],
        }
        ov_aug = server.get_overlay()
        self.assertTrue(any("CHỌN LÕI #2" in ln for ln in ov_aug["lines"]))
        self.assertTrue(any("CHỌN ★" in b["label"] for b in ov_aug["boxes"]))

        server.SESSION.state.screen_mode = "non_match_or_uncertain"
        ov_hidden = server.get_overlay()
        self.assertFalse(ov_hidden["visible"])
        self.assertEqual(ov_hidden["lines"], [])


if __name__ == "__main__":
    unittest.main()


class TestMacroActionMask(unittest.TestCase):
    def test_mask_uncertain_resources_and_meta_level(self):
        shop = [ShopSlot(name="Ashe", cost=2)]
        state = GameState(stage="4-2", gold=30, level=7, shop=shop)
        self.assertEqual(legal_econ_actions(state), ("save", "level", "roll"))
        self.assertEqual(legal_econ_actions(state.model_copy(update={"shop_fresh": False})),
                         ("save", "level"))
        self.assertEqual(legal_econ_actions(state.model_copy(update={"gold_fresh": False})),
                         ("save",))
        self.assertEqual(legal_econ_actions(state.model_copy(update={"ocr_confidence": "low"})),
                         ("save",))
        self.assertEqual(plan_type({"fit_level": "strong", "playstyle": "Standard 7"})[0],
                         "standard")
