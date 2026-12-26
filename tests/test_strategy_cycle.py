from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from coach.autoplay import AutoPlayer
from coach.decision_engine import econ_decision, shop_marks
from coach.llm_client import ask_knowledge
from coach.meta_scorer import score_comps
from coach.parser import GameState, ShopSlot
from finetune import continuous


class StrategyCycle(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ap = AutoPlayer()
        self.ap._identity_path = Path(self.tmp.name) / "identity.json"
        self.ap.set_enabled(True)
        self.inputs = []
        self.ap._run_input = lambda args: (self.inputs.append(args) or True, "")
        self.st = GameState(stage="2-3", level=4, hp=72, gold=12, xp="4/10",
                            screen_mode="planning_or_combat")

    def test_stage_and_lock(self):
        comps = [dict(name="Late", units=["Jhin", "Taric"], carry="Jhin", front=["Taric"]),
                 dict(name="Early", units=["Lucian", "Taric"], carry="Lucian", front=["Taric"])]
        # Live shop observations update champion_costs.json during a session.
        costs = {"Taric": 1, "Lucian": 2, "Jhin": 4}
        with patch("coach.meta_scorer.load_meta_comps", return_value=comps), \
             patch("coach.meta_scorer.load_cached", return_value=costs), \
             patch("coach.meta_scorer.rl_store.comp_bonus", return_value=0):
            def best(stage, lock=None):
                return score_comps(["Taric","Jhin"], [], ["Lucian"], {}, [], stage=stage, locked_comp=lock)[0]["name"]
            self.assertEqual(best("2-1"), "Early")
            self.assertEqual(best("4-2"), "Late")
            self.assertEqual(best("2-1", "Late"), "Late")

    def test_econ_and_upgrade(self):
        self.assertEqual(econ_decision(self.st, None)["action"], "level")
        self.st.hp = 100
        self.assertEqual(econ_decision(self.st, None)["action"], "save")
        self.st.gold = 1
        self.st.shop = [ShopSlot(name=n, slot=i, cost=1) for i, n in enumerate(["Olaf","Taric","Taric"], 1)]
        marks = shop_marks(self.st, [], Counter(Taric=2), lambda _: 1)
        self.assertEqual([m["slot"] for m in marks if m["affordable"] and m["mark"] != "skip"], [2])

    def test_orb_wait_retry_and_reset(self):
        self.ap.safe_treasure_orbs = lambda _: [(.4, .4)]
        def step(t):
            return self.ap.step(self.st, {"econ": {"action":"level"}}, None, None, [], 1, now=t)
        step(100)
        self.assertIsNone(step(101))
        step(103)
        self.assertEqual(len(self.inputs), 2)
        self.assertIn("right", self.inputs[0])
        self.st.stage = "2-4"
        step(104)
        self.assertEqual(len(self.inputs), 3)
        self.ap.detect_combat = lambda _: True
        step(110)
        self.assertEqual(self.inputs[-1][0], "key")

    def test_front_and_back(self):
        self.ap._bench_names = {0:"Ahri", 1:"Taric"}
        self.ap.bench_slots = lambda _: [(.219,.715), (.2815,.715)]
        comp = dict(carry="Ahri", front=["Taric"])
        self.ap.step(self.st, {"top_comps":[comp]}, None, None, [], 1, now=100)
        self.assertEqual(self.ap._pending_place["name"], "Taric")
        self.assertLess(self.ap._pending_place["target"][1], .43)

    def test_recipe_confirmation(self):
        comp = dict(carry="Ahri", core_items={"Ahri":["Spear of Shojin"]})
        self.ap._board_names = {(.498,.610): "Ahri"}
        bars = [(.5,.565)]
        parts = [(.284,"Kiếm B.F."), (.381,"Nước Mắt Nữ Thần")]
        self.assertIsNone(self.ap._next_item(parts,comp,[],[.284,.381],100))
        self.assertIsNone(self.ap._equip_plan("Không rõ",comp,bars))
        self.assertEqual(self.ap._equip_plan("Giáo Shojin",comp,bars)[0],"Ahri")
        _, _, _, self.ap._craft = self.ap._next_item(parts,comp,bars,[.284,.381],100)
        self.assertIsNone(self.ap._next_item(parts,comp,bars,[.284,.381],101))
        self.assertEqual(self.ap._next_item(parts[1:],comp,bars,[.381],102)[2][0],"Ahri")
        self.assertIn("Kiếm + Nước Mắt", ask_knowledge("Ghép Giáo Shojin cho Ahri từ mảnh nào?")["answer"])

    def test_saved_pve_frame(self):
        frame = Path(__file__).resolve().parents[1] / ".runtime/m0.png"
        if not frame.exists():
            self.skipTest("Local capture unavailable")
        p = str(frame)
        self.assertFalse(self.ap.detect_combat(p))
        self.assertEqual([len(group) for group in self.ap.detect_units(p)], [6, 4])
        self.assertEqual(len(self.ap.safe_treasure_orbs(p)), 4)
        self.assertEqual(len(self.ap.detect_item_slots(p)), 5)

    def test_resume_only_after_new_data(self):
        def fake_train(cmd, **kw):
            folder = Path(cmd[cmd.index("--adapter-path")+1])
            folder.mkdir()
            (folder/"adapters.safetensors").write_bytes(b"test")
        with patch.object(continuous,"RUNS",Path(self.tmp.name)), patch.object(
                continuous.subprocess, "run", side_effect=fake_train) as train:
            continuous.run(10,24)
            continuous.run(10,24)
            self.assertEqual(train.call_count,1)

    def test_observations_use_reference_labels_only(self):
        from coach import sample_log
        path = Path(self.tmp.name)/"units.json"
        with patch.object(sample_log, "OBSERVED_PATH", path), patch.object(continuous, "OBSERVED", path):
            baseline = continuous.dataset()
            sample_log.observe_units("2-3", ["Ahri", "OCR noise"])
            sample_log.observe_units("2-5", ["Ahri"])
            added = continuous.dataset().keys() - baseline.keys()
            self.assertTrue(added)
            self.assertTrue(all("Ahri" in k and "Đầu trận" in k for k in added))

    def test_lineup_changes_with_stage(self):
        from coach.decision_engine import stage_lineup
        self.st.level = 2
        comp = dict(carry="Jhin", units=["Jhin", "Taric"], front=["Taric"])
        owned = Counter(Taric=1, Ahri=3, Jhin=1)
        self.assertEqual(stage_lineup(self.st, comp, owned), {"front":["Taric"],"back":["Ahri"]})
        self.st.stage = "4-2"
        self.assertEqual(stage_lineup(self.st, comp, owned)["back"], ["Jhin"])

    def test_own_hp_not_neighbor(self):
        from coach.parser import _parse_hp
        lines = [{"text":"83","box":[.656,.04,.083,.015]},
                 {"text":"70","box":[.448,.294,.135,.025]},
                 {"text":"26","box":[.667,.427,.073,.019]}]
        self.assertEqual(_parse_hp("83\n70\n26",lines),70)
        self.assertIsNone(_parse_hp("83",lines[:1]))

    def test_no_click_settings_and_full_bench(self):
        extras = {"shop_marks":[dict(name="Draven", slot=1, mark="buy")]}
        for t, label in enumerate(["Cài Đặt Âm Thanh","Hàng dự bị của bạn đã đầy", ""]):
            self.ap.step(self.st, extras, None, None, [{"text":label}],1,now=100+t)
        self.assertFalse(self.inputs)

    def test_read_unit_requires_hp_panel(self):
        lines = [{"text":"Illaoi","box":[.879,.348,.023,.013]}]
        self.assertEqual(self.ap._panel_name(lines),"")
        lines.append({"text":"950 / 950","box":[.914,.37,.045,.016]})
        self.assertEqual(self.ap._panel_name(lines),"Illaoi")

    def test_orb_input_failure_does_not_consume_attempt(self):
        self.ap.safe_treasure_orbs = lambda _: [(.35,.41)]
        self.ap._run_input = lambda _: (False, "Game window is not frontmost")
        self.ap.step(self.st,{},None,None,[],1,now=100)
        self.assertFalse(self.ap._orb_tries)
        self.assertFalse(self.ap._orb_budget)

    def test_real_loot_below_back_row(self):
        frame = Path(__file__).resolve().parents[1] / ".runtime/match_2022/1797859526.jpg"
        if not frame.exists():
            self.skipTest("Local capture unavailable")
        orbs = self.ap.safe_treasure_orbs(str(frame))
        self.assertEqual(len(orbs),8)
        self.assertEqual(sum(y > .60 for _, y in orbs),2)

    def test_compacted_recipe_uses_new_slot(self):
        comp = {"carry":"Ahri", "core_items":{"Ahri":["Spear of Shojin"]}}
        self.ap._board_names = {(.498,.610): "Ahri"}
        bars = [(.5,.565)]
        parts = [(.284,"Kiếm B.F."), (.381,"Nước Mắt Nữ Thần")]
        *_, self.ap._craft = self.ap._next_item(parts,comp,bars,[.284,.3325,.381],100)
        moved = [(.284,"Đai Khổng Lồ"),(.3325,"Nước Mắt Nữ Thần")]
        self.assertIsNone(self.ap._next_item(moved[:1],comp,bars,[.284,.3325],101))
        self.assertEqual(self.ap._next_item(moved,comp,bars,[.284,.3325],102)[0],.3325)

    def test_replay_overcap_and_inventory(self):
        root = Path(__file__).resolve().parents[1] / ".runtime/match_2022"
        if not (root/"1797859787.jpg").exists():
            self.skipTest("Local match frames unavailable")
        self.assertFalse(self.ap.detect_combat(str(root/"1797859787.jpg")))
        self.assertTrue(self.ap.detect_combat(str(root/"1797859653.jpg")))
        self.assertEqual(len(self.ap.detect_units(str(root/"1797859704.jpg"))[1]),7)
        for frame, slot in [("1797859935",.478),("1797859937",.429)]:
            path = str(root/f"{frame}.jpg")
            self.ap._read_inventory(path,self.ap.detect_item_slots(path))
            self.assertEqual(self.ap._slot_items[slot],"Giáp Lưới")

    def test_xp_button_not_tooltip(self):
        lines = [{"text":"Mua XP (F)", "box":[.32,.68,.06,.03]},
                 {"text":"Mua XP", "box":[.14,.86,.06,.03]}]
        self.ap.step(self.st, {"econ":{"action":"level","xp_cost":8,"reserve":4}},
                     None,None,lines,1,now=100)
        self.assertEqual(len(self.inputs),2)
        self.assertTrue(all(float(args[4]) < .25 for args in self.inputs))

    def test_end_game_credit_requires_actual_carry(self):
        from coach.meta_scorer import verified_comp
        roster = ["Katarina","Qiyana","Renata Glasc","Illaoi","Annie","Elise","Thresh"]
        self.assertIsNone(verified_comp("Jinx Arcanist",roster))
        self.assertEqual(verified_comp("Jinx Arcanist",["Jinx","Annie","Braum","Galio","Mel"]),"Jinx Arcanist")
