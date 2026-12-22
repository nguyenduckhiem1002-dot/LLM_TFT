import unittest
from unittest.mock import patch

from coach import server
from coach.autoplay import AutoPlayer
from coach.augment_advisor import score_augments_instant
from coach.item_advisor import recommend_items
from coach.meta_scorer import score_comps
from coach.parser import GameState
from coach.resources import Resources

TEAM = dict(name="K/DA", traits=["K D A"], carry="Ahri", front=["Ekko"],
            units=["Ahri", "Ekko"], core_items={"Ahri":["Guinsoo's Rageblade","Giant Slayer"],
            "Ekko":["Sunfire Cape"]}, fit_level="strong")


class TestResources(unittest.TestCase):
    def test_grant_and_emblem_only_once(self):
        card = "K/DA Crest: Nhận 1 Ấn K/DA"
        fit = lambda items, cards: Resources(items, {}, cards).fit(TEAM, {})
        self.assertGreater(fit([], [card])[0], 0)
        self.assertEqual(fit(["Ấn K/DA"], [card]), fit(["K/DA Emblem"], []))
        self.assertEqual(fit([], ["Nhận 10 vàng"]), (0, []))

    def test_equipment_is_not_transferable(self):
        self.assertEqual(Resources([], {"Ahri":["Sunfire Cape"]}, []).fit(TEAM, {})[0], 0)
        self.assertGreater(Resources([], {"Ekko":["sunfire cape"]}, []).fit(TEAM, {})[0], 0)

    def test_competing_recipes(self):
        items = ["Cung Gỗ","Gây Quá Khổ","Kiếm B.F."]
        self.assertEqual(len(Resources(items, {}, []).fit(TEAM, {})[1]), 1)
        self.assertEqual(len(Resources(items+["Cung Gỗ"], {}, []).fit(TEAM, {})[1]), 2)

    def test_physical_emblem_and_lock(self):
        other = dict(TEAM, name="Jazz", traits=["Jazz"])
        with patch("coach.meta_scorer.load_meta_comps",return_value=[other,TEAM]):
            self.assertEqual(score_comps([],[],[],{},["Ấn K/DA"])[0]["name"],"K/DA")
            self.assertEqual(score_comps([],[],[],{},["Ấn K/DA"],locked_comp="Jazz")[0]["name"],"Jazz")

    def test_selected_only_when_closed(self):
        bot = AutoPlayer()
        bot._pending_augment = ("2-1","K/DA Crest",10)
        state = GameState(stage="2-1",screen_mode="augment")
        bot._confirm_augment(state,11)
        self.assertFalse(bot.selected_augments)
        state.screen_mode = "planning_or_combat"
        bot._confirm_augment(state,12)
        self.assertEqual(bot.selected_augments, {"2-1":"K/DA Crest"})
        bot._pending_augment = ("3-2","Jazz Crest",14)
        bot._confirm_augment(state,15)
        self.assertNotIn("3-2",bot.selected_augments)

    def test_emblem_holder(self):
        bot = AutoPlayer()
        bot._board_names = {(.4,.5):"Ekko"}
        bars = [(.4,.455)]
        self.assertEqual(bot._equip_plan("Ấn K/DA", TEAM, bars)[0],"Ekko")
        self.assertIsNone(bot._equip_plan("Ấn Jazz", TEAM, bars))
        self.assertIsNone(bot._equip_plan("Ấn K/DA", TEAM, []))
        bot._equipped["Ekko"] = {"one","two","three"}
        self.assertIsNone(bot._equip_plan("Ấn K/DA", TEAM, bars))

    def test_tooltip_and_advisors(self):
        title = lambda text: AutoPlayer._tooltip_title([dict(text=text,box=[.1,.4,.1,.02])])
        self.assertEqual(title("Ấn K/DA"),"Ấn K/DA")
        self.assertFalse(title("Nhận 1 Ấn K/DA"))
        cards = ["Ấn Jazz","Ấn K/DA"]
        self.assertEqual(recommend_items([], [TEAM], anvil_items=cards)["anvil_pick"]["pick"],2)
        self.assertEqual(score_augments_instant(GameState(),cards,[TEAM])["pick"],2)

    def test_live_inventory_and_new_game(self):
        bot = AutoPlayer()
        bot.enabled = True
        bot._last_stage = "3-2"
        bot._slot_items = {.5:"Ấn K/DA"}
        bot._board_names = {(.4,.5):"Ekko"}
        bot._equipped = {"Ekko":{"sunfire cape"},"Ahri":{"giant slayer"}}
        bot.selected_augments["2-1"] = "K/DA Crest"
        with patch.object(server.SESSION,"autoplay",bot):
            self.assertEqual(server._live_resources(GameState(stage="3-2")),
                             (["Ấn K/DA"],{"Ekko":{"sunfire cape"}},("K/DA Crest",)))
            self.assertEqual(server._live_resources(GameState(stage="1-1")),([],{},()))

    def test_actual_reroll_and_explicit_trait_buff(self):
        res = Resources([], {}, ["Khu Giao Dịch+", "Các tướng K/DA nhận thêm máu"])
        self.assertEqual(res.fit(dict(TEAM,playstyle="lvl 6"), {})[0],7)
        self.assertEqual(res.fit(dict(TEAM,playstyle="Fast 8"), {})[0],4)
        self.assertEqual(Resources([], {}, ["Deal true damage"]).fit(dict(TEAM,traits=["True Damage"]),{})[0],0)

    def test_pivot_requires_auto_commit_and_board(self):
        bot = AutoPlayer()
        bot.enabled = True
        state = GameState(stage="4-2", locked_comp="Jazz", screen_mode="planning_or_combat")
        old = dict(is_locked=True, score=40,resource_score=2)
        new = dict(TEAM, units=["Ahri","Ekko","Neeko"], score=44,resource_score=12,
                   resource_reasons=["Ấn K/DA"])
        bot._board_names = {(.4,.5):"Ekko", (.5,.5):"Neeko"}
        with patch.object(server.SESSION,"autoplay",bot):
            state.auto_committed = True
            server._consider_pivot(state,[old,new])
            self.assertEqual(state.locked_comp,"Jazz")
            bot._board_names[(.6,.6)] = "Ahri"
            state.auto_committed = False
            server._consider_pivot(state,[old,new])
            self.assertEqual(state.locked_comp,"Jazz")
            state.auto_committed = True
            server._consider_pivot(state,[old,new])
            self.assertEqual(state.locked_comp,"K/DA")

    def test_item_grant_and_immediate_holder(self):
        cards = ["Nhận 1 trang bị ngẫu nhiên", "Nhận 1 Cuồng Đao Guinsoo"]
        self.assertEqual(score_augments_instant(GameState(),cards,[TEAM])["pick"],2)
        res = Resources(["Ấn K/DA"],{},[])
        self.assertIn("Ekko",res.fit(TEAM,{},{"ekko"})[1][0])

    def test_emergency_craft_needs_same_unit(self):
        bot = AutoPlayer()
        bot._board_names = {(.3,.61):"Yunara"}
        bars = [(.3,.565)]
        parts = [(.532,"Cung Gỗ"),(.58,"Gây Quá Khổ")]
        slots = [.532,.58]
        self.assertIsNone(bot._next_item(parts,{},bars,slots,100))
        self.assertIsNone(bot._next_item(parts,TEAM,bars,slots,100,emergency=True))
        self.assertIsNone(bot._spare_holder("Guinsoo's Rageblade",TEAM,bars))
        comp = dict(units=["Yunara"])
        *_,bot._craft = bot._next_item(parts,comp,bars,slots,100,emergency=True)
        self.assertEqual(bot._craft["item"],"Guinsoo's Rageblade")
        self.assertIsNone(bot._next_item(parts[1:],{},[],slots[:1],101))
        self.assertEqual(bot._next_item(parts[1:],comp,bars,slots[:1],102)[2][0],"Yunara")

    def test_illaoi_low_hp_and_duplicate_slot(self):
        bot = AutoPlayer()
        bot._run_input = lambda args: (True,"")
        bot._bench_names = {7:"Illaoi",8:"Illaoi",0:"Ekko",1:"Ekko",2:"Ahri",3:"Ahri"}
        state = GameState(stage="4-6",hp=2,level=7,gold=30,locked_comp="K/DA")
        extras = dict(top_comps=[dict(TEAM,is_locked=True)])
        def manage(lines=()):
            return bot._manage_roster(10,state,extras,lines,None,set(bot._bench_names),False,True,10)
        manage()
        self.assertEqual(bot._slot_check["idx"],7)
        lines = [dict(text="Illaoi",box=[.9,.349,.05,.02]),dict(text="800 / 800",box=[.9,.369,.04,.01])]
        with patch("coach.autoplay.bare_one_star",return_value=False):
            manage(lines)
        self.assertIsNone(bot._sold)
        manage()
        self.assertEqual(bot._slot_check["idx"],8)
        with patch("coach.autoplay.bare_one_star",return_value=True):
            manage(lines)
        self.assertEqual(bot._sold[:2],(8,"Illaoi"))
        bot._bench_names.pop(8)
        state.gold += 2
        manage()
        self.assertIn("Illaoi",bot._released)

    def test_surplus_emblem_visible_trait(self):
        bot = AutoPlayer()
        bot._board_names = {(.4,.5):"Ekko",(.6,.5):"Yunara"}
        comp = dict(TEAM,visible_traits={"renegade"})
        bars = [(.4,.455),(.6,.455)]
        self.assertEqual(bot._equip_plan("Ấn Ngoại Đạo",comp,bars)[0],"Ekko")
        self.assertIsNone(bot._equip_plan("Ấn Ngoại Đạo",TEAM,bars))

    def test_ekko_replaces_temporary_yunara(self):
        from coach.roster import upgrade
        result = upgrade({7:"Ekko"},{(.3,.61):"Yunara"},dict(TEAM,is_locked=True),
                         4,{"Ekko":"front"},{"Ekko":3,"Yunara":1},{})
        self.assertEqual(result,(7,(.3,.61),"Ekko","Yunara"))

    def test_spare_parts_on_team_and_visible_only(self):
        bot=AutoPlayer()
        bot._board_names={(.35,.41):"Kennen",(.55,.41):"Katarina"}
        team=dict(units=["Jax","Kennen"],carry="Jax",is_locked=True,stage="3-3",core_items={})
        known=[(.29,"Cung Gỗ"),(.38,"Găng Đấu Tập"),(.43,"Gậy Quá Khổ"),(.48,"Kiếm B.F.")]
        bars=[(.35,.365),(.55,.365)]
        slots=[y for y,_ in known]
        self.assertIsNone(bot._next_item(known,team,bars[1:],slots,100))
        pick=bot._next_item(known,team,bars,slots,100)
        self.assertIsNotNone(pick)
        self.assertEqual(pick[2][0],"Kennen")
        self.assertEqual(pick[3]["item"],"Jeweled Gauntlet")
        bot._craft=pick[3]
        self.assertEqual(bot._next_item(known[2:],team,bars,slots[:-1],102)[2][0],"Kennen")

    def test_surplus_on_jax_preserves_core_priority(self):
        bot=AutoPlayer()
        bot._board_names={(.35,.41):"Jax"}
        team=dict(units=["Jax"],carry="Jax",is_locked=True,stage="3-3",
                  core_items={"Jax":["Bloodthirster"]})
        parts=[(.29,"Cung Gỗ"),(.38,"Găng Đấu Tập"),(.43,"Gậy Quá Khổ"),(.48,"Kiếm B.F.")]
        bars=[(.35,.365)]
        slots=[y for y,_ in parts]
        pick=bot._next_item(parts,team,bars,slots,100)
        self.assertIsNotNone(pick)
        self.assertEqual(pick[3]["item"],"Hextech Gunblade")
        parts.append((.53,"Áo Choàng Bạc"))
        self.assertEqual(bot._next_item(parts,team,bars,slots+[.53],100)[3]["item"],"Bloodthirster")

    def test_enemy_bars_override_false_bench_in_fight(self):
        from pathlib import Path
        folder = Path(".runtime/watch1797920088")
        if not (folder/"1797920951.png").exists():
            self.skipTest("Local replay unavailable")
        for stamp in [1797920951,1797920953,1797920955,1797920959,1797920961]:
            self.assertTrue(AutoPlayer.detect_combat(folder/f"{stamp}.png"),stamp)
        self.assertFalse(AutoPlayer.detect_combat(folder/"1797920931.png"))

    def test_carry_craft_before_optional_bench_check(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        bot=AutoPlayer()
        bot.set_enabled(True)
        bot._board_names={(.3,.4):"Jax"}
        team=dict(units=["Jax"],carry="Jax",name="Jax",is_locked=True,
                  core_items={"Jax":["Bloodthirster"]})
        st=GameState(stage="3-6",hp=64,level=6,locked_comp="Jax",screen_mode="planning_or_combat")
        bot._slot_items={.29:"Kiếm B.F.",.34:"Áo Choàng Bạc",.39:"Găng Đấu Tập",.44:"Cung Gỗ"}
        bot._run_input=lambda args:(True,"")
        bot.detect_combat=lambda path:False
        bot.detect_item_slots=lambda path:list(bot._slot_items)
        bot._read_inventory=lambda path,slots:None
        bot.detect_units=lambda path:([],[(.3,.355)])
        bot._manage_roster=lambda *a:{"action":"optional"}
        with TemporaryDirectory() as tmp:
            bot._identity_path=Path(tmp)/"id"
            bot._identity_loaded=True
            move=bot.step(st,{"top_comps":[team]},None,None,[],123,now=100,image_path="mock")
        self.assertIn("Jax",move["action"])
        self.assertEqual(bot._craft["item"],"Bloodthirster")

    def test_rod_next_to_consumables(self):
        from pathlib import Path
        frame = Path(".runtime/watch1797920088/1797921116.png")
        if not frame.exists():
            self.skipTest("Local replay unavailable")
        bot = AutoPlayer()
        bot._read_inventory(frame,bot.detect_item_slots(frame))
        self.assertEqual(bot._slot_items.get(.436),"Gậy Quá Khổ")
        self.assertNotIn(.341,bot._slot_items)

    def test_luden_on_visible_team_unit(self):
        bot=AutoPlayer()
        bot._board_names={(.3,.4):"Kennen",(.5,.4):"Ahri"}
        team=dict(units=["Jax","Kennen"])
        title=bot._tooltip_title([dict(box=[.05,.5,.12,.05],text="Bão Tố Luden")])
        self.assertEqual(title,"Bão Tố Luden")
        self.assertIsNone(bot._spare_holder(title,team,[(.5,.355)]))
        self.assertEqual(bot._spare_holder(title,team,[(.3,.355),(.5,.355)])[0],"Kennen")
        bot._equipped={"Kennen":{"luden's tempest"}}
        self.assertIsNone(bot._spare_holder(title,team,[(.3,.355)]))

    def test_critical_gear_uses_fresh_hp(self):
        for hp,fresh,expected in [(22,True,True),(35,True,True),(36,True,False),(22,False,False)]:
            bot=AutoPlayer()
            bot.set_enabled(True)
            bot._identity_loaded=True
            bot._identity_path=unittest.mock.MagicMock()
            bot._slot_items={.29:"Kiếm B.F.",.34:"Gậy Quá Khổ"}
            bot.detect_combat=lambda path:False
            bot.detect_item_slots=lambda path:list(bot._slot_items)
            bot._read_inventory=lambda path,slots:None
            bot.detect_units=lambda path:([],[])
            bot._manage_roster=lambda *a:{"action":"optional"}
            st=GameState(stage="4-4",hp=hp,hp_fresh=fresh,level=8,screen_mode="planning_or_combat")
            with patch.object(bot,"_next_item",return_value=None) as choose, patch.object(bot,"_run_input",return_value=(True,"")):
                bot.step(st,{"top_comps":[TEAM]},None,None,[],123,now=100,image_path="mock")
                self.assertEqual(choose.call_args.kwargs["emergency"],expected)

    def test_late_jax_uses_rare_rageblade_only_in_emergency(self):
        bot=AutoPlayer()
        bot._board_names={(.3,.4):"Jax"}
        bot._equipped={"Jax":{"hand of justice","hextech gunblade"}}
        team=dict(units=["Jax"],carry="Jax",is_locked=True,stage="4-5")
        known=[(.293,"Cung Gỗ"),(.436,"Gậy Quá Khổ"),(.484,"Kiếm B.F."),(.532,"Kiếm B.F.")]
        args=(known,team,[(.3,.355)],[y for y,_ in known],100)
        self.assertIsNone(bot._next_item(*args))
        plan=bot._next_item(*args,emergency=True)
        self.assertEqual(plan[3]["item"],"Guinsoo's Rageblade")
        self.assertEqual(plan[2][0],"Jax")

    def test_recheck_duplicates_when_geared_carry_missing(self):
        bot=AutoPlayer()
        bot._board_names={(.31,.459):"Kennen",(.659,.417):"Kennen"}
        bot._equipped={"Jax":{"hextech gunblade"}}
        team=dict(units=["Jax","Kennen"],carry="Jax",is_locked=True)
        bars=[(.31,.41),(.659,.368)]
        self.assertIsNone(bot._recheck_carry(team,[]))
        self.assertEqual(bot._recheck_carry(team,bars),(.31,.459))
        bot._inspected.add((.31,.459))
        self.assertEqual(bot._recheck_carry(team,bars),(.659,.417))
        bot._board_names[(.31,.459)]="Jax"
        self.assertIsNone(bot._recheck_carry(team,bars))

    def test_missing_carry_after_transition_checks_planned_hex(self):
        bot=AutoPlayer()
        bot._equipped={"Jax":{"hextech gunblade"}}
        team=dict(units=["Jax","Kennen"],carry="Jax",is_locked=True,cells={"Jax":15})
        bot._board_names={(.31,.459):"Kennen"}
        bars=[(.31,.41)]
        self.assertEqual(bot._recheck_carry(team,bars),(.31,.459))
        bot._board_names.clear()
        self.assertEqual(bot._recheck_carry(team,bars),(.309,.47))
        bot._inspected.add((.31,.459))
        self.assertIsNone(bot._recheck_carry(team,bars))

    def test_last_drag_before_combat(self):
        bot=AutoPlayer()
        bot.set_enabled(True)
        bot._identity_loaded=True
        bot._identity_path=unittest.mock.MagicMock()
        bot._equip_check=("Jax","Guinsoo's Rageblade",5,100)
        bot.detect_item_slots=lambda path:[.293,.341,.388,.436]
        bot.bench_slots=lambda path:[]
        bot.detect_combat=lambda path:True
        bot._run_input=unittest.mock.MagicMock(return_value=(True,""))
        st=GameState(stage="5-2",hp=7,level=8,screen_mode="planning_or_combat")
        bot.step(st,{"top_comps":[TEAM]},None,None,[{"text":"Giao Tranh"}],123,now=101,image_path="mock")
        self.assertIn("guinsoo's rageblade",bot._equipped.get("Jax",set()))
        self.assertIsNone(bot._equip_check)
        self.assertFalse(any(c.args[0][0]=="drag" for c in bot._run_input.call_args_list))

    def test_expired_drag_cannot_claim_later_inventory_change(self):
        bot=AutoPlayer()
        bot._equip_check=("Jax","Guinsoo's Rageblade",5,100)
        bot._confirm_item([.293,.341,.388,.436],120)
        self.assertNotIn("Jax",bot._equipped)

    def test_blue_capacity_with_pve_monsters_is_planning(self):
        from pathlib import Path
        frame=Path(".runtime/watch1797924752/1797924920.png")
        if not frame.exists():
            self.skipTest("Local replay unavailable")
        self.assertFalse(AutoPlayer.detect_combat(frame))
