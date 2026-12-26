import unittest
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from coach.autoplay import AutoPlayer
from coach.roster import sale_candidate, upgrade
from coach.decision_engine import shop_marks
from coach.parser import GameState, ShopSlot


class RosterTests(unittest.TestCase):
    def setUp(self):
        self.bot = AutoPlayer()
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.bot._identity_path = Path(folder.name) / 'ids'
        self.bot.set_enabled(True)
        self.bot._run_input = lambda args: (True, '')
        self.state = GameState(stage='3-3', level=6, gold=25, screen_mode='planning_or_combat',
                               shop=[ShopSlot(slot=1, name='Kennen', cost=1)])
        self.comp = dict(units=['Kennen','Qiyana'], carry='Qiyana', front=['Kennen'])
        self.extras = {'top_comps':[self.comp], 'shop_marks':shop_marks(
            self.state,[self.comp],Counter(),lambda _:1)}

    def test_two_deployed_lillias(self):
        self.state.shop.append(ShopSlot(slot=2,name='Lillia',cost=1))
        marks = shop_marks(self.state,[self.comp],Counter(Lillia=2),lambda _:1)
        self.assertEqual(marks[1]['label'], 'LÊN 2★')
        self.assertEqual(marks[1]['buy_order'], 0)

    def test_panel_follows_hp(self):
        for y in (.369, .533):
            rows = [dict(text='Jax',box=[.88,y-.02,.03,.01]),
                    dict(text='750 / 750',box=[.91,y,.05,.01])]
            self.assertEqual(self.bot._panel_name(rows), 'Jax')
            self.assertFalse(self.bot._panel_name(rows[:1]))

    def test_hidden_slots_are_not_free(self):
        self.bot._seen_slots = set(range(8))
        self.assertTrue(self.bot._unstable_slots({0,1,7}))
        self.assertEqual(len(self.bot._seen_slots),8)
        self.assertFalse(self.bot._unstable_slots(set(range(7))))

    def test_keep_pair_field_core_and_shop(self):
        bench = dict(enumerate(['Taric','Taric','Qiyana','Kennen','Bard','Olaf','Jax']))
        costs = dict.fromkeys(bench.values(),1)
        self.assertEqual(sale_candidate(bench,{(.5,.4):'Olaf'}, self.comp, costs,
                                        {}, {'Bard'}, set()), (6,'Jax'))

    def test_pivot_after_stage_two(self):
        args = ({0:'Kennen'},{(.5,.4):'Olaf'},self.comp)
        values = ({'Kennen':'front'}, {'Kennen':1,'Olaf':1}, {})
        self.assertIsNone(upgrade(*args,2,*values))
        self.assertEqual(upgrade(*args,3,*values),(0,(.5,.4),'Kennen','Olaf'))
        self.assertIsNone(upgrade(*args,3,*values,{('Kennen','Olaf')}))

    def run_step(self, count, combat=False):
        slots = [self.bot._bench_xy(i) for i in range(count)]
        with patch.object(self.bot, 'bench_slots',return_value=slots), \
                patch.object(self.bot,'detect_combat',return_value=combat), \
                patch('coach.autoplay.load_json',return_value={'board_drag': False, 'auto_equip':False}):
            return self.bot.step(self.state,self.extras,None,None,[],123,now=100)

    def test_eighth_slot_leaves_room_for_core(self):
        self.assertIn('Kennen',str(self.run_step(8)))
        self.assertIsNotNone(self.bot._pending_buys)

    def test_no_flex_on_crowded_bench(self):
        self.extras['shop_marks'][0]['mark']='flex'
        self.run_step(7)
        self.assertIsNone(self.bot._pending_buys)

    def test_no_roll_past_full_bench(self):
        self.extras['econ']={'action':'roll','rolls':3}
        self.run_step(9)
        self.assertFalse(self.bot._roll_budget)
        self.assertIsNone(self.bot._pending_buys)

    def test_buy_during_fight_when_space_known(self):
        self.bot._seen_slots = set(range(8))
        self.run_step(0,True)
        self.assertEqual(self.bot._pending_buys['names'],['Kennen'])

    def test_locked_comp_rejects_non_core_even_for_pairs(self):
        self.comp['is_locked'] = True
        self.state.shop.append(ShopSlot(slot=2,name='Bard',cost=3))
        marks = shop_marks(self.state,[self.comp,{'units':['Bard']}],Counter(Bard=2),lambda _:1)
        self.assertEqual([m['mark'] for m in marks], ['buy','skip'])
        self.assertIsNone(upgrade({0:'Bard'},{(.3,.6):'Lillia',(.4,.6):'Lillia'},
                                  self.comp,3,{'Bard':'back'},{},{}))

    def test_commit_with_deployed_carry_and_support(self):
        from coach.meta_scorer import commit_ready
        self.comp['units'].append('Ekko')
        self.assertTrue(commit_ready(self.comp,'3-5',['Qiyana','Kennen'],['Ekko']))
        self.assertFalse(commit_ready(self.comp,'3-5',['Kennen'],['Ekko','Qiyana']))
        self.assertFalse(commit_ready(self.comp,'3-5',['Qiyana'],['Kennen','Kennen']))

    def test_tank_uses_surplus_defensive_recipe(self):
        self.bot._board_names = {(.4,.4):'Kennen',(.5,.4):'Qiyana'}
        result = self.bot._next_item([(.29,'Đai Khổng Lồ'),(.34,'Áo Choàng Bạc')],
                                     self.comp,[(.4,.355),(.5,.355)],[.29,.34],100)
        self.assertEqual(result[2][0],'Kennen')
        self.assertEqual(result[-1]['item'],'Evenshroud')

    def test_shop_finishes_pair_before_filler(self):
        self.state.stage = "2-1"
        self.state.gold = 2
        self.state.shop.extend(ShopSlot(slot=i,name='Sett',cost=1) for i in (2,3))
        marks = shop_marks(self.state,[self.comp],Counter(Sett=1),lambda _:1)
        self.assertEqual([m['affordable'] for m in marks], [False,True,True])
        self.assertEqual([m['label'] for m in marks[1:]],['LÊN 2★']*2)

    def test_critical_hp_buys_full_level_then_rolls(self):
        from coach.decision_engine import econ_decision
        self.comp.update(playstyle='lvl 6',fit_level='strong')
        for level,gold,xp in [(6,123,'12/36'),(7,65,'32/60')]:
            state=GameState(stage='4-2',level=level,hp=13,gold=gold,xp=xp)
            plan=econ_decision(state,self.comp)
            cost = 24 if level == 6 else 28
            self.assertEqual((plan['action'],plan['level_target'],plan['reserve']),('level',level+1,gold-cost))
            state.level, state.gold, state.xp = 8, gold-cost, '0/80'
            plan = econ_decision(state,self.comp)
            self.assertEqual((plan['action'],plan['reserve'],plan['rolls']),('roll',0,state.gold//2))

    def test_low_hp_reserve_and_xp_validation(self):
        from coach.decision_engine import econ_decision
        state = GameState(stage='4-1',level=6,hp=23,gold=87,xp='10/36')
        self.assertEqual(econ_decision(state,None)['reserve'],59)
        state.xp_fresh = False
        self.assertEqual(econ_decision(state,None)['action'],'roll')
        state.xp_fresh = True
        state.gold = 51
        self.assertEqual(econ_decision(state,None)['action'],'roll')
        state.hp = 8
        self.assertEqual(econ_decision(state,None)['action'],'level')
        state.gold = 43
        self.assertEqual(econ_decision(state,None)['action'],'roll')

    def test_last_match_urgent_level_before_bench_checks(self):
        from coach.decision_engine import econ_decision
        self.state = GameState(stage='4-2',hp=8,level=6,gold=98,xp='12/36',screen_mode='planning_or_combat')
        self.extras = {'econ':econ_decision(self.state,None)}
        lines = [dict(text='Mua XP', box=[.15,.84,.08,.02])]
        with patch('coach.autoplay.time.sleep'), patch.object(self.bot,'bench_slots',return_value=[]):
            move = self.bot.step(self.state,self.extras,None,None,lines,123,now=100)
        self.assertTrue(move['ok'])
        self.assertEqual(self.bot._xp_budget['4-2'],5)

    def test_critical_roll_past_old_budget(self):
        self.bot._roll_budget['4-2']=14
        self.state.stage='4-2'
        self.state.hp=13
        self.extras={'shop_marks':[], 'econ':{'action':'roll','reserve':0,'rolls':32}}
        with patch('coach.autoplay.time.sleep'):
            self.run_step(4)
        self.assertEqual(self.bot._roll_budget['4-2'],15)

    def test_no_duplicate_after_inventory_confirmation(self):
        self.bot._board_names = {(.4,.4):'Kennen',(.5,.4):"K'Sante"}
        self.bot._equip_check = ("K'Sante",'Giáp Vai Nguyệt Thần',4,100)
        self.bot._confirm_item([.29,.34,.39,.44],101)
        self.assertEqual(self.bot._equipped,{})
        self.bot._confirm_item([.29,.34,.39],102)
        bars = [(.4,.355),(.5,.355)]
        self.assertEqual(self.bot._equip_plan('Evenshroud',self.comp,bars)[0],'Kennen')
        self.bot._equipped["Kennen"] = {'evenshroud'}
        self.assertIsNone(self.bot._equip_plan('Evenshroud',self.comp,bars))

    def test_contest_only_tracks_shortlist(self):
        from coach.scouting import Scout, targets
        from coach.meta_scorer import commit_ready
        self.comp.update(units=['Qiyana','Ekko','Kennen','Lucian'],three_star=['Ekko'],is_locked=True)
        self.assertEqual(targets([self.comp,{'carry':'Jhin','units':['Jhin']}]),{'Qiyana','Ekko','Kennen'})
        sc=Scout()
        for player in ['a','b','a']:
            sc.update(player,'2-5',{'Qiyana':1})
        copies,houses=sc.counts('3-2')
        self.assertEqual((copies['Qiyana'],houses['Qiyana']),(2,2))
        self.comp.update(carry_rivals=houses['Qiyana'])
        self.assertFalse(commit_ready(self.comp,'3-2',['Qiyana','Kennen'],['Ekko']))
        self.assertFalse(sc.counts('4-2')[0])

    def test_live_metatft_build_has_distinct_items(self):
        from coach.meta_scorer import load_meta_comps
        comp=next(c for c in load_meta_comps() if c['name']=='Renegade Qiyana')
        self.assertEqual(len(set(comp['core_items']['Qiyana'])),3)

    def test_reroll_weak_cards_without_losing_best(self):
        from coach.augment_advisor import reset_slot
        p=Path('.runtime/match_2043/1797861281.jpg')
        if not p.exists():
            self.skipTest('No local replay')
        self.assertEqual(reset_slot(p,[4,2,1],set(),0,[])[0],2)
        self.assertEqual(reset_slot(p,[4,2,1],{2},2,[])[0],1)
        self.assertIsNone(reset_slot(p,[4,2,1],{1,2},3,[]))
        self.assertEqual(reset_slot(p,[7,2,1],set(),0,[])[0],2)
        self.assertIsNone(reset_slot(p,[4,2,1],set(),0,[dict(text='6',box=[.59,.04,.01,.02])]))

    def test_live_enemy_panel_and_inventory(self):
        import json
        from coach.scouting import away_screen,pixels,players,self_row
        folder=Path('.runtime/match_2043')
        if not (folder/'read2.json').exists():
            self.skipTest('No local scouting frames')
        home=pixels(folder/'initial.png')
        self.assertFalse(away_screen(home))
        self.assertTrue(away_screen(pixels(folder/'read2.png')))
        def lines(key):
            return json.loads((folder/f'{key}.json').read_text())['rois']['full']['lines']
        self.assertIn(1,players(lines('initial'),self_row(home)))
        self.assertEqual(self.bot._panel_name(lines('read2')),'Sett')
        image=folder/'1797861104.jpg'
        self.bot._read_inventory(image,self.bot.detect_item_slots(image))
        self.assertEqual(Counter(self.bot._slot_items.values()),Counter({'Đai Khổng Lồ':3,'Áo Choàng Bạc':1,'Cung Gỗ':1}))

    def test_scout_only_counts_target_and_returns_home(self):
        from coach import scouting
        import json
        folder = Path('.runtime/match_2043')
        if not (folder/'read2.json').exists():
            self.skipTest('No local scouting frames')
        def read(name):
            return json.loads((folder/f'{name}.json').read_text())['rois']['full']['lines']
        for carry in ('Sett','Ashe'):
            sc = scouting.Scout()
            self.state.stage='2-1'
            calls = []
            self.bot._run_input = lambda args:(calls.append(args) or (True,''))
            with patch.object(self.bot,'detect_combat',return_value=True):
                scouting.sample(sc,self.bot,self.state,{'top_comps':[{'carry':carry,'units':[carry]}]},
                                read('initial'),3939,folder/'initial.png',
                                lambda:scouting.pixels(folder/'read2.png'),lambda:read('read2'))
            self.assertEqual(sc.counts('2-1')[0],Counter(Sett=1) if carry=='Sett' else Counter())
            self.assertEqual(calls[-1][-1],'0.9120')
            self.assertLessEqual(len(calls),4)

    def test_role_preserving_early_upgrade(self):
        self.assertEqual(upgrade({1:'Taric'},{(.4,.4):'Olaf'},self.comp,2,{'Taric':'front'},
                                 {'Taric':1,'Olaf':2},{'Taric':3}), (1,(.4,.4),'Taric','Olaf'))

    def test_training_progress_table(self):
        import json,fcntl
        from coach.training_status import training_status
        with TemporaryDirectory() as tmp:
            runtime=Path(tmp)
            folder=runtime/'training'
            folder.mkdir()
            (folder/'status.json').write_text(json.dumps({'phase':'training','log_start':0,'iters':40}))
            (runtime/'continuous.log').write_text('    20    \x1b[1m1.533 ▼\x1b[0m  377 1.1k\n')
            with (folder/'lock').open('w') as locked:
                fcntl.flock(locked,fcntl.LOCK_EX)
                self.assertEqual(training_status(runtime)['step'],20)
            self.assertEqual(training_status(runtime)['phase'],'off')

    def test_single_attempt_to_merge_when_full(self):
        self.bot._bench_names = {0:'Kennen',1:'Kennen'}
        self.state.stage='2-2'
        self.extras['shop_marks'] = shop_marks(self.state,[self.comp],Counter(Kennen=2),lambda _:1)
        self.run_step(9)
        self.assertIn('Kennen',self.bot._merge_attempts)
        self.assertIsNone(self.run_step(9))

    def test_preserve_high_score_and_refresh_both_other_cards(self):
        from coach.augment_advisor import score_augments_instant
        from coach.meta_scorer import load_meta_comps
        frame=Path('.runtime/check_augment/1797862186.jpg')
        if not frame.exists():
            self.skipTest('No saved 3-2 frame')
        self.state.screen_mode='augment'
        self.state.stage='3-2'
        self.state.augments=['Cặp Đôi Hoàn Cảnh: 30 Giáp','Hộp Mù II: mất 12 vàng',
                             'Túi Đồ Cỡ Đại: Nhận 3 trang bị và 2 vàng']
        comp=next(c for c in load_meta_comps() if c['name']=='Annie Arcanist')
        scores=score_augments_instant(self.state,self.state.augments,[comp])['scores']
        self.assertLess(scores[1],0)
        self.assertGreaterEqual(scores[2],6)
        def run(now):
            return self.bot.step(self.state,{},None,{'plan':{'pick':3},'instant_scores':scores},
                                 [],3939,now=now,image_path=frame)
        self.assertIn('Đổi lõi yếu ô 2',run(100)['action'])
        self.assertIsNone(run(100.4))
        self.state.augments[1]='Lõi mới'
        self.assertIn('Đổi lõi yếu ô 1',run(101)['action'])
        self.state.augments[0]='Lõi mới khác'
        self.assertIn('Chọn lõi #3',run(103)['action'])

    def test_no_scout_cost_during_planning(self):
        from coach import scouting
        with patch.object(self.bot,"detect_combat",return_value=False), patch.object(scouting,"pixels") as read:
            scouting.sample(scouting.Scout(),self.bot,self.state,self.extras,[],42,"mock",None,None)
            read.assert_not_called()

    def test_scout_return_survives_restart_only_after_own_click(self):
        from coach.scouting import Scout
        import os
        with TemporaryDirectory() as folder:
            marker=Path(folder)/"return"
            scout=Scout(marker)
            self.assertFalse(scout.returning)
            scout.returning=True
            resumed=Scout(marker)
            self.assertTrue(resumed.returning)
            resumed.returning=False
            self.assertFalse(Scout(marker).returning)
            resumed.returning=True
            os.utime(marker,(1,1))
            self.assertFalse(Scout(marker).returning)

    def test_empty_slot_before_repeated_loot_and_optional_inspection(self):
        self.bot._identity_loaded=True
        self.bot._last_stage=self.state.stage
        self.bot._bench_names={0:"Kennen",1:"Gnar"}
        self.bot._board_names={(.3,.61):"Lux"}
        self.bot.bench_slots=lambda p:[(.219,.71),(.2815,.71)]
        self.bot.detect_units=lambda p:([],[(.3,.565)])
        self.bot.detect_combat=lambda p:False
        self.bot.detect_item_slots=lambda p:[]
        self.bot._read_inventory=lambda *a:None
        self.bot._unstable_slots=lambda *a:False
        self.bot._manage_roster=lambda *a:{"action":"optional"}
        self.bot._orb_target={"xy":(.56,.38),"t":98}
        self.state.level=self.state.max_board=2
        move=self.bot.step(self.state,{"top_comps":[self.comp]},None,None,[],123,now=100,image_path="mock")
        self.assertIn("Thử đưa Kennen",move["action"])
        self.assertIsNotNone(self.bot._pending_place)

    def test_carry_drag_timeout_near_capacity_checks_swap_before_roll(self):
        b=self.bot
        b._identity_loaded=True
        b._last_stage=self.state.stage
        b._bench_names={0:"Qiyana"}
        b._board_names={(.3,.61):"Lux"}
        b.bench_slots=lambda p:[(.219,.71)]
        b.detect_units=lambda p:([],[(.3,.565)])
        b.detect_combat=lambda p:False
        b.detect_item_slots=lambda p:[]
        b._read_inventory=lambda *a:None
        b._unstable_slots=lambda *a:False
        b._pending_place=dict(idx=0,name="Qiyana",target=(.55,.61),t=98)
        self.state.level=self.state.max_board=2
        extras={"top_comps":[self.comp],"econ":{"action":"roll"}}
        with patch.object(b,"_check_slot",return_value={"action":"verify"}) as check:
            def act(t):
                return b.step(self.state,extras,None,None,[],123,now=t,image_path="mock")
            self.assertIn("Chờ xác nhận",act(100)["action"])
            self.assertEqual(act(102)["action"],"verify")
            self.assertEqual(check.call_args.kwargs["incoming"],"Qiyana")


class SurvivalTests(unittest.TestCase):
    def test_buy_deployed_pair_late(self):
        s=GameState(stage="4-2",gold=5,hp=8,hp_fresh=True,shop=[ShopSlot(slot=1,name="Nasus",cost=1)])
        comp=dict(units=["Vayne"],carry="Vayne")
        def mark():
            return shop_marks(s,[comp],Counter(Nasus=2),lambda _:1)[0]["mark"]
        self.assertEqual(mark(),"buy")
        s.hp_fresh=False
        self.assertNotEqual(mark(),"buy")
        s.hp_fresh=True
        comp["is_locked"]=True
        self.assertEqual(mark(),"skip")

    def test_full_board_rejection_allows_carry_check_with_missing_bar(self):
        b=AutoPlayer()
        b._place_blocked_stage="4-2"
        b._bench_full_stage="4-2"
        b._board_names={(.5,.61):"Varus"}
        b._bench_names={4:"Vayne"}
        b.detect_units=lambda path:([],[(.5,.565)])
        s=GameState(stage="4-2",level=7,gold=4,hp=8)
        comp=dict(units=["Vayne"],carry="Vayne",front=[])
        b._bench_names.update({i:"Nasus" for i in range(4)})
        with patch.object(b,"_check_slot",return_value="checked") as check:
            self.assertEqual(b._manage_roster(1,s,{"top_comps":[comp]},[],"mock",set(range(9)),False,False,10),"checked")
            self.assertEqual(check.call_args.kwargs["incoming"],"Vayne")

    def test_critical_unlocked_carry_uses_supported_recipe(self):
        b=AutoPlayer()
        b._board_names={(.5,.61):"Vayne"}
        parts=[(.29,"Kiếm B.F."),(.34,"Gậy Quá Khổ")]
        args=parts,dict(stage="4-2",units=["Vayne"],carry="Vayne"),[(.5,.565)],[.29,.34],100
        self.assertIsNone(b._next_item(*args))
        self.assertEqual(b._next_item(*args,emergency=True)[3]["item"],"Hextech Gunblade")
