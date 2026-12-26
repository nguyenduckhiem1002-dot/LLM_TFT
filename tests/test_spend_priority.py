import unittest
from unittest.mock import Mock, patch
from coach.autoplay import AutoPlayer
from coach.parser import GameState, ShopSlot


class SpendPriority(unittest.TestCase):
    def setUp(self):
        self.bot = b = AutoPlayer()
        b.set_enabled(True)
        b._identity_loaded = True
        b._sync_identity = Mock()
        b._run_input = Mock(return_value=(True, ''))
        b.detect_combat = Mock(return_value=False)
        b.bench_slots = Mock(return_value=[b._bench_xy(i) for i in range(3)])
        b.detect_units = Mock(return_value=([], [(.3+i*.06,.4) for i in range(7)]))
        b._read_inventory = Mock()
        b._slot_items = {.29:'Giáp Lưới', .34:'Gậy Quá Khổ', .39:'Cung Gỗ', .44:'Kiếm B.F.'}
        b.detect_item_slots = Mock(return_value=list(b._slot_items))
        b._recheck_carry = Mock(return_value=None)
        b._equip_plan = Mock(return_value=('Nasus',(.3,.445)))
        b._manage_roster = Mock(return_value=None)
        b.detect_gold_orbs = Mock(return_value=[])
        b.detect_loot = Mock(return_value=[])
        self.st = GameState(stage='5-2', hp=20, gold=62, level=7, screen_mode='planning_or_combat',
                            shop=[ShopSlot(slot=1,name='Kennen',cost=1)])
        self.ex = dict(econ=dict(action='roll',rolls=31,reserve=0),shop_marks=[])
        for p in (patch('coach.autoplay.time.sleep'),patch('coach.autoplay.load_json',return_value={'board_drag':False})):
            p.start()
            self.addCleanup(p.stop)

    def step(self,t):
        return self.bot.step(self.st,self.ex,None,None,[],123,now=t,image_path='mock')

    def test_low_hp_roll_before_gear_without_skipping_a_buy(self):
        self.assertIn('Roll',self.step(100)['action'])
        self.assertFalse(self.bot._craft)
        self.st.gold -= 2
        self.ex['shop_marks']=[dict(name='Kennen',slot=1,mark='buy',affordable=True)]
        self.assertIn('Kennen',self.step(101)['action'])
        self.assertEqual(self.bot._roll_budget['5-2'],1)

    def test_excess_gold_ignores_gear_but_respects_reserve(self):
        self.st.hp=95
        self.st.gold=163
        self.ex['econ']['reserve']=30
        self.assertIn('Roll',self.step(100)['action'])
        self.st.gold=31
        self.step(102)
        self.assertEqual(self.bot._roll_budget['5-2'],1)

    def test_stale_hp_does_not_spend(self):
        self.st.hp_fresh=False
        self.step(100)
        self.assertFalse(self.bot._roll_budget)

    def test_failed_recipe_not_restarted_when_icons_move(self):
        b=self.bot
        parts=[(.29,'Giáp Lưới'),(.34,'Gậy Quá Khổ')]
        *_, b._craft=b._next_item(parts,{},[],[.29,.34],100)
        self.assertIsNone(b._next_item(parts[::-1],{},[],[.29,.34],106))
        b._equip_plan.return_value=('Braum',(.4,.445))
        self.assertIsNotNone(b._next_item(parts,{},[],[.29,.34],107))

    def test_timeout_blocks_complete_item_for_same_holder(self):
        b=self.bot
        b._equip_check=('Nasus','Evenshroud',4,100)
        b._confirm_item([.29,.34,.39,.44],106)
        self.assertIsNone(b._next_item([(.39,'Giáp Vai Nguyệt Thần')],{},[],[.39],107))
        self.assertFalse(b._equipped)

    def test_old_shop_ocr_cannot_trigger_roll(self):
        from coach.parser import parse_ocr_to_state
        old = parse_ocr_to_state({'rois':{}}, self.st)
        self.assertFalse(old.shop_fresh)
        self.st.shop_fresh=False
        self.step(100)
        self.assertFalse(self.bot._roll_budget)

    def test_full_bench_cannot_roll(self):
        self.bot.bench_slots.return_value=[self.bot._bench_xy(i) for i in range(9)]
        self.step(100)
        self.assertFalse(self.bot._roll_budget)

    def test_can_finish_two_identical_parts_then_resume_roll(self):
        b=self.bot
        b._roll_budget[self.st.stage]=3
        b._slot_items={.29:'Kiếm B.F.',.34:'Kiếm B.F.'}
        b.detect_item_slots.side_effect=lambda p:list(b._slot_items)
        self.assertIn('Thử lắp',self.step(100)['action'])
        self.assertEqual(b._craft['item'],'Deathblade')
        self.assertIn('Thử lắp',self.step(102)['action'])
        self.assertIsNone(b._craft)
        self.assertIn('Roll',self.step(104)['action'])
        self.assertIn('deathblade',b._equipped['Nasus'])

    def test_pending_gear_never_blocks_critical_level(self):
        self.bot._equip_check=('Nasus','Evenshroud',4,99)
        self.ex['econ']=dict(action='level',xp_cost=8,reserve=54)
        self.st.xp='28/36'
        self.assertTrue(self.step(100)['ok'])
        self.assertIn('5-2',self.bot._xp_budget)

    def test_pending_buy_prevents_roll(self):
        self.bot._pending_buys={'names':['Kennen'],'before':set(range(3)), 'time':99.5}
        self.step(100)
        self.assertFalse(self.bot._roll_budget)

    def test_unconfirmed_roll_does_not_starve_gear(self):
        self.assertIn('Roll',self.step(100)['action'])
        self.assertIn('Roll',self.step(103)['action'])
        self.assertIn('Thử lắp',self.step(106)['action'])
        self.assertEqual(self.bot._roll_budget['5-2'],2)

    def test_unconfirmed_part_blocks_new_recipe_for_same_unit(self):
        b=self.bot
        parts=[(.29,'Giáp Lưới'),(.34,'Gậy Quá Khổ')]
        *_, b._craft=b._next_item(parts,{},[],[.29,.34],100)
        changed=[(.39,'Giáp Lưới'),(.44,'Kiếm B.F.')]
        self.assertIsNone(b._next_item(changed,{},[],[.39,.44],106))
        b._equip_plan.return_value=('Braum',(.4,.445))
        self.assertIsNotNone(b._next_item(changed,{},[],[.39,.44],107))
