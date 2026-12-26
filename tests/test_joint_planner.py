import unittest

from coach.joint_planner import candidate_plans
from coach.parser import GameState, ShopSlot


class CandidatePlansTests(unittest.TestCase):
    def test_per_comp_items_are_independent_and_respect_inventory(self):
        state = GameState(stage="3-2", level=6, gold=12, hp=80,
                          board=["Ashe 2★", "Ekko 1★"], bench=[],
                          shop=[ShopSlot(name="Ashe", cost=2), ShopSlot(name="Ekko", cost=3)])
        comps = [
            {"name": "Ashe", "score": 10, "units": ["Ashe", "Ekko"], "carry": "Ashe",
             "front": ["Ekko"], "core_items": {"Ashe": ["Giant Slayer"]}, "playstyle": "Fast 8"},
            {"name": "Ekko", "score": 9, "units": ["Ashe", "Ekko"], "carry": "Ekko",
             "front": ["Ekko"], "core_items": {"Ekko": ["Giant Slayer"]}, "playstyle": "Fast 8"},
        ]
        items = ["B.F. Sword", "Recurve Bow"]
        plans = candidate_plans(state, comps, items)
        self.assertEqual([p["comp"] for p in plans], ["Ashe", "Ekko"])
        self.assertEqual(plans[0]["items"][0]["holder"], "Ashe")
        self.assertEqual(plans[1]["items"][0]["holder"], "Ekko")
        self.assertEqual(plans[0]["buy"], ["Ashe", "Ekko"])
        self.assertEqual(plans[0]["legal_actions"], ["save", "level", "roll"])
        self.assertEqual(candidate_plans(state, comps, ["B.F. Sword"])[0]["items"], [])

    def test_stale_shop_disallows_purchases_and_full_bench_disallows_more(self):
        state = GameState(stage="4-2", gold=40, level=7, board=["Ashe"],
                          bench=["unit"] * 9, shop=[ShopSlot(name="Ashe", cost=2)],
                          shop_fresh=False)
        comp = {"name": "Ashe", "score": 1, "units": ["Ashe"], "carry": "Ashe",
                "front": [], "core_items": {}, "playstyle": "Fast 8"}
        self.assertEqual(candidate_plans(state, [comp], [])[0]["buy"], [])
        self.assertEqual(candidate_plans(state, [comp], [])[0]["legal_actions"], ["save", "level"])


if __name__ == "__main__":
    unittest.main()
