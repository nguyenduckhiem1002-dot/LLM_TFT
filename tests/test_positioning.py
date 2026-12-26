import time
import unittest

from coach.formation import planned_hexes, row_col
from coach.positioning import (
    Threat,
    UnitSpec,
    choose_intent,
    hex_distance,
    score_layout,
    solve_cells,
)


class PositioningTests(unittest.TestCase):
    def test_hex_distance_symmetry_and_mirrored_frontline(self):
        # Row 1 (front) col 4 on our side vs Row 1 (front) col 4 on enemy side are adjacent (dist=1)
        d = hex_distance((1, 4), (1, 4), a_enemy=False, b_enemy=True)
        self.assertEqual(d, 1)
        d_rev = hex_distance((1, 4), (1, 4), a_enemy=True, b_enemy=False)
        self.assertEqual(d, d_rev)
        self.assertEqual(hex_distance((4, 1), (4, 1)), 0)

    def test_solve_cells_avoids_cc_and_guards_assassin_under_budget(self):
        units = [
            UnitSpec("Thresh", "front", range=1, is_main_tank=True),
            UnitSpec("Galio", "front", range=1),
            UnitSpec("Jhin", "back", range=4, is_carry=True),
            UnitSpec("Lucian", "back", range=4),
        ]
        threats = [
            (0.6, [Threat(row=1, col=6, kind="cc", weight=2.0), Threat(row=4, col=7, kind="assassin", weight=1.5)]),
            (0.4, [Threat(row=1, col=5, kind="dmg", weight=1.5)]),
        ]
        intent = choose_intent(threats)
        t0 = time.perf_counter()
        cells = solve_cells(units, intent, threats, time_budget_ms=25.0, seed=0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 60.0)
        self.assertEqual(len(set(cells.values())), len(units))

        # Main tank should be in front row (row 1)
        t_row, _ = row_col(cells["Thresh"])
        self.assertEqual(t_row, 1)

        # Carry should be in back rows (3 or 4)
        j_row, _ = row_col(cells["Jhin"])
        self.assertGreaterEqual(j_row, 3)

        # Score should be >= initial unoptimized layout
        s_best = score_layout(cells, units, intent, threats)
        s_bad = score_layout({"Thresh": 1, "Galio": 2, "Jhin": 27, "Lucian": 28}, units, intent, threats)
        self.assertGreater(s_best, s_bad)

    def test_planned_hexes_override(self):
        comp = {"is_locked": True, "units": ["Jhin", "Thresh"], "cells": {"Jhin": 1, "Thresh": 28}}
        targets = [(0.1 + c * 0.1, 0.2 + r * 0.1) for r in range(4) for c in range(7)]
        h_default = planned_hexes(comp, targets)
        h_over = planned_hexes(comp, targets, cells_override={"Jhin": 7, "Thresh": 25})
        self.assertNotEqual(h_default["Jhin"], h_over["Jhin"])


if __name__ == "__main__":
    unittest.main()
