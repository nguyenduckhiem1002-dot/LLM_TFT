import unittest
from coach.autoplay import DEFAULT_BOARD_TARGETS
from coach.formation import board_map, layouts, planned_hexes, row_col, verified_examples
from coach.meta_scorer import load_meta_comps, score_comps
from finetune.meta_positions import assign, formation


class PositionTests(unittest.TestCase):
    def test_cell_orientation(self):
        targets = board_map(DEFAULT_BOARD_TARGETS)
        self.assertEqual(targets[1], (.298,.610))
        self.assertEqual(targets[7], (.697,.610))
        self.assertEqual(targets[25], (.470,.405))
        self.assertEqual(row_col(16), (2,2))
        self.assertFalse(board_map([(0,0)]*28))
        with self.assertRaises(ValueError):
            row_col(29)

    def test_resolve_collisions_globally(self):
        self.assertEqual(assign({"A":{1:80,2:60},"B":{1:70,2:10}}),{"A":2,"B":1})
        self.assertEqual(assign({"A":{1:80},"B":{1:70}}),{})

    def test_old_set_names_do_not_overwrite(self):
        def entry(cell):
            return {"positions":[{"count":500,"cell":cell}]}
        d = dict(tft_set="TFTSet19",cluster_id=431,updated=123,queue_id=1100,
                 results=dict(cluster=431000,positioning=dict(units={
                     "DA_Ashe19":entry("cell_1"),"DA_18_Ashe":entry("cell_25")})))
        team = dict(units=["Ashe"],carry="Ashe")
        self.assertEqual(formation(team,d,"431000")["cells"],{"Ashe":1})
        d["tft_set"] = "TFTSet18"
        with self.assertRaises(ValueError):
            formation(team,d,"431000")

    def test_locked_team_only(self):
        team = score_comps([], [], [], {}, [], locked_comp="Annie Arcanist")[0]
        targets = planned_hexes(team, DEFAULT_BOARD_TARGETS)
        self.assertEqual(targets["Annie"],(.470,.405))
        self.assertEqual(targets["Ashe"],(.298,.610))
        self.assertNotIn("Braum",targets)
        self.assertFalse(planned_hexes(dict(team,is_locked=False),DEFAULT_BOARD_TARGETS))

    def test_train_examples_match_rosters(self):
        teams = layouts()
        records = list(verified_examples(teams, load_meta_comps()))
        self.assertEqual(len(records),len(teams))
        self.assertEqual(len({q for q,a in records}),len(records))
        self.assertTrue(any("Annie Arcanist" in q and "Annie cột 4" in a for q,a in records))
