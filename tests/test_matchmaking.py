import unittest

from coach.matchmaking import MatchmakingTracker, opponent_from_lines


class MatchmakingTests(unittest.TestCase):
    def test_seven_opponents_excludes_four_recent(self):
        mt = MatchmakingTracker()
        players = [f"p{i}" for i in range(1, 8)]
        mt.observe_sidebar("2-1", players)
        mt.record_fight("2-1", "p1")
        mt.record_fight("2-2", "p2")
        mt.record_fight("2-3", "p3")
        mt.record_fight("2-5", "p4")

        pool = mt.next_pool(k=3)
        names = {p for p, _ in pool}
        self.assertEqual(names, {"p5", "p6", "p7"})
        self.assertAlmostEqual(sum(prob for _, prob in pool), 1.0, places=3)

    def test_four_alive_excludes_one(self):
        mt = MatchmakingTracker()
        mt.observe_sidebar("5-1", ["alpha", "bravo", "charlie", "delta"])
        mt.record_fight("5-1", "alpha")
        mt.record_fight("5-2", "bravo")
        pool = mt.next_pool(k=3)
        names = {p for p, _ in pool}
        self.assertEqual(names, {"alpha", "charlie", "delta"})

    def test_elimination_after_two_missing_stages_and_pve_ignored(self):
        mt = MatchmakingTracker()
        mt.observe_sidebar("2-1", ["alice", "bob", "carol", "dave"])
        mt.record_fight("1-4", "alice")  # PvE ignored
        mt.record_fight("2-7", "alice")  # PvE ignored
        self.assertEqual(len(mt._history), 0)

        mt.observe_sidebar("2-2", ["alice", "bob", "carol"])  # dave missing 1
        self.assertNotIn("dave", mt._eliminated)
        mt.observe_sidebar("2-3", ["alice", "bob", "carol"])  # dave missing 2 -> eliminated
        self.assertIn("dave", mt._eliminated)

    def test_opponent_from_lines_heuristic(self):
        lines = [
            {"text": "DragonKing", "box": [0.45, 0.05, 0.1, 0.03]},
            {"text": "RandomText", "box": [0.1, 0.5, 0.1, 0.03]},
        ]
        self.assertEqual(opponent_from_lines(lines, ["dragonking", "other"]), "dragonking")


if __name__ == "__main__":
    unittest.main()
