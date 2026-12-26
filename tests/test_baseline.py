import unittest

from finetune.baseline import summarize


class BaselineTests(unittest.TestCase):
    def test_only_completed_unassisted_games_and_separate_patches(self):
        games = [
            {"patch": "19.2", "placement": 1, "rounds": [{"blocked": 2}]},
            {"patch": "19.2", "placement": 5, "rounds": [{"blocked": 1}]},
            {"patch": "19.3", "placement": 4, "rounds": []},
            {"patch": "19.3", "placement": 2, "assisted": True},
            {"patch": "19.3", "rounds": []},
        ]
        result = summarize(games)
        self.assertEqual(result["by_patch"]["19.2"],
                         {"games": 2, "avp": 3.0, "top4_rate": 0.5, "blocked_events": 3})
        self.assertEqual(result["by_patch"]["19.3"]["games"], 1)
        self.assertEqual(result["excluded"], {"assisted": 1, "incomplete": 1})


if __name__ == "__main__":
    unittest.main()
