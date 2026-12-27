import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from coach.data_store import atomic_write_json
from finetune.crawl_cdragon import champion_costs_from, merge_vi_en, parse_cdragon
from finetune.crawl_metatft import crawl_meta_comps, crawl_meta_stats, fetch_snapshot
from finetune.meta_derived import build_meta_derived
from finetune.meta_pipeline import run_once
from finetune.patch_diff import detect


CDRAGON_FIXTURE = {
    "setData": [
        {
            "number": 19,
            "mutator": "TFTSet19",
            "champions": [
                {"name": "Jhin", "apiName": "TFT19_Jhin", "cost": 4, "traits": ["Classical", "Rapidfire"]},
                {"name": "Thresh", "apiName": "TFT19_Thresh", "cost": 4, "traits": ["Classical", "Bodyguard"]},
                {"name": "Annie", "apiName": "TFT19_Annie", "cost": 2, "traits": ["Arcanist"]},
                {"name": "Neeko", "apiName": "TFT19_Neeko", "cost": 1, "traits": ["K/DA"]},
                {"name": "Dummy", "apiName": "TFT19_Dummy", "cost": 11, "traits": []},
            ],
            "augments": [
                {"name": "Rolling For Days", "apiName": "TFT19_Augment_RollingForDays"},
            ],
        }
    ],
    "items": [
        {"name": "B.F. Sword", "apiName": "TFT_Item_BFSword", "composition": []},
        {"name": "Sparring Gloves", "apiName": "TFT_Item_SparringGloves", "composition": []},
        {
            "name": "Infinity Edge",
            "apiName": "TFT_Item_InfinityEdge",
            "composition": ["TFT_Item_BFSword", "TFT_Item_SparringGloves"],
        },
        {"name": "Portable Forge", "apiName": "TFT_Augment_PortableForge", "composition": []},
    ],
}


def _mock_metatft(path, params=None):
    del params
    if path == "latest_cluster_id":
        return {"cluster_id": 431004}
    if path == "comp_options":
        return {
            "results": {
                "options": {
                    "431004_0": {
                        "8": [
                            {
                                "cluster": "c1",
                                "units_list": "TFT19_Jhin&TFT19_Thresh&TFT19_Annie&TFT19_Neeko",
                                "traits_list": "TFT19_Classical&TFT19_Arcanist",
                                "count": 1000,
                                "avg": 3.9,
                                "places": [200, 150, 150, 120, 100, 100, 90, 90],
                            }
                        ]
                    }
                }
            }
        }
    if path == "comp_builds":
        return {
            "results": {
                "c1": {
                    "builds": [
                        {"unit": "TFT19_Jhin", "buildName": ["TFT_Item_InfinityEdge"]},
                        {"unit": "TFT19_Annie", "buildName": ["TFT_Item_InfinityEdge"]},
                    ]
                }
            }
        }
    if path == "comp_augment_tiers":
        return {
            "results": {
                "c1": {
                    "augments": [
                        {"id": "TFT_Augment_PortableForge", "tier": "S", "avp_delta": -0.25}
                    ]
                }
            }
        }
    raise AssertionError(f"Unexpected path {path}")


class MetaPipelineTests(unittest.TestCase):
    def test_parse_cdragon_and_merge_vi_en(self):
        gd = parse_cdragon(CDRAGON_FIXTURE, 19, metadata={"version": "19.2"}, fetched=100.0)
        self.assertEqual(gd["patch"], "19.2")
        self.assertIn("Jhin", gd["champions"])
        self.assertNotIn("Dummy", gd["champions"])
        self.assertEqual(gd["items"]["Infinity Edge"]["components"], ["B.F. Sword", "Sparring Gloves"])
        self.assertIn("Portable Forge", gd["augments"])
        self.assertEqual(champion_costs_from(gd)["Jhin"], 4)

        merged = merge_vi_en({"traits": {"Thuật Sư": "Arcanist"}, "items": {}, "augments": {}}, gd)
        self.assertEqual(merged["traits"]["Thuật Sư"], "Arcanist")
        self.assertEqual(merged["traits"]["Classical"], "Classical")

    def test_crawl_meta_stats_and_derived(self):
        with TemporaryDirectory() as d, patch("finetune.crawl_metatft._get", side_effect=_mock_metatft):
            stats_path = Path(d) / "meta_stats.json"
            comps_path = Path(d) / "meta_comps_metatft.json"
            crawl_meta_comps(comps_path, max_comps=10, patch="19.2")
            stats = crawl_meta_stats(stats_path, max_comps=10)
            self.assertEqual(json.loads(comps_path.read_text())[0]["patch"], "19.2")
            self.assertIn("Jhin Classical", stats["comps"])
            row = stats["comps"]["Jhin Classical"]
            self.assertAlmostEqual(row["top4"], 0.62, places=2)
            self.assertAlmostEqual(row["win"], 0.2, places=2)
            self.assertEqual(row["pick_rate"], 1.0)

            derived = build_meta_derived(stats, None, {"Jhin": 4, "Annie": 2}, now=123.0)
            self.assertEqual(derived["flex_matrix"]["Infinity Edge"]["score"], 1.0)
            self.assertGreater(derived["early_slam_scores"]["Infinity Edge"], 0.6)

    def test_new_patch_meta_comp_replaces_old_curated_name(self):
        from coach.meta_scorer import load_meta_comps
        stale = {"name": "Jhin Classical", "patch": "19.2", "units": ["Jhin"],
                 "core_items": {"Jhin": ["Old Item"]}}
        fresh = {"name": "Jhin Classical", "patch": "19.3", "units": ["Jhin"],
                 "core_items": {"Jhin": ["New Item"]}}
        def cached(path, default=None):
            return {"meta_version.json": {"patch": "19.3"},
                    "meta_comps.json": [stale], "meta_comps_metatft.json": [fresh],
                    "meta_items.json": {"set": "TFTSet19", "teams": {
                        "Jhin Classical": {"builds": {"Jhin": {"items": ["Old Item"]}}}}}
                   }.get(path.name, default)
        with patch("coach.meta_scorer.load_cached", side_effect=cached):
            comps = load_meta_comps()
        self.assertEqual(len(comps), 1)
        self.assertEqual(comps[0]["patch"], "19.3")
        self.assertEqual(comps[0]["core_items"]["Jhin"], ["New Item"])

    def test_patch_diff_detect(self):
        gd1 = {"patch": "19.2", "data_hash": "h1"}
        ms1 = {"cluster": "100", "comps": {"Jhin Classical": {"avp": 4.0}}}
        # New patch
        s1 = detect({"patch": "19.1", "data_hash": "h0", "cluster": "99"}, gd1, ms1, [], now=1000.0)
        self.assertTrue(s1.meta_shift and s1.patch_changed)
        # B-patch
        s2 = detect({"patch": "19.2", "data_hash": "h0", "cluster": "100"}, gd1, ms1, [], now=1000.0)
        self.assertTrue(s2.meta_shift and s2.b_patch)
        # AVP shift 0.4 in 24h -> True
        hist_big = [{"ts": 500.0, "comps": {"Jhin Classical": 4.4}}]
        s3 = detect({"patch": "19.2", "data_hash": "h1", "cluster": "100"}, gd1, ms1, hist_big, now=1000.0)
        self.assertTrue(s3.meta_shift)
        self.assertIn("Jhin Classical", s3.shifted_comps)
        # AVP shift 0.2 in 24h -> False
        hist_small = [{"ts": 500.0, "comps": {"Jhin Classical": 4.2}}]
        s4 = detect({"patch": "19.2", "data_hash": "h1", "cluster": "100"}, gd1, ms1, hist_small, now=1000.0)
        self.assertFalse(s4.meta_shift)

    def test_metatft_retries_transient_failure_only(self):
        import requests
        from finetune.crawl_metatft import _get
        def response(code):
            r = requests.Response()
            r.status_code = code
            r.url = "https://api-hc.metatft.com/test"
            r._content = b'{"ok": true}'
            return r
        with patch("finetune.crawl_metatft.requests.get", side_effect=[response(429), response(200)]) as get, \
             patch("finetune.crawl_metatft.time.sleep") as sleep:
            self.assertEqual(_get("test"), {"ok": True})
            self.assertEqual(get.call_count, 2)
            sleep.assert_called_once()
        with patch("finetune.crawl_metatft.requests.get", return_value=response(403)) as get:
            with self.assertRaises(requests.HTTPError):
                _get("test")
            get.assert_called_once()

    def test_snapshot_fetches_each_endpoint_once_and_rejects_drift(self):
        with patch("finetune.crawl_metatft._get", side_effect=_mock_metatft) as get:
            snap = fetch_snapshot()
            self.assertEqual(snap["cluster"], 431004)
            self.assertEqual(get.call_count, 5)
            self.assertEqual(get.call_args_list[0].args[0], "latest_cluster_id")
            self.assertEqual(get.call_args_list[-1].args[0], "latest_cluster_id")
        count = 0
        def moving_cluster(path, params=None):
            nonlocal count
            if path == "latest_cluster_id":
                count += 1
                return {"cluster_id": 431004 if count == 1 else 431005}
            return _mock_metatft(path, params)
        with patch("finetune.crawl_metatft._get", side_effect=moving_cluster):
            with self.assertRaisesRegex(ValueError, "cluster/set changed"):
                fetch_snapshot()

    def test_pipeline_rejects_patch_mismatch(self):
        with TemporaryDirectory() as d, patch("finetune.crawl_metatft._get", side_effect=_mock_metatft):
            root = Path(d)
            staging = root / "staging"
            staging.mkdir()
            gd = parse_cdragon(CDRAGON_FIXTURE, 19, metadata={"version": "19.2"})
            atomic_write_json(staging / "game_data.json", gd)
            crawl_meta_comps(staging / "meta_comps_metatft.json", patch="19.1")
            crawl_meta_stats(staging / "meta_stats.json")
            result = run_once(no_fetch=True, staging_dir=staging, data_dir=root / "data", runtime_dir=root / "rt")
            self.assertEqual(result["status"], "invalid")
            self.assertIn("MetaTFT comp patch differs from CommunityDragon", result["errors"])

    def test_pipeline_fetch_uses_one_meta_snapshot(self):
        with TemporaryDirectory() as d, patch("finetune.crawl_metatft._get", side_effect=_mock_metatft) as get:
            root = Path(d)
            def write_cdragon(path):
                gd = parse_cdragon(CDRAGON_FIXTURE, 19, metadata={"version": "19.2"})
                atomic_write_json(path, gd)
            with patch("finetune.meta_pipeline.crawl_cdragon", side_effect=write_cdragon):
                result = run_once(data_dir=root / "data", runtime_dir=root / "rt", now=1000.0)
            self.assertEqual(result["status"], "staged")
            self.assertEqual(get.call_count, 5)
            self.assertEqual(result["cluster"], "431004")

    def test_pipeline_no_fetch_publish_to_tmp(self):
        with TemporaryDirectory() as d, patch("finetune.crawl_metatft._get", side_effect=_mock_metatft):
            root = Path(d)
            staging = root / "staging"
            data_dir = root / "data"
            rt_dir = root / "rt"
            staging.mkdir()
            data_dir.mkdir()

            gd = parse_cdragon(CDRAGON_FIXTURE, 19, metadata={"version": "19.2"}, fetched=100.0)
            atomic_write_json(staging / "game_data.json", gd)
            crawl_meta_comps(staging / "meta_comps_metatft.json", max_comps=10, patch=gd["patch"])
            crawl_meta_stats(staging / "meta_stats.json", max_comps=10)

            res = run_once(
                publish=True,
                no_fetch=True,
                staging_dir=staging,
                data_dir=data_dir,
                runtime_dir=rt_dir,
                now=1000.0,
            )
            self.assertEqual(res["status"], "published")
            self.assertTrue((data_dir / "game_data.json").is_file())
            self.assertTrue((data_dir / "meta_stats.json").is_file())
            self.assertTrue((data_dir / "meta_derived.json").is_file())
            self.assertTrue((data_dir / "meta_version.json").is_file())
            self.assertTrue((rt_dir / "meta" / "history.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
