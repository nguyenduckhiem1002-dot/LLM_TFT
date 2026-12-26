import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

from coach.data_store import HotJSON, SchemaError, atomic_write_json, rollback


class DataStoreTests(unittest.TestCase):
    def test_atomic_write_validation_failure_keeps_old_and_creates_bak(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "test.json"
            atomic_write_json(p, {"a": 1}, validate=lambda x: [] if "a" in x else ["missing a"])
            self.assertEqual(json.loads(p.read_text()), {"a": 1})

            with self.assertRaises(SchemaError):
                atomic_write_json(p, {"b": 2}, validate=lambda x: [] if "a" in x else ["missing a"])
            self.assertEqual(json.loads(p.read_text()), {"a": 1})
            self.assertFalse(p.with_name("test.json.tmp").exists())

            atomic_write_json(p, {"a": 2}, validate=lambda x: [] if "a" in x else ["missing a"])
            self.assertEqual(json.loads(p.read_text()), {"a": 2})
            self.assertEqual(json.loads(p.with_name("test.json.bak").read_text()), {"a": 1})

            self.assertTrue(rollback(p))
            self.assertEqual(json.loads(p.read_text()), {"a": 1})

    def test_blocks_nan_and_inf(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "nan.json"
            with self.assertRaises(SchemaError):
                atomic_write_json(p, {"x": float("nan")})
            with self.assertRaises(SchemaError):
                atomic_write_json(p, {"nested": [1.0, float("inf")]})
            self.assertFalse(p.exists())

    def test_hot_json_reloads_and_survives_corruption(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "hot.json"
            p.write_text('{"v": 1}', encoding="utf-8")
            hj = HotJSON(p, default={})
            self.assertEqual(hj.get(), {"v": 1})

            # Update mtime/size
            time.sleep(0.01)
            p.write_text('{"v": 20}', encoding="utf-8")
            os.utime(p, (time.time() + 1, time.time() + 1))
            self.assertEqual(hj.get(), {"v": 20})

            # Corrupt file -> must keep last good value
            p.write_text("{bad json", encoding="utf-8")
            os.utime(p, (time.time() + 2, time.time() + 2))
            self.assertEqual(hj.get(), {"v": 20})


if __name__ == "__main__":
    unittest.main()
