"""Unit tests for the fine-tune data pipeline: logging, dedupe, disjoint split."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coach import sample_log, server
from coach.decision_engine import build_engine_advice
from coach.game_tracker import GameTracker
from coach.parser import GameState, ShopSlot
from coach.training_status import training_status
from finetune import continuous
from finetune.prepare_data import dedupe_and_split, fixed_split, validate_record


def _rec(user: str, assistant: str = '{"pick": 1}') -> dict:
    return {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


class TestFinetunePipeline(unittest.TestCase):
    def test_dedupe_and_split_disjoint(self) -> None:
        recs = [_rec(f"prompt {i}") for i in range(20)] + [_rec("prompt 0")]
        train, val, test = dedupe_and_split(recs)
        self.assertEqual(len(train) + len(val) + len(test), 20)
        self.assertTrue(train and val and test)
        users = lambda part: {r["messages"][1]["content"] for r in part}
        self.assertFalse(users(train) & users(val))
        self.assertFalse(users(train) & users(test))
        self.assertFalse(users(val) & users(test))
        self.assertEqual(dedupe_and_split(recs), (train, val, test))

    def test_split_keeps_games_together(self) -> None:
        records = []
        for game in range(20):
            for action in ("save", "roll"):
                row = _rec(f"game {game} action {action}")
                row.update(game_id=f"game-{game}", patch="19.2")
                records.append(row)
        splits = dedupe_and_split(records)
        for game in range(20):
            self.assertEqual(sum(any(r.get("game_id") == f"game-{game}" for r in part)
                                 for part in splits), 1)
        with tempfile.TemporaryDirectory() as d:
            train, valid, test = fixed_split(records, Path(d))
            held = {r["game_id"] for r in valid + test}
            self.assertFalse(held & {r["game_id"] for r in train})
            self.assertEqual(fixed_split(records, Path(d)), (train, valid, test))

    def test_synthetic_action_template_does_not_cross_splits(self) -> None:
        from finetune.replay import exercises
        from coach.config import DATA_DIR
        bis = json.loads((DATA_DIR / "champion_bis.json").read_text())
        teams = json.loads((DATA_DIR / "meta_comps.json").read_text())
        splits = dedupe_and_split(list(exercises(bis, teams)))
        groups = [{r.get("group_id") for r in part if r.get("group_id")}
                  for part in splits]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])

    def test_validate_rejects_bad_records(self) -> None:
        self.assertTrue(validate_record(_rec("hi")))
        self.assertFalse(validate_record({"messages": [{"role": "user", "content": "hi"}]}))
        self.assertFalse(validate_record(_rec("hi", "  ")))

    def test_live_log_dedupes_and_round_sample_matches_schema(self) -> None:
        orig_path, orig_seen = sample_log.LOG_PATH, set(sample_log._SEEN)
        with tempfile.TemporaryDirectory() as tmpdir:
            sample_log.LOG_PATH = Path(tmpdir) / "log.jsonl"
            sample_log._SEEN.clear()
            try:
                st = GameState(
                    stage="3-2",
                    level=6,
                    gold=30,
                    hp=70,
                    shop=[ShopSlot(slot=1, name="Lucian", cost=2)],
                )
                adv = build_engine_advice(
                    st,
                    [{"name": "C", "fit_level": "strong", "units": ["Lucian"], "carry": "Lucian", "front": []}],
                    GameTracker(costs_path=Path(tmpdir) / "costs.json"),
                    None,
                )
                server._log_round_sample(st, adv)
                server._log_round_sample(st, adv)
                lines = sample_log.LOG_PATH.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), 1)
                rec = __import__("json").loads(lines[0])
                self.assertTrue(validate_record(rec))
                self.assertIn("<think>", rec["messages"][2]["content"])
                self.assertIn('"action"', rec["messages"][2]["content"])
            finally:
                sample_log.LOG_PATH = orig_path
                sample_log._SEEN.clear()
                sample_log._SEEN.update(orig_seen)

    def test_parse_val_losses_and_select_best_checkpoint(self) -> None:
        sample = (
            "     1     \x1b[1mval\x1b[0m  \x1b[1m0.865\x1b[0m    0.44s\n"
            "    10     \x1b[1m0.558 ▼\x1b[0m     \x1b[1m  246\x1b[0m      0.5k\n"
            "    20     \x1b[1mval\x1b[0m  \x1b[1m0.396\x1b[0m    0.20s\n"
            "    40     \x1b[1mval\x1b[0m  \x1b[1m0.773\x1b[0m    0.22s\n"
        )
        losses = continuous.parse_val_losses(sample)
        self.assertEqual(losses, {1: 0.865, 20: 0.396, 40: 0.773})

        with tempfile.TemporaryDirectory() as tmpdir:
            cand = Path(tmpdir) / "adapter"
            cand.mkdir()
            (cand / "0000020_adapters.safetensors").write_bytes(b"best20")
            (cand / "0000040_adapters.safetensors").write_bytes(b"overfit40")
            (cand / "adapters.safetensors").write_bytes(b"overfit40")
            res = continuous.select_best_checkpoint(cand, losses)
            self.assertTrue(res["accepted"])
            self.assertEqual(res["best_iter"], 20)
            self.assertEqual(res["val_loss"], 0.396)
            self.assertEqual((cand / "adapters.safetensors").read_bytes(), b"best20")
            self.assertFalse((cand / "0000020_adapters.safetensors").exists())
            self.assertFalse((cand / "0000040_adapters.safetensors").exists())

    def test_continuous_rejects_degraded_checkpoint_and_reports_stale(self) -> None:
        regressed_log = (
            "     1     val  0.300    0.20s\n"
            "    20     val  0.450    0.20s\n"
            "    40     val  0.500    0.20s\n"
        )

        def fake_train(cmd, **kw):
            folder = Path(cmd[cmd.index("--adapter-path") + 1])
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "0000020_adapters.safetensors").write_bytes(b"bad20")
            (folder / "0000040_adapters.safetensors").write_bytes(b"bad40")
            (folder / "adapters.safetensors").write_bytes(b"bad40")
            return type("Proc", (), {"stdout": regressed_log})()

        with tempfile.TemporaryDirectory() as tmpdir:
            runtime = Path(tmpdir)
            runs = runtime / "training"
            runs.mkdir(parents=True)
            prev_adapter = runs / "prev_adapter"
            prev_adapter.mkdir()
            (prev_adapter / "adapters.safetensors").write_bytes(b"good_prev")
            (runs / "latest.json").write_text(json.dumps({
                "keys": {},
                "adapter": str(prev_adapter),
                "best_iter": 20,
                "val_loss": 0.300,
                "baseline_val_loss": 0.400,
            }))

            with patch.object(continuous, "RUNS", runs), patch.object(
                continuous.subprocess, "run", side_effect=fake_train
            ):
                continuous.run(40, 24)

            latest = json.loads((runs / "latest.json").read_text())
            self.assertEqual(latest["adapter"], str(prev_adapter))
            self.assertEqual(latest["last_rejected"]["best_iter"], 20)
            self.assertEqual(json.loads((runs / "status.json").read_text())["phase"], "rejected")

            with patch.dict("os.environ", {"TFT_SERVING_ADAPTER": str(runs / "older_adapter")}):
                st = training_status(runtime)
                self.assertTrue(st["stale"])
                self.assertEqual(st["val_loss"], 0.300)
                self.assertEqual(st["best_iter"], 20)


if __name__ == "__main__":
    unittest.main()
