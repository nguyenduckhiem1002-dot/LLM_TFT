import unittest
from coach.meta_scorer import commit_ready
from coach.parser import parse_ocr_to_state

class LiveCoreTests(unittest.TestCase):
    def test_geared_core(self):
        field = ["Braum", "Kai'Sa", "Olaf", "Illaoi"]
        comp = dict(units=field+["Draven"],carry="Draven",alt_carries=field[:2],
                    front=["Braum"],fit_level="strong")
        items = {"Kai'Sa":["last whisper"]}
        self.assertTrue(commit_ready(comp,"3-5",field,[],items))
        self.assertFalse(commit_ready(comp,"3-3",field,[],items))
        self.assertFalse(commit_ready(comp,"3-5",field,[],{"Braum":["warmog"]}))
        self.assertFalse(commit_ready(comp,"3-5",field[:3],field[3:],items))
        self.assertFalse(commit_ready(dict(comp,carry_rivals=2),"3-5",field,[],items))

    def test_bonus_slots(self):
        rois=dict(stage=dict(text="3-6"),level_xp=dict(text="Cấp 6 6/36"),
                  gold=dict(text="56"),shop_1=dict(text="Draven"),
                  full=dict(lines=[dict(text="7/8",box=[.46,.22,.1,.05])]))
        state=parse_ocr_to_state(dict(rois=rois))
        self.assertEqual(state.max_board,8)
        del rois["full"]
        rois["level_xp"]["text"]="Cấp 7"
        self.assertEqual(parse_ocr_to_state(dict(rois=rois),state).max_board,9)

    def test_locked_sale_prioritizes_unused_slots(self):
        from coach.roster import sale_candidate
        comp=dict(units=["Draven","Braum"],is_locked=True)
        bench=dict(enumerate(["Braum","Elise","Lillia","Lillia","Draven"]))
        self.assertEqual(sale_candidate(bench,{(.4,.4):"Elise"},comp,dict.fromkeys(bench.values(),1),
                                        {"Lillia":2},{"Lillia"},set()),(2,"Lillia"))
        self.assertIsNone(sale_candidate({1:"Draven"},{},comp,{"Draven":3},{},set(),set()))

    def test_top_four_is_not_elimination(self):
        from coach.server import _detect_placement
        lines=[{"text":"TOP 4"}]
        data=dict(rois=dict(full=dict(lines=lines)))
        self.assertIsNone(_detect_placement(data))
        lines.append({"text":"THOÁT NGAY"})
        self.assertEqual(_detect_placement(data),4)
        lines[0]["text"]="HẠNG 2"
        self.assertEqual(_detect_placement(data),2)

    def test_retry_only_if_same_card_unchanged(self):
        from unittest.mock import patch
        from coach.autoplay import AutoPlayer
        from coach.parser import GameState
        bot=AutoPlayer()
        bot.set_enabled(True)
        bot._run_input=lambda args:(True,"")
        bot._sync_identity=lambda *args:None
        state=GameState(stage="4-2",screen_mode="augment",augments=["A","B","C"])
        advice={"plan":{"pick":2},"instant_scores":[1,6,3]}
        def run(now):
            return bot.step(state,{},None,advice,[],3939,now=now,image_path="mock")
        with patch("coach.autoplay.reset_slot",side_effect=lambda p,s,u,*args: None if 0 in u else (0,.276,.82)):
            self.assertIn("Đổi lõi",run(100)["action"])
            state.augments[2]="D"
            self.assertIsNone(run(101))
            self.assertIn("Đổi lõi",run(103)["action"])
            self.assertFalse(bot._augment_used)
            state.augments[0]="E"
            self.assertIn("Chọn lõi",run(105)["action"])
            self.assertEqual(bot._augment_used,{0})

    def test_portal_does_not_clear_bench(self):
        from coach.autoplay import AutoPlayer
        bot=AutoPlayer()
        bot._bench_names={0:"Olaf",1:"Draven"}
        bot._seen_slots={0,1}
        bot._unstable_slots(set())
        bot._unstable_slots(set())
        self.assertEqual(bot._seen_slots,{0,1})

    def test_log_keeps_collecting_after_limit(self):
        from coach import sample_log
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as folder:
            path=Path(folder)/"live.jsonl"
            original=b"one\ntwo\nthree\n"
            path.write_bytes(original)
            with patch.multiple(sample_log,LOG_PATH=path,_MAX_BYTES=10,_SEEN=set()):
                sample_log.log_sample("system","round","decision")
            archive=next(path.parent.glob("live.*.jsonl"))
            self.assertTrue((archive.read_bytes()+path.read_bytes()).startswith(original))
            self.assertIn("decision",path.read_text())
