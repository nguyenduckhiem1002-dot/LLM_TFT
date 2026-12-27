"""Small local history for the read-only match viewer."""
from collections import deque
import json
import os
from coach.round_learning import atomic
from coach.config import DATA_DIR, load_json
from coach.field_sample import record as record_field
from pathlib import Path
import re
from threading import Lock
import time


def new_lines(previous, current):
    # Action log is a bounded, newest-first deque.
    for i in range(len(current)):
        if current[i:] == previous[:len(current)-i]:
            return current[:i][::-1]
    return current[::-1]


class RoundHistory:
    def __init__(self, root):
        self.root = Path(root)
        self.file = self.root / "rounds.json"
        self.lock = Lock()
        self.previous = []
        try:
            self.games = json.loads(self.file.read_text())
        except (ValueError, OSError):
            self.games = []
        self.last_write = 0
        if self.games and not self.games[-1].get("placement"):
            self.games[-1]["assisted"] = True

    def mark_assisted(self, start=None):
        with self.lock:
            for game in reversed(self.games):
                if start is None or game["start"] == start:
                    if start is None and game.get("placement"):
                        return False
                    game["assisted"] = True
                    self.save()
                    self.attempt(game)
                    return True
            return False

    def attempt(self, game):
        if "version" in game:
            atomic(self.root/"round_learning"/"attempts"/f'{game["start"]}.json',
                   dict(version=game["version"], assisted=game["assisted"],
                        placement=game.get("placement"),gold=game.get("last_gold")))

    def record(self, stage, hp, gold, level, target, locked, board, items, opponents, log,
               placement=None, timestamp=None, persist=True, plan=None, blocked=False, details=None, gold_fresh=True, frame=None, image=None, opponent=None):
        if not re.fullmatch(r"[1-8]-[1-7]",stage or ""):
            return
        now = int(timestamp or time.time())
        with self.lock:
            game = self.games[-1] if self.games else None
            if game and game.get("placement"):
                last = game["rounds"][-1]
                if now-last["ts"]<120 and stage>=last["stage"]:
                    return
                game = None
            if not game or (not placement and stage<game["rounds"][-1]["stage"] and stage.startswith(("1-","2-"))):
                meta_version = load_json(DATA_DIR / "meta_version.json", {}) or {}
                game = {"start":now,"rounds":[], "assisted":not stage.startswith("1-"),
                        "patch": str(meta_version.get("patch") or "unknown"),
                        "version":"/".join(Path(os.getenv("TFT_SERVING_ADAPTER","gguf")).parts[-2:])}
                self.games = self.games[-19:] + [game]
                self.previous = []
            rows = game["rounds"]
            if placement and rows and stage<rows[-1]["stage"]:
                stage=rows[-1]["stage"]
            if rows and stage<rows[-1]["stage"]:
                return
            fresh = not rows or rows[-1]["stage"]!=stage
            if fresh:
                rows.append(dict(stage=stage,hp0=hp,gold0=gold,low=gold,actions=[]))
            row = rows[-1]
            row.update(hp=hp,gold=gold,low=min(gold,row["low"]),level=level,target=locked or target,
                       locked=bool(locked),board=board,items=items,opponents=opponents,ts=now)
            if opponent:
                row["opponent"] = opponent
            if frame is not None and not placement:
                record_field(row,frame,now,locked or target,locked)
                if persist and image and os.getenv("TFT_FIELD_ARCHIVE")=="1":
                    folder=self.root/"fields"/str(game["start"])
                    try:
                        folder.mkdir(parents=True,exist_ok=True)
                        # The scan loop atomically replaces the image after each capture.
                        tmp=folder/(stage+".tmp")
                        tmp.unlink(missing_ok=True)
                        os.link(image,tmp)
                        tmp.replace(folder/(stage+".png"))
                        atomic(folder/(stage+".json"),row["field"])
                    except OSError:
                        row["archive_failed"]=True
            if plan is not None:
                context = row.setdefault("details", [{} for _ in row.get("plans", [])])
                context.append(dict(details or {}))
                row["details"] = context[-40:]
                row.setdefault("plans", []).append(plan)
                row["plans"] = row["plans"][-40:]
            if blocked:
                row["blocked"] = row.get("blocked", 0) + 1
            changes = new_lines(self.previous,log)
            self.previous = list(log)
            for action in changes:
                if action.startswith(("Kiểm tra","Đọc tướng","Đọc tên","Thử mua","Di chuyển tới","Di chuyển ở")):
                    continue
                row["actions"].append(action)
            row["actions"] = row["actions"][-100:]
            if gold_fresh and not placement and type(gold) is int and 0<=gold<=200:
                game["last_gold"] = gold
            if placement:
                game["placement"] = placement
                row["hp"] = 0
            if persist and (fresh or changes or placement or now-self.last_write>=3):
                self.save()
                if fresh or placement:
                    self.attempt(game)
                self.last_write=now

    def save(self):
        tmp=self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.games,ensure_ascii=False))
        tmp.replace(self.file)

    def view(self):
        with self.lock:
            data=json.loads(json.dumps(self.games))
        scores=deque(maxlen=12)
        try:
            with (self.root/"rl_games.jsonl").open() as stream:
                for line in stream:
                    game=json.loads(line)
                    scores.append({k:game.get(k) for k in ("ts","placement","comp")})
        except (ValueError,OSError):
            pass
        return {"games":data,"scores":list(scores)}
