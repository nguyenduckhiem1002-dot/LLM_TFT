"""Small local history for the read-only match viewer."""
from collections import deque
import json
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

    def record(self, stage, hp, gold, level, target, locked, board, items, opponents, log,
               placement=None, timestamp=None, persist=True, plan=None, blocked=False, details=None):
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
                game = {"start":now,"rounds":[]}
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
            if placement:
                game["placement"] = placement
                row["hp"] = 0
            if persist and (fresh or changes or placement or now-self.last_write>=3):
                self.save()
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
