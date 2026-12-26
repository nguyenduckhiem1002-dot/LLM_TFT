"""Review conditional layout examples separately from the teacher's mistake log."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from coach.field_sample import evidence, visible_gear, lesson
from coach.round_learning import STORE, atomic

PROMPT = """Duyệt bài tập vị trí TFT Set 19 theo MetaTFT, tách riêng khỏi đánh giá lỗi trận. Mỗi dòng có số vòng, team, locked, observed (tướng thấy nhiều lần và ô), expected (ô tham khảo), bench (dự bị), loose (kho), badges (số biểu tượng trang bị thấy dưới thanh máu từng ô, không biết tên). null là không rõ. Ô 1..7 hàng sau từ trái sang phải, 22..28 hàng trước. Chỉ duyệt bài tập nếu có tướng xác định trên sân phù hợp đội hình tham khảo và vị trí có căn cứ. Bỏ qua bản sao không rõ. Khi chưa chốt chỉ dạy dưới giả định theo team, không ép chuyển bài. Không suy diễn đồ hoặc ô trống. Trả đúng JSON {"approved":["2-1"],"notes":{"2-1":"tên tướng, ô đang đứng và ô tham khảo, cách xử lý nếu ô bận"}}. Ghi lưu ý ngắn cho mỗi vòng. Không có bằng chứng thì không duyệt.\n"""


def request(rows):
    with tempfile.TemporaryDirectory() as work:
        p=subprocess.run([str(Path.home()/".local/bin/claude-ds"),"-p","--bare","--tools","",
                          "--strict-mcp-config","--no-session-persistence","--permission-mode","dontAsk"],
                         cwd=work,input=PROMPT+json.dumps(rows,separators=(",",":")),text=True,
                         capture_output=True,check=True,timeout=480)
    return json.loads(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$","",p.stdout.strip()))


def digest(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()


def collect(root,start,closed):
    folder=root.parent/"fields"/str(start)
    for stage in closed:
        path=folder/(stage+".json")
        if not path.exists() or not re.fullmatch("[1-8]-[1-7]",stage):
            continue
        frame=json.loads(path.read_text())
        meta=evidence(frame)
        icons=visible_gear(path.with_suffix(".png"))
        atomic(folder/(stage+".badges.json"),icons)
        if not lesson(stage,meta):
            continue
        yield dict(stage=stage,badges=icons,**{key:meta[key] for key in
                   ("team","locked","observed","expected","bench","loose","inferred_gear")})


def review(root,start,rows,teacher=request):
    if not rows:
        return
    obj=teacher(rows)
    allowed={r["stage"] for r in rows}
    approved=obj["approved"]
    notes=obj["notes"]
    if not isinstance(approved,list) or not set(approved)<=allowed or not isinstance(notes,dict):
        raise ValueError("Invalid formation review")
    for row in rows:
        stage=row["stage"]
        note=notes.get(stage)
        ok=stage in approved and isinstance(note,str) and bool(note.strip()) and bool(lesson(stage,row))
        atomic(root/"formation"/f"{start}-{stage}.json",
               dict(row=row,checksum=digest(row),approved=ok,note=note[:600] if isinstance(note,str) else ""))
        print("Formation",start,stage,ok,flush=True)


def examples(root=STORE,start=None):
    for path in sorted((root/"formation").glob(f"{start}-*.json" if start else "*.json")):
        data=json.loads(path.read_text())
        r=data["row"]
        if (data.get("approved") is True and digest(r)==data["checksum"] and
                re.fullmatch("[1-8]-[1-7]",r["stage"])):
            pair=lesson(r["stage"],r)
            if pair:
                yield pair


def process(game,root=STORE,teacher=request):
    start=game["start"]
    closed=game["rounds"] if game.get("placement") else game["rounds"][:-1]
    folder=root.parent/"fields"/str(start)
    todo=[r["stage"] for r in closed if not (folder/(r["stage"]+".badges.json")).exists()]
    for row in collect(root,start,todo):
        atomic(folder/(row["stage"]+".proposal.json"),row)
    pending=[json.loads(p.read_text()) for p in sorted(folder.glob("*.proposal.json"))
             if not (root/"formation"/f'{start}-{p.name.split(".")[0]}.json').exists()]
    if pending and (len(pending)>=3 or game.get("placement")):
        review(root,start,pending[:4],teacher)
    return bool(game.get("placement") and len(pending)<=4)


def monitor(start):
    while True:
        games=json.loads((STORE.parent/"rounds.json").read_text())
        if process(next(g for g in games if g["start"]==start)):
            return
        time.sleep(5)


def watch(parent):
    completed=set()
    while os.getppid()==parent:
        try:
            source=STORE.parent/"rounds.json"
            if source.exists():
                since=int(os.getenv("TFT_LIVE_SINCE","0"))
                for game in reversed(json.loads(source.read_text())):
                    key=game["start"]
                    if key>=since and key not in completed and process(game):
                        completed.add(key)
        except (OSError,ValueError,TypeError,KeyError,subprocess.SubprocessError) as exc:
            print("Formation review failed",type(exc).__name__,flush=True)
            time.sleep(60)
        time.sleep(5)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("start",type=int)
    monitor(parser.parse_args().start)
