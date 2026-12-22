"""Post-game reviews. Only typed game facts leave the machine, never raw OCR."""
import collections
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from coach import strategy_review as strategy

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / ".runtime" / "round_learning"
# Only local responses may enter MLX. The teacher nominates a stage and code.
LESSONS = {
    "focus": ("Game mất tiêu điểm khi gửi lệnh", "Dừng thao tác, đợi game trở lại và quét ảnh mới trước khi quyết định tiếp."),
    "timeout": ("OCR quá hạn", "Chụp lại ảnh mới. Nếu vẫn lỗi, bỏ khung hình và không tiêu vàng dựa trên số cũ."),
    "swap": ("Chưa xác nhận đổi tướng", "Đọc lại ô đích và hàng chờ, không kéo lại khi chưa xác nhận."),
    "bench": ("Hàng chờ đầy khi muốn mua", "Kiểm tra gói đồ và ô trống trên sân trước. Chỉ bán tướng thừa đã xác minh, bảo vệ chủ lực và cặp nâng sao."),
    "late": ("Còn nhiều vàng khi máu thấp và chưa kịp ổn định sân", "Ưu tiên mua nâng cấp và kiểm tra cửa hàng sau từng lần roll trước giao tranh, hoãn thao tác phụ."),
    "picker": ("Bảng chọn đồ vẫn mở sau nhiều lần bấm", "Đọc vị trí tên từng món và xác nhận bảng đã đóng. Không bấm lặp theo tọa độ cố định."),
}
PROMPT = """Bạn đánh giá từng vòng TFT. Chỉ trả một JSON {"findings":[{"stage":"3-2","code":"focus","confidence":"high","reason":"bằng chứng và cách sửa bằng tiếng Việt"}]}.
Tối đa một nhận xét mỗi mã mỗi vòng. Mã focus=mất tiêu điểm, timeout=quét quá hạn, swap=chưa xác nhận đổi tướng, bench=đầy dự bị, picker=bấm chọn đồ lặp, late=chậm tiêu trước giao tranh khi ít máu, other=giả thuyết khác. Nếu không có lỗi trả findings rỗng. Không suy diễn lệnh thành công, không quy thua cho một quyết định. hp0/gold0 là đầu vòng, low là vàng thấp nhất, hp/gold cuối vòng có thể trễ. events là số lệnh ghi nhận. plans gồm [máu,vàng,cấp,kế hoạch,loại lệnh] trên các ảnh chuẩn bị đọc được số mới. Không có plans thì không kết luận chắc chắn về chiến thuật. confidence là high, medium hoặc low.
"""


PROMPT += strategy.GUIDE + """
Nếu có meta, đối chiếu tướng và ô quan sát observed với sơ đồ expected, đồ gear với core.
Nếu locked=false, đội hình chỉ là gợi ý tạm thời, đánh giá khả năng chuyển bài. Đây là dữ liệu nhận dạng chưa đầy đủ. Không suy ra thiếu tướng từ ô chưa đọc, không quy kết thao tác tay cho bot.
Đề xuất một thay đổi cụ thể khả thi với mã other nếu cần. Không coi món ngoài core là sai chỉ vì khác thống kê.
"""


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, ensure_ascii=False)
    os.replace(tmp.name, path)


def event(text):
    for phrase, code in (("frontmost","focus"), ("TimeoutExpired","timeout"),
                         ("OCR quá hạn","timeout"), ("Chưa xác nhận đổi tướng","swap"),
                         ("Kho giảm một món","equipped"), ("Bấm mua XP","xp"),
                         ("Thử ghép 2★","buy"), ("Chọn đồ #","picker"), ("Roll (","roll"), ("Mua XP","xp"),
                         ("Lên cấp","xp"), ("Đã bấm mua","buy"), ("Đã dọn ô","sold"),
                         ("Thử bán","sell"), ("Đã đổi ","change"), ("Thử nhặt","loot"),
                         ("Thử lắp","equip"), ("Thử đưa","place")):
        if phrase in text:
            return code
    return "other"


def facts(game):
    rows = []
    for r in game["rounds"]:
        if not re.fullmatch(r"[1-8]-[1-7]", r["stage"]):
            continue
        row = {"stage":r["stage"], "events":dict(collections.Counter(event(a) for a in r["actions"]))}
        for k in ("hp0","hp","gold0","gold","low","level","blocked"):
            if type(r.get(k)) is int:
                row[k] = r[k]
        row["plans"] = []
        context = r.get("details", [])
        aligned = len(context) == len(r.get("plans", []))
        for i, (h,g,l,a,b) in enumerate(r.get("plans", [])):
            if (all(type(n) is int for n in (h,g,l)) and a in ("save","level","roll")
                    and b in ("idle","roll","xp","buy","other","sell","equip","place","loot")):
                row["plans"].append([h,g,l,a,b])
                if aligned:
                    row.setdefault("details", []).append(strategy.clean_details(context[i]))
        row["plans"] = row["plans"][-40:]
        if "details" in row:
            row["details"] = row["details"][-40:]
        row["signals"] = strategy.signals(row)
        rows.append(row)
    return dict(placement=int(game["placement"]), rounds=rows)


def ask(payload):
    cli = Path.home()/".local/bin/claude-ds"
    with tempfile.TemporaryDirectory() as work:
        proc = subprocess.run([str(cli), "-p", "--bare", "--tools", "", "--strict-mcp-config",
                               "--no-session-persistence", "--permission-mode", "dontAsk"],
                              input=PROMPT+json.dumps(payload, separators=(",",":")), text=True, capture_output=True,
                              cwd=work, timeout=240, check=True)
    raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", proc.stdout.strip())
    items = json.loads(raw)["findings"]
    if not isinstance(items, list) or len(items)>250:
        raise ValueError("invalid findings")
    return items


def supported(row, code):
    if code in strategy.RULES:
        return code in strategy.signals(row)
    if row.get("details") and code in ("bench", "late"):
        # The old rules cannot bypass stricter checks on new recordings.
        matches = strategy.signals(row)
        if code == "bench":
            return "bench_space" in matches and row.get("blocked", 0) >= 2
        if "roll" not in matches:
            return False
    if code == "bench":
        return row.get("blocked",0) >= 2
    if code == "late":
        # Require repeated actionable windows, then combat damage and stranded gold.
        plans = row["plans"]
        return (len(plans)>=4 and all(0<h<=35 and g>=30 and a=="roll" and b in ("idle","other","equip")
                for h,g,_,a,b in plans[-4:]) and row.get("gold",0)>=30
                and 0 < row.get("hp",0) < plans[-1][0] and not row.get("blocked")
                and not any(row["events"].get(k) for k in ("timeout","focus","roll","xp","buy")))
    return code in LESSONS and row["events"].get(code,0) >= (3 if code=="picker" else 1)


def validate(payload, findings):
    rows = {r["stage"]:r for r in payload["rounds"]}
    result = []
    seen = set()
    for item in findings:
        if not isinstance(item,dict):
            raise ValueError("invalid finding")
        stage, code = item.get("stage"), item.get("code")
        confidence = item.get("confidence")
        reason = item.get("reason")
        if not (isinstance(stage,str) and stage in rows and isinstance(code,str)
                and code in (*LESSONS,*strategy.RULES,"other") and confidence in ("high","medium","low")
                and isinstance(reason,str) and reason.strip()):
            continue
        if (stage,code) in seen:
            continue
        seen.add((stage,code))
        verified = confidence=="high" and supported(rows[stage],code)
        finding = dict(stage=stage,code=code,confidence=confidence,reason=reason[:600],verified=verified)
        if verified and code in strategy.RULES:
            finding["evidence"] = strategy.signals(rows[stage])[code]
        result.append(finding)
    if findings and not result:
        raise ValueError("no usable findings")
    return result


def metrics(games):
    return {"games":len(games), "avg":round(sum(g["placement"] for g in games)/len(games),3),
            "top4":sum(g["placement"]<=4 for g in games),
            "late_games":sum(any(f["verified"] and f["code"]=="late" for f in g["findings"]) for g in games)}


def rebuild(root):
    games = [json.loads(p.read_text()) for p in sorted((root/"reviews").glob("*.json"),key=lambda p:int(p.stem))]
    if not games:
        return
    samples = set()
    scenarios = {}
    for g in games:
        for f in g["findings"]:
            if f["verified"] and f["code"] in strategy.RULES:
                key = (f["stage"], f["code"], json.dumps(f["evidence"], sort_keys=True))
                scenarios[key] = [f["stage"], f["code"], f["evidence"]]
            elif f["verified"]:
                samples.add((f["stage"], f["code"]))
    atomic(root/"lessons.json", sorted(samples))
    atomic(root/"strategy.json", list(scenarios.values()))
    n = len(games)
    state = {"reviewed":n, "strategy_examples":len(scenarios), "verified_examples":len(samples)+len(scenarios), "batch":n//25, "rush":False}
    if n>=10:
        end = n//10*10
        block = games[end-10:end]
        counts = collections.Counter(c for g in block for c in {f["code"] for f in g["findings"] if f["verified"]})
        state.update(last10=metrics(block), issues=dict(counts), rush=counts["late"]>=3)
    if n>=50:
        end = n//50*50
        state.update(previous25=metrics(games[end-50:end-25]), recent25=metrics(games[end-25:end]))
    atomic(root/"status.json",state)


def status(root=STORE):
    try:
        result = json.loads((root/"status.json").read_text())
    except (OSError, ValueError):
        result = {"reviewed":0,"batch":0,"rush":False}
    result["errors"] = len(list((root/"errors").glob("*.json")))
    return result


def team_evidence(r):
    from coach.formation import board_map, layouts
    from coach.autoplay import DEFAULT_BOARD_TARGETS
    from coach.config import load_json, DATA_DIR
    from coach.resources import item_key
    teams = layouts()
    name = r.get("target")
    if not isinstance(name,str) or name not in teams:
        return {}
    known = {unit for t in teams.values() for unit in t["cells"]}
    coords = board_map(load_json(DATA_DIR/"rois.json",{}).get("board_hexes") or DEFAULT_BOARD_TARGETS)
    observed = {}
    for pos,unit in (r.get("board") or {}).items():
        if not isinstance(unit,str) or unit not in known:
            continue
        try:
            x,y = map(float,pos.split(","))
        except (ValueError,AttributeError):
            continue
        matches = [i for i,(a,b) in coords.items() if abs(a-x)<.03 and abs(b-y)<.034]
        if len(matches)==1:
            observed.setdefault(unit,[]).append(matches[0])
    allowed = {item_key(i) for i in strategy.RECIPES_BY_NAME}
    gear = {u:[i for i in items if isinstance(i,str) and i in allowed][:3]
            for u,items in (r.get("items") or {}).items() if u in known and isinstance(items,list)}
    builds = load_json(DATA_DIR/"meta_items.json",{})["teams"].get(name,{}).get("builds",{})
    return dict(team=name,locked=bool(r.get("locked")),expected=teams[name]["cells"],observed=observed,gear=gear,
                core={u:[item_key(i) for i in b["items"]] for u,b in builds.items()})


def live_tick(root=STORE, reviewer=ask):
    """Review up to four closed stages per request. A file lock prevents duplicate workers."""
    root.mkdir(parents=True,exist_ok=True)
    with (root/"live.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        source = root.parent/"rounds.json"
        games = json.loads(source.read_text()) if source.exists() else []
        if not games:
            return
        game = games[-1]
        start = int(game["start"])
        if start < max(int((root/"since").read_text()), int(os.getenv("TFT_LIVE_SINCE","0"))):
            return
        closed = game["rounds"] if game.get("placement") else game["rounds"][:-1]
        jobs = {}
        for r in closed:
            if not re.fullmatch(r"[1-8]-[1-7]",r["stage"]):
                continue
            dest = root/"live"/f'{start}-{r["stage"]}.json'
            if dest.exists():
                continue
            failure = root/"live_errors"/dest.name
            if failure.exists() and time.time()<json.loads(failure.read_text())["retry"]:
                continue
            jobs[r["stage"]] = (r,dest,failure)
            if len(jobs) == 4:
                break
        if not jobs:
            return
        payload = facts(dict(placement=0,rounds=[v[0] for v in jobs.values()]))
        payload.pop("placement")
        for row in payload["rounds"]:
            row["meta"] = team_evidence(jobs[row["stage"]][0])
        try:
            checked = validate(payload,reviewer(payload))
        except (ValueError,KeyError,TypeError,OSError,subprocess.SubprocessError) as exc:
            for _,_,failure in jobs.values():
                atomic(failure,dict(error=type(exc).__name__,retry=time.time()+120))
            return
        for row in payload["rounds"]:
            _,dest,failure = jobs[row["stage"]]
            findings = [f for f in checked if f["stage"]==row["stage"]]
            atomic(dest,dict(payload=dict(rounds=[row]),findings=findings))
            failure.unlink(missing_ok=True)
            print("Live review",dest.stem,len(findings),flush=True)


def live_examples(root):
    for path in sorted((root/"live").glob("*.json")):
        data = json.loads(path.read_text())
        for f in validate(data["payload"],data["findings"]):
            if not f["verified"]:
                continue
            if f["code"] in strategy.RULES:
                yield strategy.example(f["stage"],f["code"],f["evidence"])
            else:
                situation, correction = LESSONS[f["code"]]
                yield f'Vòng {f["stage"]}. {situation}. Nên xử lý thế nào?', correction


def examples(root=STORE):
    yield from live_examples(root)
    scenarios = root/"strategy.json"
    if scenarios.exists():
        for stage, code, evidence in json.loads(scenarios.read_text()):
            if code in strategy.RULES and re.fullmatch(r"[1-8]-[1-7]", stage):
                yield strategy.example(stage, code, evidence)
    path = root/"lessons.json"
    if path.exists():
        for stage, code in json.loads(path.read_text()):
            if code in LESSONS and re.fullmatch(r"[1-8]-[1-7]",stage):
                situation, correction = LESSONS[code]
                yield f"Vòng {stage}. {situation}. Nên xử lý thế nào?", correction


def tick(root=STORE, reviewer=ask):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        source = root.parent/"rounds.json"
        for game in json.loads(source.read_text()) if source.exists() else []:
            if not game.get("placement") or game["start"] < int((root/"since").read_text()):
                continue
            name = str(int(game["start"]))+".json"
            job = root/"queue"/name
            if not (root/"reviews"/name).exists() and not job.exists():
                atomic(job,facts(game))
        for job in sorted((root/"queue").glob("*.json")):
            dest = root/"reviews"/job.name
            if dest.exists():
                continue
            failure = root/"errors"/job.name
            attempts = 0
            if failure.exists():
                err = json.loads(failure.read_text())
                attempts = err["attempts"]
                if time.time()<err["retry"]:
                    continue
            data = json.loads(job.read_text())
            try:
                findings = validate(data,reviewer(data))
            except (ValueError,KeyError,TypeError,OSError,subprocess.SubprocessError) as exc:
                atomic(failure,dict(error=type(exc).__name__,attempts=attempts+1,
                                    retry=time.time()+min(3600,60*2**min(attempts,6))))
                continue
            atomic(dest,dict(placement=data["placement"],findings=findings))
            failure.unlink(missing_ok=True)
            print("Reviewed",job.stem,len(findings),flush=True)
        if len(list((root/"reviews").glob("*.json"))) != status(root)["reviewed"]:
            rebuild(root)


if __name__ == "__main__":
    STORE.mkdir(parents=True, exist_ok=True)
    if not (STORE/"since").exists():
        (STORE/"since").write_text(str(int(time.time())))
    parent = int(os.getenv("TFT_REVIEW_PARENT", "0"))
    while True:
        if parent:
            try:
                os.kill(parent,0)
            except ProcessLookupError:
                break
        try:
            tick()
        except (ValueError,OSError,KeyError,TypeError) as exc:
            print("Review worker:",type(exc).__name__,flush=True)
        time.sleep(15)
