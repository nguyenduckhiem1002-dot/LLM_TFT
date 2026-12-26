"""One-time review of legacy plans. Only numeric economy evidence leaves the machine."""
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from coach.round_learning import atomic
from finetune.prepare_data import build_sample_records, prompt_key, write_jsonl
from finetune.metrics import strict_object, valid_shape
from finetune.replay import decision

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT/".runtime/legacy-review"
SCHEMA = dict(action="save",buy=[],sell=[],**{"in":[]},out=[],carry="",items={},front=[])
STATE = re.compile(r"Vòng ([1-8]-[1-7])\. Level (\d+) \(XP (\d+)/(\d+)\), vàng (\d+), máu (\d+), ra sân tối đa (\d+)\.")
GUIDE = """Kiểm duyệt dữ liệu huấn luyện TFT. Tất cả các mẫu đều thiếu thông tin sân, dự bị và trang bị thực tế. Loại toàn bộ nhãn xếp bài, mua bán và đồ. Chỉ xét nhãn kinh tế độc lập của từng dòng.
Mỗi dòng là [id,vòng,cấp,xp,xp_cần,vàng,máu,số_ô_sân,hành_động_đề_xuất]. ID đại diện cho tất cả bản ghi có cùng tình huống kinh tế và hành động.
Chỉ duyệt khi hành động đã cho hợp lý với độ tin cậy cao dựa trên các số liệu này. Không giả định sức mạnh sân hay lõi. Bỏ qua tình huống mơ hồ, sai XP, hành động không đủ tiền, roll vô cớ, giữ tiền khi sắp chết, lên cấp không có lợi ích rõ. Ưu tiên giữ lãi khi khỏe, ổn định khi nguy cấp. Không sửa nhãn. Kiểm tra hết các dòng. Trả đúng một JSON {"approved":[id,...]} chứa các ID được duyệt, số nguyên, không lặp, còn lại đều bị loại. Không giải thích.\n"""


def snapshot(path):
    rows, ids = [], {}
    for line, raw in enumerate(path.read_text().splitlines(),1):
        m = json.loads(raw)["messages"]
        if not m[1]["content"].startswith("Kế hoạch vòng chuẩn bị:"):
            continue
        prompt = m[1]["content"].replace("\nTrên sân:", "\nTrên sàn:")
        parts = prompt.splitlines()
        if parts[3:6] != ["Trên sàn: chưa rõ.", "Hàng chờ: trống.", "Đồ chờ: không có."]:
            raise ValueError(f"Unexpected evidence at {line}")
        match = STATE.fullmatch(parts[1])
        if not match:
            raise ValueError(f"Bad state at {line}")
        state = [match[1], *map(int,match.groups()[1:])]
        old = json.loads(m[-1]["content"].split("</think>")[-1])
        plan = {k:old[k] for k in SCHEMA}
        plan["items"] = {name:[re.sub(r" \([^()]*\)$","",item)] for name,item in old["items"].items()}
        if not valid_shape(plan, SCHEMA):
            raise ValueError(f"Invalid plan at {line}")
        key = (*state,plan["action"])
        idx = ids.setdefault(key,len(ids)+1)
        rows.append(dict(line=line,id=idx,prompt=prompt,plan=plan,full_plan_eligible=False))
    groups = [[idx,*key] for key,idx in ids.items()]
    return rows,groups


def check(raw, allowed):
    obj = strict_object(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$","",raw.strip()))
    if not isinstance(obj,dict) or set(obj)!={"approved"} or not isinstance(obj["approved"],list):
        raise ValueError("Missing verdict")
    ids = obj["approved"]
    if any(type(i) is not int or i not in allowed for i in ids) or len(set(ids))!=len(ids):
        raise ValueError("Invalid review IDs")
    return ids


def batches(groups):
    for start in range(0,len(groups),96):
        chunk = groups[start:start+96]
        prompt = GUIDE + json.dumps(chunk,separators=(",",":"))
        yield hashlib.sha256(prompt.encode()).hexdigest(), prompt, {g[0] for g in chunk}


def review(job):
    digest,prompt,allowed = job
    path = STORE/"reviews"/(digest+".json")
    if path.exists():
        check(path.read_text(),allowed)
        return
    with tempfile.TemporaryDirectory() as work:
        proc = subprocess.run([str(Path.home()/".local/bin/claude-ds"),"-p","--bare","--tools","",
                               "--strict-mcp-config","--no-session-persistence","--permission-mode","dontAsk"],
                              input=prompt,text=True,capture_output=True,cwd=work,timeout=900,check=True)
    ids = check(proc.stdout,allowed)
    atomic(path,dict(approved=ids))
    print("Reviewed",min(allowed),max(allowed),"approved",len(ids),flush=True)


def safe(state):
    stage,level,xp,need,gold,hp,slots,action = state
    if (slots!=level or {1:2,2:2,3:6,4:10,5:20,6:36,7:60,8:68}.get(level)!=need
            or not 0<=xp<need or xp%2 or not 0<hp<=100 or not 0<=gold<=150):
        return False
    if action=="save":
        return hp>=55 and int(stage[0])<=3 and gold<60
    if action=="roll":
        return stage[0]>="3" and stage[-1] in "12356" and hp<=25 and gold>=10 and need-xp>gold
    return action=="level" and gold-((need-xp+3)//4)*4>=50 and need-xp<=8 and hp>=50


def holdouts():
    for folder in (ROOT/"data/finetune",ROOT/".runtime/training/holdout"):
        for name in ("valid","test"):
            path = folder/(name+".jsonl")
            if path.exists():
                for line in path.read_text().splitlines():
                    yield json.loads(line)


def state_key(prompt):
    match = re.search(r"Vòng ([1-8]-[1-7])\. Level (\d+) \(XP (\d+)/(\d+)\), vàng (\d+), máu (\d+)",prompt)
    return (match[1],*map(int,match.groups()[1:])) if match else None


def audit(root, reserved):
    rows,groups = snapshot(root/"source.jsonl")
    approved = set()
    for digest,_,allowed in batches(groups):
        review_path = root/"reviews"/(digest+".json")
        approved.update(check(review_path.read_text(),allowed))
    states = collections.Counter(tuple(g[1:7]) for g in groups)
    excluded = {state_key(prompt_key(r)) for r in reserved}
    suffix = build_sample_records()[1]["messages"][1]["content"].splitlines()[-1]
    reasons = {"save":"Máu còn cao, giữ vàng lấy lãi.",
               "level":"Lên cấp vẫn giữ đủ 50 vàng.",
               "roll":"Máu thấp, còn xa mốc lên cấp. Roll từng lần và dừng khi sân ổn."}
    verdicts = {}
    pool = []
    for idx,stage,level,xp,need,gold,hp,slots,action in groups:
        key = (stage,level,xp,need,gold,hp)
        if idx not in approved:
            result = "teacher_rejected"
        elif states[key]>1:
            result = "conflict"
        elif key in excluded:
            result = "holdout"
        elif not safe([*key,slots,action]):
            result = "local_veto"
        else:
            result = "approved"
            prompt = f"Vòng {stage}. Level {level} (XP {xp}/{need}), vàng {gold}, máu {hp}.\n{suffix}"
            pool.append(decision(prompt,reasons[action],{"action":action}))
        verdicts[idx] = result
    ledger = [dict(line=r["line"],id=r["id"],economy=verdicts[r["id"]],full_plan_eligible=False)
              for r in rows]
    return pool,ledger,dict(lines=len(rows),groups=len(groups),teacher_approved=len(approved),
                            verdicts=dict(collections.Counter(verdicts.values())))


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finalize(root, reserved):
    pool,ledger,report = audit(root,reserved)
    write_jsonl(root/"verdicts.jsonl",ledger)
    write_jsonl(root/"approved.jsonl",pool)
    report["sha256"] = fingerprint(root/"approved.jsonl")
    atomic(root/"complete.json",report)
    return report


def approved_pool(root=STORE, reserved=None):
    if not (root/"complete.json").exists():
        return []
    report = json.loads((root/"complete.json").read_text())
    if fingerprint(root/"approved.jsonl") != report["sha256"]:
        raise ValueError("Changed approved data")
    # Reconstruct from typed facts and every verdict, never ingest reviewer prose.
    pool,_,_ = audit(root,holdouts() if reserved is None else reserved)
    saved = [json.loads(line) for line in (root/"approved.jsonl").read_text().splitlines()]
    if pool != saved:
        raise ValueError("Review changed, rerun legacy_review before training")
    return pool


if __name__=="__main__":
    if not (STORE/"source.jsonl").is_file():
        raise SystemExit("Place the legacy snapshot in .runtime/legacy-review/source.jsonl")
    rows,groups = snapshot(STORE/"source.jsonl")
    if not groups:
        raise ValueError("No legacy plans")
    write_jsonl(STORE/"normalized.jsonl",rows)
    atomic(STORE/"groups.json",groups)
    print(len(rows),len(groups),flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(review,batches(groups)))
    print(finalize(STORE,holdouts()))
