"""Planning-frame observations. Presence from HP bars, identity from the tracker."""
from functools import lru_cache
from coach.config import DATA_DIR, load_json
from coach.formation import board_map, layouts, row_col
from coach.resources import item_key
from coach.emblems import emblem_name
from coach.item_advisor import COMPONENTS, RECIPES


@lru_cache(maxsize=1)
def coords():
    from coach.autoplay import DEFAULT_BOARD_TARGETS
    return board_map(load_json(DATA_DIR/"rois.json",{}).get("board_hexes") or DEFAULT_BOARD_TARGETS)


def collect(bars, occupied, board, bench, slots, labels, worn):
    cells = {}
    for x,y in bars:
        matches = [c for c,(a,b) in coords().items() if abs(a-x)<.031 and abs(b-y-.047)<.034]
        if len(matches)!=1:
            continue
        key=str(matches[0])
        names=[n for (a,b),n in board.items() if abs(a-x)<.028 and abs(b-y-.047)<.034]
        cells[key] = names[0] if len(names)==1 and key not in cells else None
    visible=list(cells.values())
    return dict(cells=cells,bench={str(i+1):bench.get(i) for i in sorted(occupied)},
                loose=None if slots is None else [labels.get(round(y,3)) for y in slots],
                inferred={n:sorted(v) for n,v in worn.items() if visible.count(n)==1})


def record(row, frame, now, target, locked):
    last=row.get("field",{})
    stable = {k:v for k,v in frame["cells"].items() if v and last.get("cells",{}).get(k)==v
              and last.get("team")==target and 0<=now-last.get("time",0)<=6}
    row["field"]=dict(frame,stable=stable,time=now,team=target,locked=bool(locked),
                      scans=last.get("scans",0)+1)
    if frame["loose"] is None and last.get("loose") is not None:
        row["field"].update(loose=last["loose"],inventory_time=last.get("inventory_time",last["time"]))
    elif frame["loose"] is not None:
        row["field"]["inventory_time"]=now
    if not frame["bench"] and last.get("team")==target and (last.get("bench") or last.get("previous_bench")):
        row["field"].update(previous_bench=last.get("bench") or last["previous_bench"],
                            bench_time=last.get("bench_time",last["time"]))
    if stable:
        row["confirmed_field"]=row["field"]


def evidence(frame):
    teams=layouts()
    known=set(load_json(DATA_DIR/"champion_costs.json",{})) | {u for t in teams.values() for u in t["cells"]}
    allowed={item_key(c["en"]) for c in COMPONENTS}|{item_key(i) for i,_ in RECIPES.values()}
    builds=load_json(DATA_DIR/"meta_items.json",{}).get("teams",{})
    allowed.update(item_key(i) for t in builds.values() for b in t.get("builds",{}).values() for i in b["items"])
    def clean(x):
        if isinstance(x,str) and (item_key(x) in allowed or emblem_name(x)):
            return item_key(x)
    def clean_bench(slots):
        return {k:n if n in known else None for k,n in slots.items()
                if k in "123456789" and len(k)==1} or None
    observed={}
    for k,n in frame["cells"].items():
        if k in map(str,range(1,29)) and n in known and frame["stable"].get(k)==n:
            observed.setdefault(n,[]).append(int(k))
    name=frame["team"]
    slots=frame.get("loose")
    return dict(team=name if name in teams else None,locked=bool(frame["locked"]),
                expected=teams.get(name,{}).get("cells",{}),observed=observed,
                unidentified=len(frame["cells"])-sum(map(len,observed.values())),
                bench=clean_bench(frame["bench"]),
                previous_bench=clean_bench(frame.get("previous_bench",{})),
                bench_age=frame["time"]-frame.get("bench_time",frame["time"]),
                loose=[clean(v) for v in slots] if slots is not None else None,
                inventory_age=frame["time"]-frame.get("inventory_time",frame["time"]),
                inferred_gear={u:[clean(i) for i in gear][:3] for u,gear in frame["inferred"].items() if u in observed},
                core={u:[item_key(i) for i in b["items"]] for u,b in builds.get(name,{}).get("builds",{}).items()})


def lesson(stage,meta):
    """A conditional MetaTFT exercise, never copy free-form teacher advice or actions."""
    team=meta.get("team")
    if "inferred_gear" not in meta or not isinstance(team,str):
        return
    layout=layouts().get(team)
    if not layout or meta.get("expected")!=layout["cells"]:
        return
    units=[]
    for unit,cell in layout["cells"].items():
        seen=meta["observed"].get(unit,[])
        if len(seen)==1 and type(seen[0]) is int and 1<=seen[0]<=28 and layout["samples"].get(unit,0)>=100:
            units.append((unit,seen[0],cell))
    if not units:
        return
    def location(c):
        r,col=row_col(c)
        return f"hàng {r} cột {col}"
    current=", ".join(f"{u} {location(a)}" for u,a,_ in units)
    targets=", ".join(f"{u} {location(b)}" for u,_,b in units)
    return (f"Vòng {stage}. Đang thấy {current}. Nếu theo {team}, vị trí tham khảo MetaTFT là gì?",
            f"Đếm từ trước ra sau, trái sang phải. {targets}. Kiểm tra ô trống và hướng đối thủ trước khi đổi.")


def badges(dark,x,y):
    """Count visible lower-left item borders below a health bar at 1280x752."""
    for i in range(3):
        if not any(dark[y+dy,x+dx:x+dx+17].sum()>=15 and
                   dark[y+dy-13:y+dy+1,x+dx].sum()>=11
                   for dx in range(-30+17*i,-25+17*i) for dy in range(21,26)):
            return i
    return 3


def visible_gear(path):
    from PIL import Image
    import numpy as np
    from coach.autoplay import AutoPlayer
    with Image.open(path) as img:
        if img.size!=(1280,752):
            return None
        dark=np.asarray(img.convert("RGB")).max(axis=2)<35
    bench,bars=AutoPlayer.detect_units(path)
    result={"board":{},"bench":{}}
    for area,positions in (("board",bars),("bench",bench)):
        for x,y in positions:
            count=badges(dark,round(x*1280),round(y*752))
            if not count:
                continue
            if area=="bench":
                key=AutoPlayer._slot_idx(x)+1
            else:
                matches=[c for c,(a,b) in coords().items() if abs(a-x)<.031 and abs(b-y-.047)<.034]
                if len(matches)!=1:
                    continue
                key=matches[0]
            result[area][str(key)]=count
    return result
