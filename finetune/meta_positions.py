"""Build non-overlapping Set 19 formations from MetaTFT's cell frequencies."""
import argparse
import json
import math
import re
import time
from pathlib import Path

from coach.meta_scorer import load_meta_comps
from finetune.meta_items import DATA, key
from finetune.crawl_metatft import _get

CACHE = DATA.parent / ".runtime" / "mt_positions"


def assign(counts):
    """Maximum-product assignment over observed cells. Each unit and cell is used once."""
    names = list(counts)
    states = {0: (0., {})}
    for cell in range(1, 29):
        updated = states.copy()
        for i, name in enumerate(names):
            n = counts[name].get(cell, 0)
            if not n:
                continue
            bit = 1 << i
            score = math.log(n / sum(counts[name].values()))
            for mask,(prior, path) in states.items():
                if mask & bit:
                    continue
                if prior + score > updated.get(mask | bit, (-math.inf,))[0]:
                    updated[mask | bit] = (prior + score, {**path, name:cell})
        states = updated
    return states.get((1 << len(names)) - 1, (0, {}))[1]


def formation(comp, raw, cid):
    results = raw["results"]
    if (raw["tft_set"] != "TFTSet19" or str(raw["queue_id"]) != "1100"
            or str(results["cluster"]) != cid or not cid.startswith(str(raw["cluster_id"]))):
        raise ValueError(f"Wrong MetaTFT dataset for {cid}")
    units = {key(k):v for k,v in results["positioning"]["units"].items()
             if re.fullmatch(r"DA_[A-Za-z_]+19", k)}
    # MetaTFT separates the transformations. Use the most observed form.
    forms = [v for k,v in results["positioning"]["units"].items()
             if k in ("DA_Seraphine19_Indie","DA_SeraphineRisingStar19","DA_SeraphineSuperstar19")]
    if forms:
        units["seraphine"] = max(forms,key=lambda v:sum(p["count"] for p in v["positions"]))
    counts = {}
    for name in comp["units"]:
        freq = {}
        for pos in units.get(key(name), {}).get("positions", []):
            match = re.fullmatch(r"cell_(\d+)",pos["cell"])
            if match and 1 <= int(match[1]) <= 28 and type(pos["count"]) is int and pos["count"] > 0:
                freq[int(match[1])] = pos["count"]
        total = sum(freq.values())
        if total >= 100:
            counts[name] = {k:v for k,v in freq.items() if v >= total * .025}
    if comp["carry"] not in counts or len(counts) < len(comp["units"]) * .7:
        return None
    cells = assign(counts)
    if not cells:
        return None
    return dict(cluster=cid, updated=raw["updated"], cells=cells,
                samples={u:counts[u][cell] for u,cell in cells.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--training", action="store_true")
    args = parser.parse_args()
    teams = json.loads((DATA/"meta_items.json").read_text())["teams"]
    # These compositions use variant names absent from the item mappings.
    options = CACHE.parent / "mt_comp_options.json"
    if options.exists():
        opts = json.loads(options.read_text())
        if opts.get("tft_set") != "TFTSet19":
            raise ValueError("Wrong set for team options")
        for comp in load_meta_comps():
            if comp["name"] in teams:
                continue
            roster = {key(u) for u in comp["units"]}
            candidates = []
            for cid,levels in opts["results"]["options"].items():
                for rows in levels.values():
                    for row in rows:
                        names = {key(u.split("19_")[0]) for u in row["units_list"].split("&")}
                        if key(comp["carry"]) in names and row["count"] >= 100:
                            candidates.append((len(roster & names)/len(roster | names),row["count"],cid))
            score,_,cid = max(candidates,default=(0,0,None))
            if score >= .8:
                teams[comp["name"]] = dict(cluster=cid)
    ids = sorted({t["cluster"] for t in teams.values()})
    CACHE.mkdir(exist_ok=True, parents=True)
    if args.refresh:
        current = _get("latest_cluster_id")
        cluster = str(current["cluster_id"])
        if current["tft_set"] != "TFTSet19" or not all(c.isdigit() and c.startswith(cluster) for c in ids):
            raise ValueError("Refresh team-to-cluster mappings first")
        for cid in ids:
            d = _get(f"comp_details?comp={cid}&cluster_id={cluster}")
            (CACHE/f"{cid}.json").write_text(json.dumps(d))
            time.sleep(.6)
    layouts = {}
    for comp in load_meta_comps():
        cid = teams.get(comp["name"],{}).get("cluster")
        if not cid:
            continue
        raw = json.loads((CACHE/f"{cid}.json").read_text())
        layout = formation(comp,raw,cid)
        if layout:
            layouts[comp["name"]] = layout
    if not layouts:
        raise ValueError("No reliable formations")
    if args.training:
        from coach.formation import verified_examples
        from finetune.continuous import REVIEW, example
        rows = [json.loads(s) for s in REVIEW.read_text().splitlines() if s.strip()] if REVIEW.exists() else []
        rows = [r for r in rows if r.get("source") != "metatft_set19_positions"]
        for q,a in verified_examples(layouts,load_meta_comps()):
            rows.append(dict(example(q,a),source="metatft_set19_positions"))
        draft = REVIEW.with_suffix(".tmp")
        draft.write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows))
        draft.replace(REVIEW)
    dest = DATA/"meta_positions.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(source="https://www.metatft.com/comps", set="TFTSet19",
                                   teams=layouts), ensure_ascii=False, indent=1))
    tmp.replace(dest)
    print(len(layouts), "teams", sum(len(t["cells"]) for t in layouts.values()),"positions")


if __name__ == "__main__":
    main()
