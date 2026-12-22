"""Rank distinct craftable builds for matching Set 19 teams from MetaTFT."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import re
from coach.item_advisor import RECIPES
from finetune.crawl_metatft import _get, ROOT

DATA = ROOT / "data"
def key(name):
    return re.sub("[^a-z]", "", name.removeprefix("DA_").lower())


def rank(builds, options, comps):
    if (builds["tft_set"] != "TFTSet19" or options["tft_set"] != "TFTSet19"
            or builds["cluster_id"] != options["cluster_id"]):
        raise ValueError("Set or cluster mismatch")
    items = {key(en):en for en, _ in RECIPES.values()}
    teams = {}
    for cluster, levels in options["results"]["options"].items():
        rows = [r for level in levels.values() if isinstance(level,list) for r in level]
        if rows:
            best = max(rows, key=lambda r:r["count"])
            teams[cluster] = {key(u) for u in best["units_list"].split("&")}
    groups = defaultdict(list)
    for cluster, stats in builds["results"].items():
        for r in stats.get("builds", []):
            kit = [items.get(key(i)) for i in r.get("buildName", [])]
            if len(kit)==3 and all(kit) and len(set(kit))==3 and r["count"]>=200:
                groups[cluster,key(r["unit"])].append((r["avg"],r["count"],kit))
    result = {}
    for comp in comps:
        roster = {key(u) for u in comp["units"]}
        carry = key(comp["carry"])
        matches = [(len(team & roster)/len(team | roster), cid) for cid,team in teams.items()
                   if carry in team and (cid,carry) in groups]
        overlap, cid = max(matches, default=(0,None))
        if overlap < .5:
            continue
        chosen = {}
        for unit in comp["units"]:
            rows = groups.get((cid,key(unit)),[])
            if not rows:
                continue
            floor = max(r[1] for r in rows)*.10
            avg,count,kit = min((r for r in rows if r[1]>=floor), key=lambda r:(r[0],-r[1]))
            chosen[unit] = dict(items=kit, count=count, avg=avg)
        result[comp["name"]] = dict(cluster=cid, builds=chosen)
    return result


def alternatives(builds):
    """Popularity among recorded builds for each champion, including off-team holders."""
    from collections import Counter
    totals,counts = Counter(),defaultdict(Counter)
    valid = {key(en):en for en,_ in RECIPES.values()}
    for stats in builds["results"].values():
        for row in stats.get("builds",[]):
            unit = key(row["unit"])
            totals[unit] += row["count"]
            for raw in set(row.get("buildName") or []):
                if key(raw) in valid:
                    counts[unit][valid[key(raw)]] += row["count"]
    return {unit:{item:round(n/totals[unit],4) for item,n in data.items()
                  if n>=200 and n>=totals[unit]*.004}
            for unit,data in counts.items()}


def artifacts(builds):
    from collections import Counter
    counts = Counter()
    for stats in builds["results"].values():
        for row in stats.get("builds", []):
            if "DA_Artifact_LudensTempest" in (row.get("buildName") or []):
                counts[key(row["unit"])] += row["count"]
    return {"luden's tempest": {u:n for u,n in counts.items() if n >= 10}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path)
    args = parser.parse_args()
    def read(k):
        return json.loads((args.cache/(k+".json")).read_text()) if args.cache else _get(k)
    builds, options = read("comp_builds"), read("comp_options")
    comps = []
    for path in ["meta_comps.json", "meta_comps_metatft.json"]:
        comps.extend(json.loads((DATA/path).read_text()))
    ranked = rank(builds,options,comps)
    if not ranked:
        raise ValueError("No matching teams")
    dest = DATA/"meta_items.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(source="https://www.metatft.com/comps", updated=builds["updated"],
                                   set=builds["tft_set"], teams=ranked, alternatives=alternatives(builds), artifacts=artifacts(builds)),ensure_ascii=False,indent=1))
    tmp.replace(dest)
    print(len(ranked), "comps",sum(len(v["builds"]) for v in ranked.values()),"builds")


if __name__ == "__main__":
    main()
