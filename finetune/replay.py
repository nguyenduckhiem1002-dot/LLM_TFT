"""Rule-labelled exercises. Never copy actions from the live policy."""
import json
from coach.llm_client import (SYSTEM_DECISION, build_round_plan_prompt,
                              build_item_holder_prompt, build_augment_prompt)
from coach.parser import GameState
from finetune.prepare_data import build_sample_records


def decision(prompt, reason, answer, group_id=None):
    content = f"<think>\n{reason}\n</think>\n\n" + json.dumps(answer, ensure_ascii=False)
    row = {"messages": [{"role": role, "content": value} for role, value in
                         zip(("system", "user", "assistant"), (SYSTEM_DECISION, prompt, content))]}
    if group_id:
        row["group_id"] = group_id
    return row


def exercises(bis, teams):
    yield from build_sample_records()
    for i, (name, info) in enumerate(sorted(bis.items())):
        for item in info["items"][:2]:
            others = [n for n in sorted(bis) if item not in bis[n]["items"]
                      and bis[n]["role"] != info["role"]]
            if not item or len(others)<2:
                continue
            start = i % (len(others)-1)
            units = others[start:start+2]
            units.insert(i%3,name)
            yield decision(build_item_holder_prompt(item, units),
                           f"{item} thuộc bộ đồ ưu tiên của {name}.", {"holder": name})
    augments = ["Rolling For Days [MetaTFT: chung S]: Gain 10 free Shop rerolls.",
                "Recombobulator [MetaTFT: chung B]: Champions on your board permanently transform into random champions 1 cost tier higher.",
                "Cognitive Tax [MetaTFT: chung B]: Gain 8 gold and 1 XP."]
    for i, team in enumerate(teams):
        carry = team["carry"]
        front = [n for n in team["front"] if n in team["units"] and n != carry]
        board = list(dict.fromkeys([carry]+front+team["units"]))[:7]
        if len(board)!=7 or not front:
            continue
        st = GameState(stage="4-1",level=7,xp="4/60",target_comp=team["name"],
                       target_comp_units=team["units"],board=board)
        for hp,gold,action,reason in [(85,49,"save","Máu còn cao, giữ lãi."),
                                      (12,39,"roll","Máu nguy hiểm, tìm nâng cấp ngay.")]:
            st.hp, st.gold = hp,gold
            row = decision(build_round_plan_prompt(st),reason,
                           dict(action=action,buy=[],sell=[],**{"in":[]},out=[],carry=carry,
                                items={},front=[n for n in front if n in board]))
            # Buys, swaps and items are not labelled here, so these rows only score action/carry/front.
            row["partial_plan"] = True
            yield row
        if team['playstyle'].startswith('lvl '):
            st.stage="3-2"
            a=i%3
            yield decision(build_augment_prompt(st,augments[a:]+augments[:a]),
                           "Ưu tiên lượt roll miễn phí cho bài reroll.",dict(pick=(-a)%3+1))
    suffix = build_sample_records()[1]["messages"][1]["content"].splitlines()[-1]
    for i in range(20):
        for hp,gold,xp,action,reason in [(80+i,30+i,0,"save","Giữ lãi khi còn khỏe."),
                                         (9+i,32+i,0,"roll","Máu thấp, còn xa mốc lên cấp, roll để ổn định."),
                                         (60+i,54+i,56,"level","Mua 4 XP lên cấp vẫn giữ 50 vàng.")]:
            prompt=f"Vòng 4-1. Level 7 (XP {xp}/60), vàng {gold}, máu {hp}.\n{suffix}"
            yield decision(prompt,reason,dict(action=action), group_id=f"synthetic-stage4-{i//2}")


def corrections(root):
    """Convert locally confirmed missed rolls into conditional planning exercises."""
    path = root/"strategy.json"
    if not path.exists():
        return
    suffix = build_sample_records()[1]["messages"][1]["content"].splitlines()[-1]
    for stage, code, evidence in json.loads(path.read_text()):
        if code != "roll":
            continue
        h,g,l,reserve = (evidence.get(k) for k in ("hp","gold","level","reserve"))
        if not (all(type(n) is int for n in (h,g,l,reserve)) and
                0<h<=35 and 10<=g<=200 and 1<=l<=11 and 0<=reserve<=g-2):
            continue
        prompt = (f"Vòng {stage}. Level {l}, vàng {g}, máu {h}. Dự trữ {reserve} vàng. "
                  "Sân yếu, hàng chờ còn chỗ, shop chưa có nâng cấp, cần ổn định ngay.\n"
                  +suffix)
        yield decision(prompt,"Roll một lần, kiểm tra shop rồi dừng khi sân ổn hoặc chạm dự trữ.",
                       {"action":"roll"})
