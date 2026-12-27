"""Offline experiments on reviewed positions and rehearsal, never publish to the serving path."""
import argparse
import hashlib
import json
import re
import shutil
import tempfile
from coach.formation_teacher import examples
from coach.round_learning import STORE
from finetune import continuous
from finetune.prepare_data import SYSTEM_DECISION, prompt_key


def select(pool, questions, repeats=1, extra_holders=0):
    # Deduplicate the same observed position in adjacent rounds.
    seen = set()
    selected = []
    layouts = []
    practice = []
    categories = {"plan":[], "action":[], "holder":[], "pick":[]}
    for row in sorted(pool,key=lambda r:hashlib.sha256(prompt_key(r).encode()).digest()):
        q = prompt_key(row)
        if row["messages"][0]["content"]==SYSTEM_DECISION:
            gold = continuous.answer(row["messages"][-1]["content"])
            categories["plan" if "front" in gold else next(iter(gold))].append(row)
        elif q in questions:
            key = re.sub(r"^Vòng \d-\d\. ","",q)
            if key not in seen:
                selected.append(row)
                seen.add(key)
        elif q.startswith("Theo MetaTFT, xếp đội hình"):
            layouts.append(row)
        elif "Đang thấy " not in q:
            practice.append(row)
    if not selected:
        raise ValueError("No approved positions in train")
    picks = categories["pick"][:6]
    decision = picks+categories["plan"][:16]+categories["action"][:20-len(picks)]
    # Unlabelled plans are not trained on, so holder decisions fill the remaining rehearsal slots.
    decision += categories["holder"][:48+extra_holders-len(decision)]
    knowledge_count = 112 - extra_holders
    if extra_holders not in (0,16) or not 1 <= repeats <= 6 or len(selected)*repeats > knowledge_count:
        raise ValueError("Too many position samples")
    sample = (selected*repeats+layouts+practice)[:knowledge_count]+decision
    if len(sample)!=160 or len(decision)!=48+extra_holders or not picks:
        raise ValueError("Insufficient rehearsal coverage")
    return sample


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("start",type=int)
    parser.add_argument("--focused",action="store_true",help="Rehearse each reviewed position six times per epoch for three epochs")
    parser.add_argument("--holder-replay",action="store_true",help="Add 16 holder decisions in place of general QA")
    args=parser.parse_args()
    live=continuous.RUNS
    target=continuous.ROOT/".runtime/formation-trials"
    target.mkdir(exist_ok=True)
    trial=continuous.Path(tempfile.mkdtemp(prefix=f"{args.start}-",dir=target))
    shutil.copytree(live/"holdout",trial/"holdout")
    base=json.loads((live/"latest.json").read_text())["adapter"]
    (trial/"latest.json").write_text(json.dumps(dict(adapter=base)))
    questions={q for q,_ in examples(STORE,start=args.start)}
    print("Trial",trial,"reviewed prompts",len(questions),flush=True)
    continuous.RUNS=trial
    try:
        continuous.run(120 if args.focused else 40,1,trial_questions=questions,
                       trial_repeats=6 if args.focused else 1,extra_holders=16 if args.holder_replay else 0)
    finally:
        continuous.RUNS=live


if __name__=="__main__":
    main()
