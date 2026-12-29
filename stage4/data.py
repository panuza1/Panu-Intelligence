"""Build reproducible, disjoint contest splits and a large exact path problem."""
from pathlib import Path
import random
import re

from panu.benchmark import atomic_json,read_json
from panu.tasks import digest
from semantics.data import source
from stage2.sandbox import canonical_math_answer
from stage3.data import norm,AIME_HASH

ROOT=Path("evidence/stage4")
DATA=Path("data/stage4")
PREVIOUS=("data/semantic/public.json","data/stage2/s2a_public.json","data/stage2/s2b_dev_public.json",
          "data/stage2/s2b_test_public.json","data/stage3/public.json")


def shipping(seed,width,layers,outgoing):
    """Generate a structured scheduling task and an independent backward minimum-cost key."""
    rng=random.Random(seed)
    arcs={}
    for layer in range(layers-1):
        for origin in range(width):
            arcs[layer,origin]=[(t,rng.randrange(10,95)) for t in sorted(rng.sample(range(width),outgoing))]
    # Every last-layer state can exit. State a concrete terminal surcharge.
    end=[rng.randrange(15,60) for _ in range(width)]
    finish=end.copy()
    for layer in reversed(range(layers-1)):
        finish=[min(cost+finish[target] for target,cost in arcs[layer,origin]) for origin in range(width)]
    narrative=(
        f"A manufacturer moves a batch through shifts 0 to {layers-1}, starting at station 0 in shift 0. "
        "For each handoff it pays the listed fee. Every handoff goes to the next shift. "
        f"At shift {layers-1}, exit surcharges by station index are {end}. "
        "What is the minimum total fee, including the final surcharge?\n"
        "Each row lists shift, station, then (next station, fee) pairs. "
        "Routes omitted from the table are forbidden.\n"
    )
    rows=[f"{shift},{a}: "+", ".join(f"{b}={w}" for b,w in ns) for (shift,a),ns in arcs.items()]
    return narrative+"\n".join(rows),str(finish[0])


def build():
    import pyarrow.parquet as pq
    rng=random.Random(440271)
    old_ids=set()
    old_text=set()
    for path in PREVIOUS:
        old=read_json(Path(path))
        old_ids.update(old)
        old_text.update(map(norm,old.values()))
    stage3_test=set(read_json(Path("data/stage3/contest.json")))
    records={}
    keys={}
    splits={"dev":[],"test":[],"audit":[],"stress":[]}
    def add(uid,q,answer,group,split):
        if uid in records or norm(q) in old_text:
            raise ValueError("Duplicate stage 4 item")
        old_text.add(norm(q))
        records[uid]=q
        keys[uid]=dict(answer=str(answer),group=group)
        splits[split].append(uid)
    for lv in (4,5):
        items=[x for x in source("math500.jsonl") if x["level"]==lv and x["unique_id"] not in old_ids
               and norm(x["problem"]) not in old_text and len(x["problem"])<=1050 and "[asy]" not in x["problem"]
               and not re.search(r"\\begin\{asy\}|\\includegraphics",x["problem"])
               and canonical_math_answer(x["answer"])]
        # Favor a nontrivial algebra stratum, with separate random problems for broad coverage.
        algebra=[x for x in items if x["subject"] in ("Algebra","Intermediate Algebra")]
        chosen=rng.sample(algebra,4)
        other=rng.sample([x for x in items if x not in chosen],4)
        for i,x in enumerate(chosen+other):
            add(x["unique_id"],x["problem"],canonical_math_answer(x["answer"]),f"math{lv}","dev" if i in (0,4) else "test")
    path=Path("data/public/aime25.parquet")
    if digest(path)!=AIME_HASH:
        raise ValueError("Missing pinned AIME data. Use the Stage 3 replay input builder.")
    candidates=[]
    for x in pq.read_table(path).to_pylist():
        uid=f"aime25-{x['problem_idx']:02}"
        if uid in stage3_test or re.search(r"\\begin\{asy\}|\[asy\]|\\includegraphics",x["problem"]):
            continue
        # Unlike unused MATH, the prior data builder listed all AIME questions.
        # Only the Stage 3 contest subset was sent to Qwen.
        old_text.discard(norm(x["problem"]))
        candidates.append((uid,x["problem"],x["answer"]))
    if len(candidates)<8:
        raise ValueError("Not enough new text-only AIME items")
    for uid,q,answer in rng.sample(candidates,8):
        add(uid,q,answer,"aime","test")
    rng.shuffle(splits["test"])
    for group in ("math4","math5","aime"):
        splits["audit"].extend([u for u in splits["test"] if keys[u]["group"]==group][:2])
    for i in range(2):
        q,ans=shipping(44000+i,12,17,5)
        add(f"ship-long-{i}",q,ans,"long-scheduling","stress")
    DATA.mkdir(exist_ok=True,parents=True)
    for name,obj in {"public":records,"key":keys,"splits":splits}.items():
        atomic_json(DATA/f"{name}.json",obj)
    print({k:len(v) for k,v in splits.items()})


if __name__=="__main__":
    build()
