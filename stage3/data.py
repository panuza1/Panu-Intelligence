"""Stage 3 datasets, with holdout distinct by normalized question and public identifier."""
from pathlib import Path
import random
import re
from urllib.request import urlopen

from panu.benchmark import atomic_json,read_json
from panu.tasks import digest,number
from semantics.data import source,fresh,quantities
from stage2.sandbox import canonical_math_answer

ROOT=Path("evidence/stage3")
DATA=Path("data/stage3")
AIME="https://huggingface.co/datasets/MathArena/aime_2025/resolve/c94da77eb22bbd6439e62a323bec18493a421302/data/train-00000-of-00001.parquet"
AIME_HASH="9f9066ff48ad2e31f9bf1b1ac6d5e80693195f987985f2859f89dd25ffa51c2d"


def norm(question):
    return " ".join(question.split()).casefold()


def build():
    import pyarrow.parquet as pq
    r=random.Random(329081)
    gsm=source("gsm8k.jsonl")
    math=source("math500.jsonl")
    old_ids=set(read_json(Path("evidence/rtx/transfer/freeze.json"))["plan"]["ids"])
    seen={norm(gsm[int(k.split("-")[1])]["question"]) for k in old_ids}
    for file in ["data/semantic/public.json",*["data/stage2/"+p+"_public.json" for p in ("s2a","s2b_dev","s2b_test")]]:
        old=read_json(Path(file))
        old_ids.update(old)
        seen.update(map(norm,old.values()))
    data={}
    keys={}
    def add(uid,question,answer,group,probe=()):
        if uid in old_ids or norm(question) in seen:
            raise ValueError(f"Leakage: {uid}")
        seen.add(norm(question))
        old_ids.add(uid)
        data[uid]=question
        keys[uid]=dict(answer=answer,group=group,probe=list(probe))
    eligible=[i for i,x in enumerate(gsm) if norm(x["question"]) not in seen]
    for i in r.sample(eligible,48):
        row=gsm[i]
        add(f"gsm-{i:06}",row["question"].strip(),str(number(row["answer"].rsplit("####",1)[1])),"gsm")
    for family in range(6):
        for j in range(4):
            cases=[]
            while len(cases)<4:
                q,y=fresh(family,r)
                vals=quantities(q)
                if norm(q) in seen or len(vals)!=len(set(vals)) or y in [k[2] for k in cases]:
                    continue
                cases.append((q,vals,y))
            q,_,y=cases[0]
            add(f"fresh3-{family}-{j}",q,str(y),f"fresh{family}",[dict(values=v,answer=str(a)) for _,v,a in cases[1:]])
    for level in (4,5):
        pool=[x for x in math if x["level"]==level and x["unique_id"] not in old_ids and norm(x["problem"]) not in seen
              and len(x["problem"])<850 and "[asy]" not in x["problem"] and canonical_math_answer(x["answer"])]
        for item in r.sample(pool,10):
            add(item["unique_id"],item["problem"],canonical_math_answer(item["answer"]),f"math{level}")
    path=Path("data/public/aime25.parquet")
    if not path.exists():
        with urlopen(AIME,timeout=60) as response:
            path.write_bytes(response.read())
    if digest(path)!=AIME_HASH:
        raise ValueError("AIME digest mismatch")
    exam=pq.read_table(path).to_pylist()
    if sorted(x["problem_idx"] for x in exam)!=list(range(1,31)):
        raise ValueError("Incomplete AIME")
    for x in exam:
        # MathArena marks figures in Asymptote. Use the text-only slice selected below.
        if re.search(r"\\begin\{asy\}|\[asy\]|\\includegraphics",x["problem"]):
            continue
        add(f"aime25-{x['problem_idx']:02}",x["problem"],str(x["answer"]),"aime")
    ids=list(data)
    r.shuffle(ids)
    audit=[]
    contest=[]
    for group,n in (("math4",10),("math5",10),("aime",12)):
        eligible=[u for u in ids if keys[u]["group"]==group]
        chosen=r.sample(eligible,n)
        contest.extend(chosen)
        audit.extend(chosen[:2])
    DATA.mkdir(exist_ok=True,parents=True)
    for name,value in [("public",{u:data[u] for u in ids}),("key",{u:keys[u] for u in ids}),
                       ("contest",contest),("native",audit)]:
        atomic_json(DATA/f"{name}.json",value)
    return dict(total=len(ids),contest=len(contest),native=len(audit),
                files={n:digest(DATA/f"{n}.json") for n in ("public","key","contest","native")})


if __name__=="__main__":
    print(build())
