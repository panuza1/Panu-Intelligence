"""Compile fresh word problems into bounded finite-model programs."""
import argparse
from itertools import product
from pathlib import Path
import random
import re

from panu.benchmark import read_json,atomic_json
from panu.tasks import digest
from stage3.client import Client,ask
from stage4.audit import hardware,scored,summarize
from stage4.baseline import seed
from stage4.data import ROOT,DATA
from stage4.finite import solve

CAP=512
PROMPT="""Translate the problem to a closed finite model. Provide a single line MODEL: followed by the program.
Each integer domain uses VAR name lower upper. Separate statements with semicolons.
State constraints using =, <=, >=, !=, < or >. Arithmetic permits integer literals, +, -, *, and % (positive constant modulus).
End with COUNT to count solutions, MIN expression, MAX expression, or SUM expression. Do not compute the answer yourself.
Example: Choose x and y between 0 and 6. They sum to 7 and their product exceeds 8. Count the pairs.
MODEL: VAR x 0 6; VAR y 0 6; x+y=7; x*y>8; COUNT
"""


def make(family,r):
    weights=[r.randrange(2,13) for _ in range(4)]
    limits=[r.randrange(4,10) for _ in range(4)]
    low,high=r.randint(7,12),r.randint(17,24)
    feasible=list(product(*(range(n+1) for n in limits)))
    scores=lambda row:sum(w*x for w,x in zip(weights,row))
    if family==0:
        threshold=r.randrange(27,61)
        q=(f"Four suppliers may deliver from 0 up to {limits[0]}, {limits[1]}, {limits[2]}, and {limits[3]} crates, respectively. "
           f"Their crates weigh {weights[0]}, {weights[1]}, {weights[2]}, and {weights[3]} kg each. "
           f"Between {low} and {high} crates inclusive must be delivered. Total weight must be at least {threshold} kg. "
           "How many ordered choices of the four delivery quantities meet the rules?")
        ans=sum(low<=sum(row)<=high and scores(row)>=threshold for row in feasible)
    elif family==1:
        k=r.randint(3,6)
        residue=r.randrange(k)
        q=(f"Four switches can be set to integers from zero to {limits[0]}, {limits[1]}, {limits[2]}, and {limits[3]} respectively. "
           f"Multiply those four settings by {weights[0]}, {weights[1]}, {weights[2]}, and {weights[3]} respectively, then add. "
           f"Count the ordered settings where this sum has remainder {residue} modulo {k}, "
           f"the unweighted sum is at least {low}, and the first and third settings differ.")
        ans=sum(scores(row)%k==residue and sum(row)>=low and row[0]!=row[2] for row in feasible)
    else:
        prices=[r.randrange(2,11) for _ in range(4)]
        witness=tuple(r.randrange(1,v+1) for v in limits)
        n=sum(witness)
        requirement=scores(witness)
        q=(f"A lab must buy exactly {n} batches, split among vendors A, B, C and D. Their supply limits are {limits}. "
           f"One batch from each vendor contributes, respectively, {weights} usable samples and costs {prices} credits. "
           f"Purchase at least {requirement} usable samples in total. What is the minimum possible total cost?")
        ans=min(sum(p*x for p,x in zip(prices,row)) for row in feasible if sum(row)==n and scores(row)>=requirement)
    return q,str(ans)


def prepare():
    rng=random.Random(443811)
    public,keys={},{}
    for family in range(3):
        for i in range(4):
            q,a=make(family,rng)
            uid=f"finite-{family}-{i}"
            public[uid]=q
            keys[uid]=dict(answer=a,group=f"finite{family}")
    ids=list(public)
    rng.shuffle(ids)
    for name,value in (("finite-public",{uid:public[uid] for uid in ids}),("finite-key",keys)):
        atomic_json(DATA/f"{name}.json",value)
    files=["docs/STAGE4_FINITE.md","stage4/finite.py","stage4/finite_study.py","stage3/client.py",
           "data/stage4/finite-public.json","data/stage4/finite-key.json"]
    path=ROOT/"finite-freeze.json"
    state={f:digest(Path(f)) for f in files}
    if path.exists():
        if read_json(path)!=state:
            raise ValueError("Changed finite-model protocol")
    else:
        atomic_json(path,state)


def model_line(output):
    lines=re.findall(r"(?im)^[ \t*#`]*MODEL\*{0,2}\s*:\*{0,2}[ \t]*(.+)$",output)
    return lines[-1].strip().strip("*` ") if lines else ""


def run(offline=False):
    if any(digest(Path(p))!=h for p,h in read_json(ROOT/"finite-freeze.json").items()):
        raise ValueError("Finite study freeze mismatch")
    data=read_json(DATA/"finite-public.json")
    client=Client(ROOT/"finite.jsonl",context=8192,offline=offline)
    responses={}
    for uid,q in data.items():
        message=[dict(role="user",content=PROMPT+"\n"+q+"\n/no_think")]
        direct=client.draw(uid,"finite-direct",ask(q),CAP,seed(uid))
        translated=client.draw(uid,"step-finite",message,CAP,seed(uid))
        responses[uid]=(direct,translated)
        if not offline:
            print(uid,direct["generated"],translated["generated"],flush=True)
    if client.used!=set(client.rows):
        raise ValueError("Orphan finite response")
    return responses


def score():
    keys=read_json(DATA/"finite-key.json")
    rows,checks=[],[]
    for uid,(direct,trans) in run(offline=True).items():
        k=keys[uid]
        program=model_line(trans["visible"])
        fast=solve(program)
        slow=solve(program,prune=False)
        if not slow["error"] and slow["answer"]!=fast["answer"]:
            raise ValueError("Pruning incorrectly discarded an assignment")
        checks.append(dict(uid=uid,program=program,pruned=fast,exhaustive=slow))
        rows.extend([scored(uid,k,"direct2048",dict(answer=direct["answer"],draws=[direct])),
                     scored(uid,k,"graph",dict(answer=fast["answer"],draws=[trans]))])
    result=dict(metrics=summarize(rows),records=checks,hardware=hardware(ROOT/"finite-gpu",ROOT/"finite.jsonl"))
    # Translate generic summary names into the actual fixed 512-token experimental arms.
    result["metrics"]["methods"]["direct512"]=result["metrics"]["methods"].pop("direct2048")
    result["metrics"]["methods"]["finite512"]=result["metrics"]["methods"].pop("graph")
    result["metrics"]["contrasts"]["finite512-direct512"]=result["metrics"]["contrasts"].pop("graph-direct2048")
    path=ROOT/"finite-analysis.json"
    if path.exists():
        if read_json(path)!=result:
            raise ValueError("Finite-model replay mismatch")
    else:
        atomic_json(path,result)
    print(result["metrics"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["prepare","run","score"])
    args=p.parse_args()
    {"prepare":prepare,"run":run,"score":score}[args.phase]()
