"""Build public inputs separately from the evaluator, including private parameter changes."""
from pathlib import Path
from dataclasses import dataclass
import json
import random
import re
from urllib.request import urlopen

from panu.tasks import digest, number, read_jsonl
from panu.benchmark import read_json

DATA=Path("data/semantic")
OUT=Path("evidence/semantic")
GSM="https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl"
MATH="https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"
INPUTS={
    "gsm8k.jsonl":(GSM,"3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"),
    "math500.jsonl":(MATH,"35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132")}
OLD=Path("evidence/rtx/transfer/freeze.json")


@dataclass(frozen=True)
class Task:
    uid:str
    question:str


def source(name):
    url,sha=INPUTS[name]
    file=Path("data/public")/name
    file.parent.mkdir(exist_ok=True,parents=True)
    if not file.exists():
        with urlopen(url,timeout=90) as r:
            content=r.read()
        file.write_bytes(content)
    if digest(file)!=sha:
        raise ValueError(f"Changed source {name}")
    return read_jsonl(file)


def fresh(f,r):
    """Draw valid parameters. Answers come from construction or integer search."""
    n=r.randint
    if f==0:
        x,y=n(15,60),n(12,55)
        low,high=n(3,8),n(10,14)
        return (f"A stall sold {x+y} passes. Each blue pass cost {low} dollars and each red pass cost {high} dollars. "
                f"Together they brought in {low*x+high*y} dollars. How many red passes were sold?",y)
    if f==1:
        ratio,move,b=n(2,5),n(6,14),n(22,55)
        return (f"There were {b*(ratio+1)} bolts split between jars A and B. After {move} bolts were moved from A to B, "
                f"A held {ratio} times as many as B. How many bolts were in A before the move?",b*ratio+move)
    if f==2:
        fee,price,cash,save=n(13,29),n(3,11),n(190,465),n(34,55)
        out=max(i for i in range(cash+1) if fee+price*i+save<=cash)
        return (f"Rin has {cash} credits. Entering a fair costs {fee} credits and each ride costs {price}. "
                f"She must keep at least {save} credits for the bus. What is the maximum number of rides she can afford?",out)
    if f==3:
        classes,per,stock,box=n(3,9),n(19,36),n(40,55),n(10,17)
        out=next(i for i in range(200) if stock+box*i>=classes*per)
        return (f"A camp needs {per} badges per team for {classes} teams. It has {stock} badges and can buy only "
                f"sealed packs of {box}. What is the minimum number of packs it needs to buy?",out)
    if f==4:
        low,high=n(5,14),n(55,80)
        scale=n(3,7)
        final=n(23,42)
        liters=(high-low)*scale
        return (f"Combine a {low}% salt solution and a {high}% salt solution to obtain {liters} liters at {final}% salt. "
                f"Volumes add. How many liters of the stronger solution are needed?",(final-low)*scale)
    if f==5:
        forward,reverse,move,b=n(2,4),n(5,9),n(11,25),n(30,67)
        return (f"A courier travels east for {forward} hours at a fixed speed, then west for {reverse} hours at a speed "
                f"{move} km/h slower. The total distance covered is {b*reverse+(b+move)*forward} km. "
                "What is the eastbound speed in km/h?",b+move)
    raise ValueError(f)


def quantities(q):
    return tuple(int(v) for v in re.findall(r"\d+",q))


def build():
    gsm=source("gsm8k.jsonl")
    math=source("math500.jsonl")
    ids=set(read_json(OLD)["plan"]["ids"])
    if (len(gsm),len(math),len(ids))!=(1319,500,200):
        raise ValueError("Wrong input size")
    previous={r["question"].strip() for i,r in enumerate(gsm) if f"gsm-{i:06d}" in ids}
    eligible=[i for i,r in enumerate(gsm) if r["question"].strip() not in previous]
    rng=random.Random(720631)
    groups={}
    keys={}
    tasks=[]
    def add(uid,q,gold,group,probes=None):
        if q in previous or uid in keys or uid in ids or "FINAL:" in q:
            raise ValueError("Overlap or invalid question")
        previous.add(q)
        tasks.append(Task(uid,q))
        groups.setdefault(group,[]).append(uid)
        keys[uid]=dict(answer=str(number(str(gold))),group=group,probes=probes or [])
    for i in rng.sample(eligible,120):
        row=gsm[i]
        add(f"gsm-{i:06d}",row["question"].strip(),row["answer"].split("####")[-1],"gsm")
    for level in (4,5):
        pool=[r for r in math if r["level"]==level and re.fullmatch(r"-?[0-9]+",r["answer"])
              and r["subject"]!="Number Theory" and len(r["problem"])<=600 and "[asy]" not in r["problem"]]
        for row in rng.sample(pool,18):
            add(row["unique_id"],row["problem"],row["answer"],f"math{level}")
    for f in range(6):
        seen=set()
        for i in range(8):
            variants=[]
            while len(variants)<4:
                q,y=fresh(f,rng)
                vals=quantities(q)
                if vals in seen or y in [v[1] for v in variants] or len(vals)!=len(set(vals)):
                    continue
                seen.add(vals)
                variants.append((q,y))
            q,y=variants[0]
            probes=[dict(values=list(quantities(other)),answer=str(y2)) for other,y2 in variants[1:]]
            add(f"fresh-{f*8+i:02}",q,y,f"fresh{f}",probes)
    audit=[]
    for group,items in groups.items():
        audit.extend(rng.sample(items,12 if group=="gsm" else 3 if group.startswith("math") else 1))
    rng.shuffle(tasks)
    DATA.mkdir(exist_ok=True,parents=True)
    for name,obj in [("public", {t.uid:t.question for t in tasks}),("key",keys),("audit",audit)]:
        (DATA/f"{name}.json").write_bytes((json.dumps(obj,ensure_ascii=False,indent=2)+"\n").encode())
    return dict(inputs=INPUTS,old=digest(OLD),seed=720631,groups={k:len(v) for k,v in groups.items()},
                files={n:digest(DATA/f"{n}.json") for n in ("public","key","audit")})


def public():
    return [Task(k,q) for k,q in read_json(DATA/"public.json").items()]


if __name__=="__main__":
    print(build()["files"])
