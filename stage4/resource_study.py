"""Learn a state-expansion order on generation seeds, evaluate on new graphs."""
from pathlib import Path
import math
import random
import statistics as stats

from panu.benchmark import atomic_json,read_json
from stage4.data import DATA,ROOT
from stage4.resources import dense,generated,parse_shipping,search

PRICES=(0,1,2,4,8,16)
CAPS=(64,128,512)
DEV=tuple(range(440100,440124))
TEST=tuple(range(440500,440572))


def fit():
    results={}
    champion=PRICES[0]
    hist=[]
    for price in PRICES:
        work=[]
        for seed in DEV:
            job=generated(seed)
            expected=dense(job)
            found=search(job,128,price)
            work.append((found["cost"]==expected,found["visited"]))
        score=sum(x[0] for x in work),-sum(x[1] for x in work)
        results[price]=score
        if score>results[champion]:
            champion=price
        hist.append(dict(price=price,correct=score[0],visits=-score[1],incumbent=champion))
    return dict(price=champion,history=hist)


def interval(diffs):
    rng=random.Random(440)
    n=len(diffs)
    sample=sorted(stats.mean(rng.choices(diffs,k=n)) for _ in range(10000))
    return [sample[250],sample[9749]]


def evaluate(policy):
    rows=[]
    for seed in TEST:
        job=generated(seed)
        expected=dense(job)
        if expected is None:
            raise ValueError("Generated task lacks any feasible schedule")
        for cap in CAPS:
            modes=[("cost",0,True,True,False),("evolved",policy["price"],True,True,False),
                   ("no_dominance",policy["price"],True,False,False),
                   ("no_bound",policy["price"],False,True,False),
                   ("unpruned",0,False,False,False),("dual",policy["price"],True,True,True)]
            for name,weight,bound,dom,dual in modes:
                out=search(job,cap,weight,bound,dom,dual)
                if out["exhaustive"] and out["cost"]!=expected:
                    raise ValueError("Incorrect claimed certificate")
                rows.append(dict(seed=seed,cap=cap,method=name,expected=expected,
                                 correct=out["cost"]==expected,**out))
    summary={}
    for cap in CAPS:
        group={}
        for name in ("cost","evolved","no_dominance","no_bound","unpruned","dual"):
            rs=[r for r in rows if r["cap"]==cap and r["method"]==name]
            group[name]=dict(correct=sum(r["correct"] for r in rs),n=len(rs),
                             mean_visits=stats.mean(r["visited"] for r in rs),
                             certifications=sum(r["exhaustive"] for r in rs),
                             feasible=sum(r["cost"] is not None for r in rs))
        for left,right in (("evolved","cost"),("dual","evolved")):
            pairs=[]
            for seed in TEST:
                a,b=[next(r["correct"] for r in rows if (r["cap"],r["seed"],r["method"])==(cap,seed,k))
                     for k in (left,right)]
                pairs.append(int(a)-int(b))
            w,l=pairs.count(1),pairs.count(-1)
            group[left+"_"+right]=dict(delta=stats.mean(pairs),wins=w,losses=l,bootstrap95=interval(pairs),
                                        exact_p=min(1,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l)))
        summary[str(cap)]=group
    return rows,summary


def large_tasks():
    pub=read_json(DATA/"public.json")
    keys=read_json(DATA/"key.json")
    outcomes={}
    for uid in read_json(DATA/"splits.json")["stress"]:
        job=parse_shipping(pub[uid])
        exact=dense(job)
        found=search(job,512)
        if exact!=int(keys[uid]["answer"]) or found["cost"]!=exact:
            raise ValueError("Long resource answer disagrees")
        outcomes[uid]=found
    return outcomes


if __name__=="__main__":
    policy=fit()
    rows,report=evaluate(policy)
    result=dict(policy=policy,summary=report,long_tasks=large_tasks(),records=rows)
    path=ROOT/"resource-study.json"
    if path.exists():
        if result!=read_json(path):
            raise ValueError("Resource search replay changed")
    else:
        atomic_json(path,result)
    print(policy)
    print(report)
    print(result["long_tasks"])
