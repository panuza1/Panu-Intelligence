"""Allocate an equal pool of actual state visits across unseen scheduling problems."""
from collections import Counter
import math
import statistics as stats

from panu.benchmark import atomic_json,read_json
from stage4.data import ROOT
from stage4.resource_study import interval
from stage4.resources import Search,dense,generated,INF

TEST=tuple(range(440700,440772))
CHUNK=16


def outstanding(m):
    if m.best==INF:
        return (0,m.visited)
    live=[m.lower_bound(depth,station,cost,used) for depth,station,cost,used,_ in m.stack
          if used+m.minimum[depth][station]<=m.job.capacity]
    candidates=[bound for bound in live if bound<m.best]
    # Prefer frontiers where few surviving states obstruct certification.
    return (len(candidates)+1,-(m.best-min(candidates,default=m.best)),m.visited)


def batch(jobs,price,policy,total):
    states=[Search(j,price,dual=True) for j in jobs]
    for state in states:
        state.step(48)
    left=total-sum(w.visited for w in states)
    if left<0:
        raise ValueError("Insufficient global budget")
    while left:
        active=[m for m in states if m.stack]
        if not active:
            break
        use=min(active,key=outstanding if policy=="frontier" else lambda m:m.visited)
        before=use.visited
        use.step(min(CHUNK,left))
        left-=use.visited-before
    return [state.result() for state in states]


def main():
    jobs=[generated(s) for s in TEST]
    key=[dense(j) for j in jobs]
    price=read_json(ROOT/"resource-study.json")["policy"]["price"]
    fixed=[]
    for j in jobs:
        s=Search(j,price,dual=True)
        s.step(128)
        fixed.append(s.result())
    actual=sum(r["visited"] for r in fixed)
    methods=dict(fixed=fixed,round_robin=batch(jobs,price,"round",actual),
                 frontier=batch(jobs,price,"frontier",actual))
    metrics={}
    for name,rs in methods.items():
        diff=[int(r["cost"]==ans)-int(b["cost"]==ans) for r,b,ans in zip(rs,fixed,key,strict=True)]
        wins,losses=diff.count(1),diff.count(-1)
        for r,ans in zip(rs,key,strict=True):
            if r["exhaustive"] and r["cost"]!=ans:
                raise ValueError("Resumed search certificate incorrect")
        visits=sum(r["visited"] for r in rs)
        if visits>actual:
            raise ValueError("Aggregate work bound exceeded")
        metrics[name]=dict(correct=sum(r["cost"]==a for r,a in zip(rs,key,strict=True)),
                           p95=sorted(r["visited"] for r in rs)[int(.95*len(rs))-1],
                           certified=sum(r["exhaustive"] for r in rs),visits=visits,wins=wins,losses=losses,
                           delta=stats.mean(diff),bootstrap95=interval(diff),
                           p=min(1,2*sum(math.comb(wins+losses,k) for k in range(min(wins,losses)+1))/2**(wins+losses)))
    result=dict(seeds=TEST,targets=key,resource_price=price,aggregate_visit_budget=actual,metrics=metrics,records=methods)
    path=ROOT/"allocation.json"
    # JSON represents seeds as a list.
    result["seeds"]=list(TEST)
    if path.exists():
        if read_json(path)!=result:
            raise ValueError("Allocation replay changed")
    else:
        atomic_json(path,result)
    print(metrics)


if __name__=="__main__":
    main()
