"""Leave-group-out diagnosis of confidence estimates on archived development draws."""
from collections import defaultdict
from pathlib import Path

from panu.benchmark import atomic_json,read_json
from panu.tasks import read_jsonl
from stage3.analyze import reliability
from stage3.data import ROOT
from stage3.router import calibration,feature,probability,relation,stratum


def evaluate():
    public=read_json(Path("data/stage2/s2a_public.json"))
    by_item=defaultdict(dict)
    for row in read_jsonl(Path("evidence/stage2a/scored.jsonl")):
        by_item[row["uid"]][row["method"]]=row
    results=[]
    buckets={}
    for uid,methods in by_item.items():
        group=methods["direct256"]["group"]
        holdout=(uid,) if group=="gsm" else tuple(k for k,ms in by_item.items()
                                                  if ms["direct256"]["group"]==group)
        if holdout not in buckets:
            buckets[holdout]=calibration(holdout)
        model=buckets[holdout]
        s=stratum(public[uid])
        candidates={"cot":methods["direct256"],"symbol":methods["dp_nsv"]}
        first=max(candidates,key=lambda k:probability(model,k,s))
        item=candidates[first]
        p=probability(model,first,s,feature(first,item)) if item["answer"] else 0
        rel=relation(candidates["cot"]["answer"],candidates["symbol"]["answer"])
        pick=max(candidates,key=lambda k:probability(model,k,s,rel) if candidates[k]["answer"] else -1)
        other=candidates[pick]
        p_both=probability(model,pick,s,rel) if other["answer"] else 0
        for tau in (.85,.88,.94):
            chosen,conf=(item,p) if item["answer"] and p>=tau else (other,p_both)
            results.append(dict(uid=uid,method=str(tau),group=group,correct=chosen["correct"],confidence=conf,
                                escalated=chosen is other and (not item["answer"] or p<tau)))
    summary={}
    for method in ("0.85","0.88","0.94"):
        rs=[r for r in results if r["method"]==method]
        summary[method]=dict(correct=sum(r["correct"] for r in rs),n=len(rs),
                             escalated=sum(r["escalated"] for r in rs),**reliability(rs,method))
    atomic_json(ROOT/"calibration-development.json",summary)
    return summary


if __name__=="__main__":
    print(evaluate())
