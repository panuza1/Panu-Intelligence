"""Development-driven graph protocol with worked syntax and checked normalization."""
from datetime import datetime,timezone
from pathlib import Path
import re
import sys

from panu.benchmark import atomic_json,read_json
from panu.tasks import digest
from stage3.client import Client
from stage4.data import ROOT,DATA
from stage4.experiment import direct_arms
from stage4.graph import Graph,CARDS,parse_plan

EXAMPLES="""Use this format. A worked example is a count of pairs with an even sum.
A: How many ordered pairs are possible before the parity restriction?
B: How many ordered pairs have an odd sum?
JOIN: a-b
Another example asks for a reduced denominator once a numerator and candidate fraction are known.
A: What is the numerator of the candidate fraction?
B[a]: Using the given value of A, what is the product of the denominator and numerator?
JOIN: b/a
In JOIN use only a and b where their answers belong. Never insert their computed values.
"""


def normalize_plan(text):
    """Normalize a narrow set of display conventions without guessing a formula."""
    s=text.replace("\x60","").strip()
    s=re.sub(r"(?m)^[ \t*#>-]+","",s)
    s=re.sub(r"(?im)^B\s*\[a\]\s*:", "B[a]:",s)
    s=re.sub(r"(?im)^JOIN\s*:", "JOIN:",s)
    s=re.sub(r"(?im)^A\s*:", "A:",s)
    s=re.sub(r"(?im)^B\s*:", "B:",s)
    lines=[l.strip() for l in s.splitlines() if l.strip().startswith(("A:","B:","B[a]:","JOIN:"))]
    if len(lines)!=3 or not lines[-1].startswith("JOIN:"):
        return s
    body=lines[-1][5:].strip().strip("$").replace(r"\cdot","*").replace(r"\times","*")
    body=re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}",r"(\1)/(\2)",body)
    body=body.replace("{","(").replace("}",")")
    if body.count("=")==1:
        left,right=body.split("=",1)
        if re.fullmatch(r"\s*-?\d+(?:/\d+)?\s*",right):
            body=left
    return "\n".join(lines[:2]+["JOIN: "+body.strip()])


class RefinedGraph(Graph):
    def draw(self,target,operation,message,desired,ceiling=None):
        if operation!="split":
            return super().draw(target,operation,message,desired,ceiling)
        msg=message.removesuffix("/no_think")+EXAMPLES+"\n/no_think"
        row=super().draw(target,operation,msg,desired,ceiling)
        if row is None:
            return None
        plan=normalize_plan(row["visible"])
        if parse_plan(plan) is None and self.recursive and self.limit-self.spent>=160:
            retry=(msg.removesuffix("/no_think")+
                   "\nThe first attempt did not specify two smaller numeric questions and a valid JOIN using a and b. "
                   "Try a different mathematical approach. Keep the A, B, JOIN lines and use plain ASCII. /no_think")
            alternative=super().draw(target,"split-retry",retry,160,ceiling)
            if alternative:
                row=alternative
                plan=normalize_plan(row["visible"])
        return {**row,"visible":plan}


def lock(phase,save=False):
    paths=["docs/STAGE4_REFINEMENT.md","stage4/graph.py","stage4/refined.py","stage4/experiment.py",
           "stage4/baseline.py","stage4/data.py","stage3/client.py","semantics/solver.py",
           "docs/STAGE4_SEARCH.md","evidence/stage4/dev-freeze.json","evidence/stage4/dev.jsonl"]
    paths += [(DATA/f"{v}.json").as_posix() for v in ("public","key","splits")]
    if phase=="test":
        paths+=["evidence/stage4/refined-dev-freeze.json","evidence/stage4/refined-dev.jsonl",
                "evidence/stage4/refined-strategy.json"]
    f=ROOT/f"refined-{phase}-freeze.json"
    state={p:digest(Path(p)) for p in paths}
    if save:
        if f.exists():
            raise FileExistsError(f)
        atomic_json(f,dict(utc=datetime.now(timezone.utc).isoformat(),hashes=state))
    elif read_json(f)["hashes"]!=state:
        raise ValueError("Refined graph protocol mismatch")


def run(phase,offline=False):
    lock(phase)
    pub=read_json(DATA/"public.json")
    plan=read_json(DATA/"splits.json")
    ids=plan[phase]
    ledger=Client(ROOT/("refined-dev.jsonl" if phase=="dev" else "test.jsonl"),context=8192,offline=offline)
    combined={}
    for idx,uid in enumerate(ids):
        q=pub[uid]
        if phase=="dev":
            combos=[(name,name,True,True) for name in ("generic","invariants")]
        else:
            chosen=read_json(ROOT/"refined-strategy.json")["selected"]
            combos=[("graph",chosen,True,True),("flat",chosen,False,True)]
            if uid in plan["audit"]:
                combos+=[("zero_memory","generic",True,True),("full_context",chosen,True,False)]
        rows=direct_arms(ledger,uid,q) if phase=="test" and idx%2==0 else {}
        for mode,card,recursive,compressed in combos:
            if mode=="zero_memory" and chosen=="generic":
                rows[mode]=rows["graph"]
            else:
                rows[mode]=RefinedGraph(ledger,uid,q,card,recursive,compressed).solve()
        if phase=="test" and idx%2!=0:
            rows.update(direct_arms(ledger,uid,q))
        combined[uid]=rows
        if not offline:
            print("refined",phase,idx+1,len(ids),uid,
                  {k:(r["route"],sum(d["generated"] for d in r["draws"])) for k,r in rows.items()},flush=True)
    if ledger.used!=set(ledger.rows):
        raise ValueError("Unreplayed refined graph request")
    return combined


def select(save=False):
    outcomes=run("dev",offline=True)
    keys=read_json(DATA/"key.json")
    metrics={}
    for mode in ("generic","invariants"):
        rows=[(uid,r[mode]) for uid,r in outcomes.items()]
        metrics[mode]=dict(correct=sum(r["answer"]==keys[uid]["answer"] for uid,r in rows),
                           joins=sum(r["route"]=="joined" for uid,r in rows),
                           output=sum(d["generated"] for uid,r in rows for d in r["draws"]))
    winner=max(metrics,key=lambda k:(metrics[k]["correct"],-metrics[k]["output"]))
    result=dict(selected=winner,development=metrics)
    path=ROOT/"refined-strategy.json"
    if save:
        if path.exists():
            raise FileExistsError(path)
        atomic_json(path,result)
    elif read_json(path)!=result:
        raise ValueError("Different refined strategy selected")
    print(result)
    return result


if __name__=="__main__":
    phase=sys.argv[1]
    if phase.startswith("freeze-"):
        lock(phase.split("-")[1],True)
    elif phase=="select":
        select(True)
    else:
        run(phase)
