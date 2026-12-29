"""Development selection and frozen held-out comparisons at a shared 2048 ceiling."""
import argparse
from datetime import datetime,timezone
from pathlib import Path

from panu.benchmark import read_json,atomic_json
from panu.tasks import digest
from stage2.cm_nsv import majority_vote
from stage3.client import Client,ask
from stage4.baseline import seed
from stage4.data import ROOT,DATA
from stage4.graph import CARDS,Graph,TOKEN_CAP

ORDER=tuple(CARDS)


def result(draws,route="direct"):
    return dict(answer=majority_vote([r["answer"] for r in draws]),draws=draws,route=route,trace=[])


def lock(scope,write=False):
    files=["docs/STAGE4_PROTOCOL.md","docs/STAGE4_SEARCH.md","stage4/graph.py","stage4/experiment.py",
           "stage4/baseline.py","stage4/data.py","stage3/client.py","stage3/gpu.py","semantics/solver.py",
           "stage2/sandbox.py"]+[(DATA/f"{name}.json").as_posix() for name in ("public","key","splits")]
    if scope=="test":
        files+=["evidence/stage4/dev-freeze.json","evidence/stage4/strategy.json","evidence/stage4/dev.jsonl"]
    state={p:digest(Path(p)) for p in files}
    path=ROOT/f"{scope}-freeze.json"
    if write:
        if path.exists():
            raise FileExistsError(path)
        atomic_json(path,dict(utc=datetime.now(timezone.utc).isoformat(),hashes=state))
    elif read_json(path)["hashes"]!=state:
        raise ValueError(f"{scope} plan changed")


def direct_arms(client,uid,q):
    msg=ask(q)
    per_draw=TOKEN_CAP//3
    draws=[client.draw(uid,f"direct-short{i}",msg,per_draw,seed(uid,i)) for i in range(3)]
    short=draws[0]
    full=short if short["finish"]=="stop" and short["generated"]<per_draw else client.draw(
        uid,"direct2048",msg,TOKEN_CAP,seed(uid))
    return dict(direct2048=result([full]),sc3=result(draws,"vote"))


def run(split,offline=False):
    lock("dev" if split=="dev" else "test")
    client=Client(ROOT/f"{split}.jsonl",context=8192,offline=offline)
    data=read_json(DATA/"public.json")
    splits=read_json(DATA/"splits.json")
    ids=splits[split]
    outcomes={}
    for i,uid in enumerate(ids):
        q=data[uid]
        if split=="dev":
            rs={card:Graph(client,uid,q,card).solve() for card in ORDER}
        else:
            frozen=read_json(ROOT/"strategy.json")["selected"]
            config=[
                ("graph",frozen,True,True),
                ("flat",frozen,False,True),
                ("zero_memory","generic",True,True),
            ]
            if uid in splits["audit"]:
                config.append(("full_context",frozen,True,False))
            rs={}
            # Pair on seed and condition. Alternate whether search or baselines go first.
            if i%2==0:
                rs.update(direct_arms(client,uid,q))
            for method,card,recursive,compressed in config:
                same=next((r for name,r in rs.items()
                           if name!="full_context" and method=="zero_memory" and frozen=="generic" and name=="graph"),None)
                rs[method]=same if same is not None else Graph(client,uid,q,card,recursive,compressed).solve()
            if i%2!=0:
                rs.update(direct_arms(client,uid,q))
        outcomes[uid]=rs
        if not offline:
            print(split,i+1,len(ids),uid,{k:(r["route"],sum(d["generated"] for d in r["draws"])) for k,r in rs.items()},flush=True)
    if client.used!=set(client.rows):
        raise ValueError("Unreplayed model draw")
    return outcomes


def select(offline=False):
    outcomes=run("dev",offline=True)
    keys=read_json(DATA/"key.json")
    records={}
    champion=ORDER[0]
    history=[]
    for card in ORDER:
        n=sum(r[card]["answer"]==keys[uid]["answer"] for uid,r in outcomes.items())
        tokens=sum(d["generated"] for r in outcomes.values() for d in r[card]["draws"])
        joins=sum(r[card]["route"]=="joined" for r in outcomes.values())
        records[card]=dict(correct=n,tokens=tokens,joins=joins)
        if (n,-tokens)>(records[champion]["correct"],-records[champion]["tokens"]):
            champion=card
        history.append(dict(candidate=card,incumbent=champion))
    policy=dict(selected=champion,history=history,records=records)
    path=ROOT/"strategy.json"
    if offline:
        if policy!=read_json(path):
            raise ValueError("Different policy selected")
    elif path.exists():
        raise FileExistsError(path)
    else:
        atomic_json(path,policy)
    print(policy)
    return policy


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["dev","test","freeze-dev","freeze-test","select"])
    args=p.parse_args()
    if args.mode.startswith("freeze-"):
        lock(args.mode.split("-")[1],write=True)
    elif args.mode=="select":
        select()
    else:
        run(args.mode)
