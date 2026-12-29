"""Compare both reasoning modes at 3072 tokens on the prespecified six-item audit."""
import sys
from panu.benchmark import atomic_json,read_json
from panu.tasks import read_jsonl
from stage3.analyze import hardware,make_row,section
from stage3.client import Client,ask
from stage3.contest import seed
from stage3.data import DATA,ROOT


def run(offline=False):
    ids=read_json(DATA/"native.json")
    questions=read_json(DATA/"public.json")
    direct={r["uid"]:r for r in read_jsonl(ROOT/"contest.jsonl") if r["tag"]=="direct1024"}
    ledger=Client(ROOT/"long-direct.jsonl",offline=offline)
    selected={}
    for uid in ids:
        previous=direct[uid]
        selected[uid]=previous if previous["finish"]=="stop" and previous["generated"]<1024 else ledger.draw(
            uid,"direct3072",ask(questions[uid]),3072,seed(uid))
        if not offline:
            print(uid,selected[uid]["generated"],selected[uid]["tag"],flush=True)
    if ledger.used!=set(ledger.rows):
        raise ValueError("Orphan longer direct row")
    return selected


def score():
    selected=run(offline=True)
    questions=read_json(DATA/"public.json")
    labels=read_json(DATA/"key.json")
    native={r["uid"]:r for r in read_jsonl(ROOT/"native.jsonl") if r["tag"]=="native3072"}
    rows=[]
    for uid,draw in selected.items():
        for method,candidate in (("direct3072",draw),("native3072",native[uid])):
            entry=make_row(uid,"native3072",dict(answer=candidate["answer"],draws=[candidate]),labels[uid],questions[uid])
            rows.append({**entry,"method":method})
    report=section(rows,[("direct3072","native3072")])
    report["reused"]=sum(r["tag"]=="direct1024" for r in selected.values())
    report["hardware"]=hardware(ROOT/"long-direct-gpu",ROOT/"long-direct.jsonl")
    path=ROOT/"long-direct-analysis.json"
    if path.exists():
        if read_json(path)!=report:
            raise ValueError("Changed paired audit")
    else:
        atomic_json(path,report)
    print(report)


if __name__=="__main__":
    if "replay" in sys.argv:
        score()
    else:
        run()
