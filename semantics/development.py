"""Development-only demonstrations and retrospective warning analysis."""
from collections import Counter
from pathlib import Path

from panu.tasks import load,read_jsonl
from panu.benchmark import atomic_json
from .data import OUT,Task
from .run import Ledger
from .translator import translate,assess


def evaluate(root=OUT,offline=False):
    old=load(Path("data/gsm-sample.jsonl"))
    index={t.problem.id:t for t in old}
    counts=Counter()
    for r in read_jsonl(Path("evidence/rtx/transfer/rows.jsonl")):
        if r["method"]!="calculator":
            continue
        q=index[r["id"]].problem.question
        issue=assess("?"+r["candidate"].split("=")[0],q)["issues"]
        category="invalid" if not r["answer"] else "flagged" if issue else "clean"
        counts[category+("_correct" if r["correct"] else "_wrong")]+=1
    print("Historical equation checks",dict(counts))
    ledger=Ledger(root/"dev.jsonl",offline)
    for item in old[:12]:
        problem=item.problem
        task=Task("old-"+problem.id,problem.question.removesuffix("Return a single number.").strip())
        rows=dict(translate(task,73,ledger))
        for method in ("program","adaptive"):
            counts["pilot_"+method]+=int(item.gold==rows[method]["answer"])
        print(task.uid,rows["program"]["source"][:130],rows["adaptive"]["error"][:60],flush=True)
    counts["pilot_calls"]=len(ledger.rows)
    if not offline:
        atomic_json(root/"development.json",counts)
    return dict(counts)


if __name__=="__main__":
    print(evaluate())
