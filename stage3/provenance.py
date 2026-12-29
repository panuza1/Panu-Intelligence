"""Keep an already-computed symbolic witness when the chosen answer agrees."""
from collections import defaultdict

from panu.benchmark import atomic_json,read_json
from semantics.solver import execute
from stage3.data import DATA,ROOT
from stage3.router import run


def keep_representation(decision,symbolic):
    """Never source a witness from a draw that the runtime policy skipped."""
    if decision["source"] or not decision["answer"] or decision["answer"]!=symbolic["answer"]:
        return decision
    recorded={r["id"] for r in decision["draws"]}
    if not all(r["id"] in recorded for r in symbolic["draws"]):
        return decision
    return {**decision,"source":symbolic["source"]}


def check():
    public=read_json(DATA/"public.json")
    labels=read_json(DATA/"key.json")
    counted=defaultdict(lambda:dict(robust_before=0,robust_after=0,preserved=0))
    for uid,methods in run(offline=True).items():
        label=labels[uid]
        if not label["probe"]:
            continue
        sym=methods["symbol"]
        q=public[uid]
        for name in ("adaptive","always_both","focused","static"):
            record=methods[name]
            after=keep_representation(record,sym)
            def robust(row):
                return (row["answer"]==label["answer"] and bool(row["source"])
                        and all(execute(row["source"],q,v["values"])["answer"]==v["answer"] for v in label["probe"]))
            values=counted[name]
            values["robust_before"]+=int(robust(record))
            values["robust_after"]+=int(robust(after))
            values["preserved"]+=int(record["source"]!=after["source"])
    text=dict(n=24,extra_draws=0,answer_changes=0,methods=dict(counted))
    atomic_json(ROOT/"provenance-analysis.json",text)
    return text


if __name__=="__main__":
    print(check())
