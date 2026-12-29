"""Confirm that the online router makes only the calls charged by the simulation."""
from panu.benchmark import read_json
from stage3.client import Client
from stage3.data import DATA,ROOT
from stage3.router import calibration,run
from stage3.solve import solve


def check():
    saved=run(offline=True)
    questions=read_json(DATA/"public.json")
    probabilities=calibration()
    source=Client(ROOT/"router.jsonl",offline=True)
    calls=0
    decisions=0
    for uid,arms in saved.items():
        for method,threshold,focus in (("gate85",.85,False),("adaptive",.88,False),
                                      ("gate94",.94,False),("focused",.88,True)):
            source.used.clear()
            actual=solve(source,uid,questions[uid],probabilities,threshold,focus)
            if actual!=arms[method] or source.used!={d["id"] for d in arms[method]["draws"]}:
                raise ValueError(f"Router diverged on {uid} {method}")
            calls+=len(source.used)
            decisions+=1
    return dict(decisions=decisions,charged_calls=calls)


if __name__=="__main__":
    print(check())
