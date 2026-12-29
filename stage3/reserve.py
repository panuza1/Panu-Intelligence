"""Exploratory matched-output-limit native run with a reserved answer window."""
import os
from pathlib import Path
import sys

from panu.benchmark import atomic_json,read_json
from stage3.client import Client,ask
from stage3.data import ROOT,DATA
from stage3.analyze import hardware,make_row,section
from stage3.native import run as replay_native

THINK=768
ENV="LLAMA_ARG_THINK_BUDGET"


def replay(save=False):
    public=read_json(DATA/"public.json")
    gold=read_json(DATA/"key.json")
    ledger=Client(ROOT/"reserve.jsonl",offline=True)
    rows=[]
    for draw in replay_native(offline=True):
        if draw["tag"]=="native1024":
            uid=draw["uid"]
            bounded=ledger.draw(uid,"reserve1024",ask(public[uid],True),1024,native=True)
            for candidate in (draw,bounded):
                rows.append(make_row(uid,candidate["tag"],dict(answer=candidate["answer"],draws=[candidate]),gold[uid],public[uid]))
    if ledger.used!=set(ledger.rows):
        raise ValueError("Unexpected reserved-budget record")
    result=dict(thinking_budget=THINK,
                comparison=section(rows,[("reserve1024","native1024")]),
                hardware=hardware(ROOT/"reserve-gpu",ledger.path,native_mode=True))
    path=ROOT/"reserve-analysis.json"
    if save and not path.exists():
        atomic_json(path,result)
    elif read_json(path)!=result:
        raise ValueError("Replay differs")
    print(result["comparison"])


def run():
    if os.environ.get(ENV)!=str(THINK):
        raise ValueError(f"Set {ENV}={THINK} for the child and server")
    public=read_json(DATA/"public.json")
    ledger=Client(ROOT/"reserve.jsonl")
    for uid in read_json(DATA/"native.json"):
        r=ledger.draw(uid,"reserve1024",ask(public[uid],True),1024,native=True)
        print(uid,r["generated"],r["finish"],flush=True)


if __name__=="__main__":
    if "replay" in sys.argv:
        replay("--save" in sys.argv)
    else:
        run()
