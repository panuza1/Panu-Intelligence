"""Reuse identical pilot prefixes to test the two expanded tool operations end to end."""
import sys
from pathlib import Path
from unittest.mock import patch

from panu.benchmark import atomic_json,read_json
from panu.tasks import read_jsonl
from stage3 import contest
from stage3.analyze import hardware
from stage3.client import Client
from stage3.data import ROOT
from stage3.extended_math import extended_calculate


def run(offline=False):
    old=read_json(ROOT/"contest-pilot-analysis.json")["rows"]
    qs=read_json(Path("data/stage2/s2b_dev_public.json"))
    raw=read_jsonl(ROOT/"contest-pilot.jsonl")
    client=Client(ROOT/"extension-followup.jsonl",offline=offline)
    seen={r["id"]:r for r in raw}
    new=set(client.rows)
    if new & set(seen):
        raise ValueError("Duplicate physical generation")
    client.rows.update(seen)
    results={}
    for uid,methods in old.items():
        if not any(step["result"].startswith("error:") for step in methods["interactive"]["tools"]):
            continue
        with patch("stage3.contest.calculate",extended_calculate):
            result=contest.interleave(client,uid,qs[uid])
        results[uid]=result
        if not offline:
            print(uid,len(result["tools"]),flush=True)
    if new-client.used:
        raise ValueError("Unused follow-up draw")
    return results,seen


def score():
    results,seen=run(offline=True)
    keys=read_json(Path("data/stage2/s2b_dev_key.json"))
    previous=read_json(ROOT/"contest-pilot-analysis.json")["rows"]
    report={}
    for uid,r in results.items():
        report[uid]=dict(before=previous[uid]["interactive"]["correct"],
                         after=r["answer"]==keys[uid]["answer"],steps=r["tools"],
                         reused=sum(d["id"] in seen for d in r["draws"]),
                         actual=sum(d["id"] not in seen for d in r["draws"]),
                         output=sum(d["generated"] for d in r["draws"]))
    summary=dict(items=report,hardware=hardware(ROOT/"extension-followup-gpu",ROOT/"extension-followup.jsonl"))
    path=ROOT/"extension-followup-analysis.json"
    if path.exists():
        if read_json(path)!=summary:
            raise ValueError("Changed tool extension scores or costs")
    else:
        atomic_json(path,summary)
    print(summary)


if __name__=="__main__":
    if "replay" in sys.argv:
        score()
    else:
        run()
