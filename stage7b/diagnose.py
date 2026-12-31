"""Post-hoc analysis of archived PoT emissions, independent of the Stage 7A score."""
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from panu.tasks import read_jsonl
from panu.benchmark import read_json
from stage2.sandbox import extract_python_code
from stage5.bt_cas import ROOT, SANDBOX_TIMEOUT
from stage7.verify import clean, git, strict, frontier
from stage7b.legacy import replay


def enumerate_three(ir):
    """Directly visit every ordered triple in bounded tiles, using Python integer range checks."""
    lo, end = ir["lo"], ir["stop"]
    if len(ir["powers"]) != 3 or end-lo > 1000 or max(ir["powers"]) > 5 or end>1001:
        raise ValueError("Outside enumeration audit bounds")
    a,b,c = [np.arange(lo,end,dtype=np.int64)**p for p in ir["powers"]]
    return sum(int(np.count_nonzero((v+b[:,None]+c[None,:]) % ir["modulus"] == ir["target"])) for v in a)


def diagnose():
    clean()
    strict()
    records = read_jsonl(ROOT/"contest-pot-nt.jsonl")
    proposals = {}
    timing = {}
    for d in records:
        uid = d["uid"]
        code = extract_python_code(d["visible"])
        start = time.perf_counter()
        run = subprocess.run([sys.executable,"-m","stage7b.counting"],input=code,
                             capture_output=True, text=True, timeout=SANDBOX_TIMEOUT, check=True)
        timing[uid] = round(1000*(time.perf_counter()-start),2)
        result = json.loads(run.stdout)
        if result is not None and enumerate_three(result["ir"]) != result["count"]:
            raise ValueError("Enumeration disagreement")
        proposals[uid] = dict(draw=d["id"], generated=d["generated"], result=result)
    key = read_json(Path("data/stage4b/contest_key.json"))
    comparison = frontier()
    old = {d["uid"]: d for d in read_jsonl(ROOT/"contest-scored.jsonl") if d["method"]=="pot2048"}
    if len(records)!=9 or set(proposals)!=set(old) or sorted(proposals)!=comparison["items"]:
        raise ValueError("Unmatched proposals")
    for uid,p in proposals.items():
        row = old[uid]
        recovered = p["result"] is not None and row["error"].startswith("TimeoutExpired:")
        answer = str(p["result"]["answer"]) if recovered else row["answer"]
        p.update(original=row["answer"],timeout=row["error"].startswith("TimeoutExpired:"),
                 answer=answer, gold=key[uid]["answer"], correct=answer==key[uid]["answer"])
    print("Subprocess wall time (ms), including interpreter load", timing,flush=True)
    return dict(code_commit=git("log","-1","--format=%H","--","stage7b"),
                design="post-hoc, timeout fallback on archived pot2048", model_calls=0,
                original=sum(d["correct"] for d in old.values()), after=sum(d["correct"] for d in proposals.values()),
                rows=proposals, matched_reference=comparison, legacy=replay())


if __name__ == "__main__":
    output = diagnose()
    target = Path("runs/stage7b.json")
    target.parent.mkdir(exist_ok=True)
    with target.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(output,f,indent=2)
        f.write("\n")
    print(json.dumps({k:v for k,v in output.items() if k!="rows"},indent=2))
