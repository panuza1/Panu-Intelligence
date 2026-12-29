"""Rebuild stage decisions, verify physical calls and compute paired measurements."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
import math
import re
import gzip
import shutil
import statistics as stats
from tempfile import TemporaryDirectory

from panu.benchmark import atomic_json,read_json
from panu.tasks import digest,read_jsonl,write_jsonl
from semantics.measure import paired
from semantics.solver import execute
from stage2.gpu import verify_session
from stage3 import contest,native,router
from stage3.data import DATA,ROOT
from stage3.freeze import lock


def make_row(uid,method,decision,key,q):
    ds=decision["draws"]
    result=dict(uid=uid,method=method,group=key["group"],answer=decision["answer"],
                correct=decision["answer"]==key["answer"],
                route=decision.get("route",""),tools=decision.get("tools",[]),
                confidence=decision.get("confidence"),draws=[r["id"] for r in ds],
                http_s=sum(r["seconds"] for r in ds),generated=sum(r["generated"] for r in ds),
                input=sum(r["prompt"] for r in ds),prefill=sum(r["timings"]["prompt_n"] for r in ds),
                truncated=ds[-1]["finish"]=="length",invalid=not decision["answer"],
                format=ds[-1].get("route",""))
    source=decision.get("source","")
    if key.get("probe"):
        checks=[execute(source,q,p["values"])["answer"]==p["answer"] for p in key["probe"]]
        result["robust"]=result["correct"] and all(checks)
    if result["generated"]>(3072 if method=="native3072" else 1024 if result["group"] not in ("gsm",) and not result["group"].startswith("fresh") else 768):
        raise ValueError("Method exceeded its generation budget")
    return result


def aggregates(rows):
    n=len(rows)
    return dict(n=n,correct=sum(r["correct"] for r in rows),accuracy=stats.mean(r["correct"] for r in rows),
                output=stats.mean(r["generated"] for r in rows),input=stats.mean(r["input"] for r in rows),
                prefill=stats.mean(r["prefill"] for r in rows),seconds=stats.mean(r["http_s"] for r in rows),
                p95=sorted(r["http_s"] for r in rows)[math.ceil(.95*n)-1],
                calls=stats.mean(len(r["draws"]) for r in rows),
                invalid=sum(r["invalid"] for r in rows),truncated=sum(r["truncated"] for r in rows),
                robust=sum(r.get("robust",False) for r in rows),routes=counts(r["route"] for r in rows),
                formats=counts(r["format"] for r in rows),
                tools=sum(len(r["tools"]) for r in rows),
                tool_errors=sum(t["result"].startswith("error:") for r in rows for t in r["tools"]))


def counts(values):
    out=defaultdict(int)
    for v in values:
        out[v]+=1
    return dict(sorted(out.items()))


def reliability(rows,name):
    rs=[r for r in rows if r["method"]==name and r["confidence"] is not None]
    if not rs:
        return {}
    bins=[]
    cutoff=(-1,.5,.75,.88,.95,1)
    for lo,hi in zip(cutoff,cutoff[1:]):
        group=[r for r in rs if lo<r["confidence"]<=hi]
        if group:
            bins.append(dict(bounds=[lo,hi],n=len(group),predicted=stats.mean(r["confidence"] for r in group),
                             observed=stats.mean(r["correct"] for r in group)))
    return dict(brier=stats.mean((r["confidence"]-r["correct"])**2 for r in rs),
                ece=sum(b["n"]*abs(b["predicted"]-b["observed"]) for b in bins)/len(rs),bins=bins)


def section(rows,contrasts):
    values=defaultdict(list)
    for row in rows:
        values[row["method"]].append(row)
    ms={k:aggregates(v) for k,v in values.items()}
    ps={f"{a}-{b}":paired(values[a],values[b]) for a,b in contrasts
        if a in values and b in values and {r["uid"] for r in values[a]}=={r["uid"] for r in values[b]}}
    def frontier(cost):
        return [k for k,a in ms.items()
                if not any(b["accuracy"]>=a["accuracy"] and b[cost]<=a[cost]
                           and (b["accuracy"]>a["accuracy"] or b[cost]<a[cost]) for b in ms.values())]
    return dict(methods=ms,contrasts=ps,token_pareto=frontier("output"),latency_pareto=frontier("seconds"),
                calibration={k:reliability(rows,k) for k in ("static","adaptive","always_both") if k in ms})


def board(root):
    path=Path("data/public/aime25-board.json")
    s=read_json(path)["problem_table"]
    row,=[r for r in s.split("</tr>") if 'data-config="openai/gpt-52-high"' in r]
    entries=re.findall(r'class="problem ([^"]+)"\s*data-competition-key="aime--aime_2025"\s*data-problem-name="(\d+)"',row)
    if [int(n) for _,n in entries]!=list(range(1,31)) or 'data-predicted="no"' not in row:
        raise ValueError("Incomplete observed leaderboard row")
    fields=re.sub(r"\s+"," ",re.sub("<[^>]*>","",row)).strip()
    out=dict(source="https://matharena.ai/competition_tables/aime--aime_2025",sha256=digest(path),
              retrieved_utc=datetime.now(timezone.utc).isoformat(),
              reported=fields,cells=dict((k,v) for v,k in entries))
    atomic_json(root/"aime25-frontier.json",out)


def hardware(directory,ledger,native_mode=False):
    log=directory/"server.log"
    if log.exists():
        return verify_session(directory,ledger,native=native_mode,ctx=4096)
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for name in ("session.json","gpu.csv"):
            shutil.copyfile(directory/name,folder/name)
        with gzip.open(directory/"server.log.gz","rb") as source, (folder/log.name).open("wb") as target:
            shutil.copyfileobj(source,target)
        return verify_session(folder,ledger,native=native_mode,ctx=4096)


def rebuild(root,phases):
    public=read_json(DATA/"public.json")
    keys=read_json(DATA/"key.json")
    result={}
    all_rows=[]
    for phase in phases:
        if phase=="native":
            lock(phase,root=root)
            decisions=defaultdict(dict)
            for draw in native.run(root,offline=True):
                decisions[draw["uid"]][draw["tag"]]=dict(answer=draw["answer"],draws=[draw])
            contrasts=[("native3072","native1024")]
        elif phase=="contest":
            decisions=contest.run(root,offline=True)
            contrasts=[("interactive","direct"),("interactive","unavailable"),("unavailable","direct")]
        elif phase=="router":
            decisions=router.run(root,offline=True)
            contrasts=[("adaptive","direct"),("adaptive","long"),("adaptive","sc3"),("adaptive","always_both"),
                       ("focused","adaptive"),("focused","blind"),("focused","sc3"),("gate85","gate94")]
        else:
            raise ValueError(phase)
        rows=[make_row(uid,k,v,keys[uid],public[uid]) for uid,methods in decisions.items() for k,v in methods.items()]
        all_rows.extend(rows)
        result[phase]=dict(pooled=section(rows,contrasts),groups={
            group:section([r for r in rows if r["group"]==group or group=="fresh" and r["group"].startswith("fresh")],contrasts)
            for group in (["gsm","fresh"] if phase=="router" else sorted({r["group"] for r in rows}))},
            hardware=hardware(root/f"{phase}-gpu",root/f"{phase}.jsonl",native_mode=phase=="native"))
    if {"native","contest"}<=set(phases):
        rows=[r for r in all_rows if r["uid"] in read_json(DATA/"native.json") and r["method"] in ("native1024","native3072","direct","interactive")]
        result["native_matched"]=section(rows,[("native1024","direct"),("native3072","direct")])
    return result,all_rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--only",nargs="+",default=["native","contest","router"])
    p.add_argument("--board",action="store_true")
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    if args.board:
        board(ROOT)
    else:
        stats_obj,scored=rebuild(ROOT,args.only)
        stem="analysis" if len(args.only)==3 else "-".join(args.only)+"-analysis"
        path=ROOT/f"{stem}.json"
        if args.save and not path.exists():
            write_jsonl(ROOT/f"{stem}-rows.jsonl",scored)
            atomic_json(path,stats_obj)
        elif read_json(path)!=stats_obj or read_jsonl(ROOT/f"{stem}-rows.jsonl")!=scored:
            raise ValueError("Replay results changed")
        print("Verified",len(scored),"decisions")
