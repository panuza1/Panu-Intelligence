"""Reconstruct model decisions and cross-check every physical generation against CUDA logs."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import math
import shutil
import statistics as stats

from panu.benchmark import atomic_json,read_json
from panu.tasks import digest,read_jsonl,write_jsonl
from semantics.measure import paired
from stage2.gpu import verify_session
from stage3.archive import compress
from stage4.baseline import native_run
from stage4.data import DATA,ROOT
from stage4.experiment import run,select
from stage4 import refined


def hardware(folder,ledger,native=False):
    raw=folder/"server.log"
    if raw.exists():
        return verify_session(folder,ledger,ctx=8192,native=native)
    with TemporaryDirectory() as tmp:
        target=Path(tmp)
        for file in ("session.json","gpu.csv"):
            shutil.copyfile(folder/file,target/file)
        with gzip.open(folder/"server.log.gz","rb") as f,(target/"server.log").open("wb") as g:
            shutil.copyfileobj(f,g)
        return verify_session(target,ledger,ctx=8192,native=native)


def verify_initial():
    saved=read_json(ROOT/"initial-freeze.json")["hashes"]
    for file,expected in saved.items():
        if digest(Path(file))!=expected:
            raise ValueError(f"Initial protocol changed: {file}")


def scored(uid,label,name,rec):
    rs=rec["draws"]
    trace=rec.get("trace",[])
    return dict(uid=uid,group=label["group"],method=name,answer=rec["answer"],
                correct=rec["answer"]==label["answer"],route=rec.get("route",""),
                generated=sum(r["generated"] for r in rs),input=sum(r["prompt"] for r in rs),
                processed=sum(r["timings"]["prompt_n"] for r in rs),http_s=sum(r["seconds"] for r in rs),
                calls=len(rs),draws=[r["id"] for r in rs],invalid=not rec["answer"],
                length_stops=sum(r["finish"]=="length" for r in rs),trace=trace)


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row["method"]].append(row)
    output={}
    for m,rs in groups.items():
        metrics=dict(n=len(rs),correct=sum(r["correct"] for r in rs),
                     **{k:stats.mean(r[k] for r in rs) for k in ("generated","input","processed","http_s","calls")},
                     **{k:sum(r[k] for r in rs) for k in ("invalid","length_stops")},
                     p95=sorted(r["http_s"] for r in rs)[math.ceil(.95*len(rs))-1],
                     routes=dict(Counter(r["route"] for r in rs)),
                     operations=dict(Counter(e["op"] for r in rs for e in r["trace"])),
                     deep_joins=sum(e["op"]=="join" and e["depth"]>0 and e["success"]
                                    for r in rs for e in r["trace"]))
        output[m]=metrics
    pairs={}
    for a,b in (("graph","direct2048"),("graph","sc3"),("graph","flat"),("graph","zero_memory"),
                ("graph","full_context"),("native2048","direct2048"),("native6144","native2048"),
                ("native6144","direct2048")):
        same={r["uid"] for r in groups[a]}&{r["uid"] for r in groups[b]}
        if same:
            pairs[a+"-"+b]=paired([r for r in groups[a] if r["uid"] in same],
                                 [r for r in groups[b] if r["uid"] in same])
    return dict(methods=output,contrasts=pairs)


def reconstruct(phases):
    verify_initial()
    row_groups={}
    keys=read_json(DATA/"key.json")
    splits=read_json(DATA/"splits.json")
    hw={}
    for phase in phases:
        if phase=="stress":
            hw[phase]=hardware(ROOT/"long-real-gpu",ROOT/"stress.jsonl")
            rows=[scored(r["uid"],keys[r["uid"]],"direct_long_input",dict(answer=r["answer"],draws=[r]))
                  for r in read_jsonl(ROOT/"stress.jsonl")]
        elif phase=="native":
            hw[phase]=hardware(ROOT/"native-gpu",ROOT/"native.jsonl",native=True)
            native=native_run(offline=True)
            rows=[scored(uid,keys[uid],m,dict(answer=rs[0]["answer"],draws=rs))
                  for uid,arms in native.items() for m,rs in arms.items()]
        elif phase in ("refined-dev","test"):
            hw[phase]=hardware(ROOT/f"{phase}-gpu",ROOT/f"{phase}.jsonl")
            model=refined.run("dev" if phase=="refined-dev" else "test",offline=True)
            rows=[scored(uid,keys[uid],m,r) for uid,arms in model.items() for m,r in arms.items()]
        else:
            hw[phase]=hardware(ROOT/f"{phase}-gpu",ROOT/f"{phase}.jsonl")
            model=run(phase,offline=True)
            rows=[scored(uid,keys[uid],m,r) for uid,arms in model.items() for m,r in arms.items()]
        row_groups[phase]=rows
        for r in rows:
            cap=6144 if r["method"]=="native6144" else 512 if phase=="stress" else 2048
            if r["generated"]>cap:
                raise ValueError(f"Exceeded the method's total cap: {r['uid']}")
    rows=[r for rs in row_groups.values() for r in rs]
    primary=row_groups.get("test",[])
    result=dict(hardware=hw,suites={s:summarize(rs) for s,rs in row_groups.items()})
    if primary:
        result["by_stratum"]={g:summarize([r for r in primary if r["group"]==g])
                              for g in sorted({r["group"] for r in primary})}
        audit=sorted(set(splits["audit"]))
        result["paired_audit"]=summarize([r for r in rows if r["uid"] in audit])
        result["first_strategy"]=select(offline=True)
        result["strategy"]=refined.select()
    return result,rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--phase",nargs="+",default=["stress","native","dev","refined-dev","test"])
    p.add_argument("--archive",action="store_true")
    args=p.parse_args()
    data,rows=reconstruct(args.phase)
    name="analysis" if args.phase==["stress","native","dev","refined-dev","test"] else "-".join(args.phase)+"-analysis"
    path=ROOT/f"{name}.json"
    row_path=ROOT/f"{name}-rows.jsonl"
    if path.exists():
        if data!=read_json(path) or rows!=read_jsonl(row_path):
            raise ValueError("Saved metrics or decisions differ")
    else:
        atomic_json(path,data)
        write_jsonl(row_path,rows)
    if args.archive:
        for folder in ROOT.glob("*-gpu"):
            if (folder/"session.json").exists() and read_json(folder/"session.json")["returncode"]==0:
                compress(folder)
    print("Verified",len(rows),"model decisions",sum(v["calls"] for v in data["hardware"].values()),"physical calls")
