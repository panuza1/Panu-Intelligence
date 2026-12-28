"""Independent reconstruction of physical model use from llama.cpp and GPU logs."""
import argparse
import csv
from pathlib import Path
import re
import statistics as st

from panu.benchmark import read_json,atomic_json
from panu.gpu import SHA
from panu.tasks import read_jsonl,digest
from .data import OUT

SESSIONS=("preflight","native","base","dev","translate")


def session(root,name):
    gpu=root/f"{name}-gpu"
    meta=read_json(gpu/"session.json")
    if meta["returncode"]!=0 or meta["sha256"]!=SHA or "df263f8d2" not in meta["version"]:
        raise ValueError(f"Invalid model, build or incomplete session in {name}")
    flags=meta["flags"]
    native=name in ("native","preflight")
    cfg={"-c":"1280" if name=="dev" else "2048","-ngl":"99","-b":"256","-ub":"128",
         "-np":"1","-t":"8","-tb":"8","--reasoning":"on" if native else "off"}
    if any(flags[flags.index(k)+1]!=v for k,v in cfg.items()):
        raise ValueError("Incorrect settings")
    if name=="preflight":
        rows=[read_json(root/"preflight.json")]
    else:
        rows=read_jsonl(root/f"{name}.jsonl")
    if any(bool(r["reasoning_chars"])!=native for r in rows):
        raise ValueError("Unexpected reasoning mode")
    if len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Duplicate records")
    tok,pp=[],[]
    offloaded=mode=False
    path=gpu/"server.log"
    timing=re.compile(rb"\|\s+(prompt )?eval time =\s+[\d.]+ ms /\s*(\d+) tokens?")
    with path.open("rb") as f:
        for line in f:
            if b"offloaded 37/37 layers to GPU" in line:
                offloaded=True
            if f"thinking = {int(native)}".encode() in line:
                mode=True
            if b"eval time =" in line:
                match=timing.search(line)
                if not match:
                    raise ValueError("Unknown timing line")
                (pp if match[1] else tok).append(int(match[2]))
    if (not offloaded or not mode or tok!=[r["generated"] for r in rows]
            or pp!=[r["timings"]["prompt_n"] for r in rows]):
        raise ValueError(f"Server and client records disagree for {name}")
    for r in rows:
        if (r["timings"]["predicted_n"]!=r["generated"] or r["usage"]["completion_tokens"]!=r["generated"]
                or r["usage"]["prompt_tokens"]!=r["prompt"] or
                r["generated"]>r.get("cap",1536) or r["prompt"]+r.get("cap",1536)>int(cfg["-c"])):
            raise ValueError("Inconsistent token records")
    with (gpu/"gpu.csv").open() as f:
        samples=[r for r in csv.reader(f) if len(r)==4 and all(x.strip().isdigit() for x in r[1:])]
    power=dict(peak_MiB=max(int(r[1]) for r in samples),peak_C=max(int(r[3]) for r in samples),samples=len(samples))
    if not all(power[k]==meta[k] for k in power):
        raise ValueError("GPU telemetry inconsistency")
    return dict(calls=len(rows),input=sum(r["prompt"] for r in rows),prefill=sum(pp),output=sum(tok),
                rate_median=st.median(r["timings"]["predicted_per_second"] for r in rows),
                http_s=sum(r["seconds"] for r in rows),wall_s=meta["workload_s"],
                max_reserved=max(r["prompt"]+r.get("cap",1536) for r in rows),
                log_sha256=digest(path),**power)


def check(root,save=False):
    records={s:session(root,s) for s in SESSIONS}
    sums={k:sum(v[k] for v in records.values()) for k in ("calls","input","prefill","output","http_s","wall_s")}
    sums.update({k:max(v[k] for v in records.values()) for k in ("peak_MiB","peak_C")})
    records["total"]=sums
    out=root/"hardware.json"
    if out.exists():
        if read_json(out)!=records:
            raise ValueError("Archived measurements differ")
    elif save:
        atomic_json(out,records)
    else:
        raise FileNotFoundError(out)
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=OUT)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    print(check(args.root,args.save)["total"])
