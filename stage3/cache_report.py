"""Check cache buffer type, full CUDA placement, decoded tokens and device samples."""
import gzip
import re
from panu.benchmark import atomic_json,read_json
from panu.tasks import read_jsonl
from stage3.analyze import hardware
from stage3.data import ROOT


if __name__=="__main__":
    result={}
    for cache in ("f16","q8_0","q4_0"):
        path=ROOT/f"cache-{cache}"
        entry=hardware(path,path/"draw.jsonl")
        if (path/"server.log").exists():
            text=(path/"server.log").read_text(errors="replace")
        else:
            with gzip.open(path/"server.log.gz","rt",errors="replace") as f:
                text=f.read()
        flags=read_json(path/"session.json")["flags"]
        if any(flags[flags.index(k)+1]!=cache for k in ("-ctk","-ctv")):
            raise ValueError("Wrong cache arguments")
        line=[line.strip() for line in text.splitlines() if "KV buffer size" in line or "K (" in line]
        entry["buffers"]=line
        entry["answer"]=read_jsonl(path/"draw.jsonl")[0]["answer"]
        result[cache]=entry
    atomic_json(ROOT/"cache-analysis.json",result)
    print({k:(v["peak_MiB"],v["answer"],v["buffers"]) for k,v in result.items()})
