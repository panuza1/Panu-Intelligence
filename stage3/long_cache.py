"""Audit an 8192-slot follow-up with a fresh long synthetic prefill."""
from panu.benchmark import atomic_json,read_json
from stage3.data import ROOT
from stage2.gpu import verify_session
from panu.tasks import read_jsonl
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import shutil


def inspect(cache):
    gpu=ROOT/f"cache8192-{cache}"
    log=gpu/"server.log"
    with TemporaryDirectory() as directory:
        folder=Path(directory)
        for file in ("session.json","gpu.csv"):
            shutil.copyfile(gpu/file,folder/file)
        if log.exists():
            shutil.copyfile(log,folder/log.name)
        else:
            with gzip.open(gpu/"server.log.gz","rb") as a,(folder/log.name).open("wb") as b:
                shutil.copyfileobj(a,b)
        result=verify_session(folder,gpu/"draw.jsonl",ctx=8192)
        flags=read_json(folder/"session.json")["flags"]
        if any(flags[flags.index(k)+1]!=cache for k in ("-ctk","-ctv")):
            raise ValueError("Incorrect KV cache")
        result["buffers"]=[line for line in (folder/log.name).read_text(errors="replace").splitlines()
                           if "CUDA0 KV buffer size" in line]
    result["answer"]=read_jsonl(gpu/"draw.jsonl")[0]["answer"]
    return result


if __name__=="__main__":
    results={k:inspect(k) for k in ("q8_0","q4_0")}
    path=ROOT/"long-cache-analysis.json"
    if path.exists():
        if read_json(path)!=results:
            raise ValueError("Changed long cache results")
    else:
        atomic_json(path,results)
    print(results)
