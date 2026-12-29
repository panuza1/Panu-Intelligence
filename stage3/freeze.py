"""Local evidence locks and policy source hashes."""
import argparse
from datetime import datetime,timezone
from pathlib import Path

from panu.benchmark import atomic_json,read_json
from panu.tasks import digest
from stage3.data import ROOT,DATA

COMMON=["stage3/client.py","stage3/data.py","stage3/gpu.py","docs/STAGE3_PROTOCOL.md",
        "panu/benchmark.py","panu/tasks.py","stage2/sandbox.py","stage2/cm_nsv.py",
        "semantics/run.py","semantics/solver.py","semantics/translator.py"]
SPEC={
    "native":["stage3/native.py"],
    "contest":["stage3/contest.py","stage3/math_tool.py"],
    "router":["stage3/router.py","docs/STAGE3_ROUTER.md","data/stage2/s2a_public.json","evidence/stage2a/scored.jsonl"],
}


def lock(which,write=False,root=ROOT):
    path=root/f"{which}-freeze.json"
    files=sorted(set(COMMON+SPEC[which]+[p.as_posix() for p in DATA.glob("*.json")]))
    state={f:digest(Path(f)) for f in files}
    if write:
        if path.exists():
            raise FileExistsError(path)
        atomic_json(path,dict(utc=datetime.now(timezone.utc).isoformat(),hashes=state))
    else:
        record=read_json(path)
        if which=="native" and "hashes" not in record:
            # The earlier native lock predates the shared format.
            if any(record.get(p.as_posix())!=state[p.as_posix()] for p in DATA.glob("*.json")):
                raise ValueError("Native input changed")
            if any(digest(Path(f))!=h for f,h in record.items()):
                raise ValueError("Native files changed")
        elif record["hashes"]!=state:
            raise ValueError(f"{which} protocol or inputs changed")
    return path


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=SPEC)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    print(lock(args.phase,args.write))
