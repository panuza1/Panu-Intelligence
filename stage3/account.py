"""Reconcile every completed Stage 3 physical inference session."""
from panu.benchmark import atomic_json,read_json
from stage3.analyze import hardware
from stage3.data import ROOT
from stage3.long_cache import inspect


def run():
    logs={}
    for k in ("f16","q8_0","q4_0"):
        directory=ROOT/f"cache-{k}"
        logs[directory.name]=hardware(directory,directory/"draw.jsonl")
    for phase in ("native","router","contest","contest-pilot","reserve","extension-followup","long-direct"):
        logs[phase]=hardware(ROOT/f"{phase}-gpu",ROOT/f"{phase}.jsonl",native_mode=phase in ("native","reserve"))
    for k in ("q8_0","q4_0"):
        logs[f"cache8192-{k}"]=inspect(k)
    result=dict(sessions=logs,
                total={k:sum(v[k] for v in logs.values()) for k in ("calls","input","output","prefill","wall_s","http_s")},
                max_device_mib=max(v["peak_MiB"] for v in logs.values()),
                max_temperature_c=max(v["peak_C"] for v in logs.values()))
    path=ROOT/"hardware.json"
    if path.exists():
        if read_json(path)!=result:
            raise ValueError("Stage 3 accounting changed")
    else:
        atomic_json(path,result)
    print(result["total"],result["max_device_mib"],result["max_temperature_c"])


if __name__=="__main__":
    run()
