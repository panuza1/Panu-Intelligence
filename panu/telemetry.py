"""Cross-check physical draw counts and decoded-token sequences against llama.cpp."""
import argparse
import csv
from pathlib import Path
import re
import statistics

from .benchmark import atomic_json, read_json
from .gpu import SHA
from .tasks import digest, read_jsonl

SESSIONS = {"dev":"pilot", "compact":"compact", "think":"think",
            "tune":"game24/tune", "test":"game24/test", "aime":"aime26", "transfer":"transfer"}


def inspect(root, name):
    out = root/SESSIONS[name]
    gpu = root/(name+"-gpu")
    session = read_json(gpu/"session.json")
    if session["returncode"] != 0 or session["sha256"] != SHA:
        raise ValueError(f"Unsuccessful run or wrong weights in {gpu}")
    if (out/"requests.jsonl").exists():
        rows = read_jsonl(out/"requests.jsonl")
    else:
        rows = [a for r in read_jsonl(out/"rows.jsonl") for a in r["attempts"]]
    with (gpu/"gpu.csv").open() as f:
        samples = [r for r in csv.reader(f) if len(r)==4 and all(x.strip().isdigit() for x in r[1:])]
    peak = max(int(r[1]) for r in samples)
    temp = max(int(r[3]) for r in samples)
    if (len(samples),peak,temp)!=(session["samples"],session["peak_MiB"],session["peak_C"]):
        raise ValueError("GPU telemetry mismatch")
    log = gpu/"server.log"
    evidence, tokens, speeds = False, [], []
    rx = re.compile(rb"\|\s+eval time =\s+[\d.]+ ms /\s*(\d+) tokens?.*?([\d.]+) tokens per second")
    with log.open("rb") as f:
        for line in f:
            if b"offloaded 37/37 layers to GPU" in line:
                evidence = True
            if b"eval time =" in line and b"prompt eval" not in line:
                m = rx.search(line)
                if not m:
                    raise ValueError(f"Unparsed timing in {log}")
                tokens.append(int(m[1]))
                speeds.append(float(m[2]))
    if not evidence or tokens!=[r["completion_tokens"] for r in rows]:
        raise ValueError(f"Layer count or physical tokens could not be verified in {log}")
    return dict(calls=len(rows), prompt_tokens=sum(r["prompt_tokens"] for r in rows),
                completion_tokens=sum(tokens), workload_s=session["workload_s"], peak_MiB=peak, peak_C=temp,
                samples=len(samples), median_decode_tps=statistics.median(speeds),
                latency_s=sum(r["seconds"] for r in rows), log_sha256=digest(log))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("evidence/rtx"))
    parser.add_argument("--sessions", nargs="+", default=list(SESSIONS))
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    result = {name:inspect(args.root, name) for name in args.sessions}
    if args.save:
        atomic_json(args.save,result)
    print(result)
