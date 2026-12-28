"""Development-only evaluation on prior GSM8K items (disjoint from held-out semantic suites)."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

from panu.tasks import load, read_jsonl
from panu.benchmark import atomic_json
from .data import OUT, Task
from .gpu import SHA, PORT, URL, MODEL, finish
from .run import Ledger
from .translator import translate, assess


def evaluate(root=OUT, offline=False, count=24, start=0):
    old = load(Path("data/gsm-sample.jsonl"))
    index = {t.problem.id: t for t in old}
    old_calc = {}
    counts = Counter()
    for r in read_jsonl(Path("evidence/rtx/transfer/rows.jsonl")):
        if r["method"] != "calculator":
            continue
        old_calc[r["id"]] = r["correct"]
        q = index[r["id"]].problem.question.removesuffix("Return a single number.").strip()
        eq = "?" + r["candidate"].split("=")[0] if "=" in r["candidate"] else ""
        issue = assess(eq, q)["issues"] if eq else ["no_eq"]
        category = "invalid" if not r["answer"] else "flagged" if issue else "clean"
        counts[category + ("_correct" if r["correct"] else "_wrong")] += 1
    print("Historical equation checks", dict(counts), flush=True)
    root.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(root / "dev.jsonl", offline)
    arms = ("program", "projected", "take_revision", "diag_adaptive", "adaptive")
    tokens = Counter()
    calls = Counter()
    details = []
    for item in old[start:start + count]:
        problem = item.problem
        task = Task("old-" + problem.id, problem.question.removesuffix("Return a single number.").strip())
        rows = dict(translate(task, 73, ledger))
        counts["pilot_old_calculator"] += int(old_calc[problem.id])
        row_info = dict(id=problem.id, gold=item.gold, old_calc=old_calc[problem.id])
        for method in arms:
            ok = item.gold == rows[method]["answer"]
            counts["pilot_" + method] += int(ok)
            draws = [ledger.rows[d] for d in rows[method]["draws"]]
            tokens[method] += sum(d["generated"] for d in draws)
            calls[method] += len(draws)
            row_info[method] = dict(ok=ok, ans=rows[method]["answer"], src=rows[method]["source"][:160],
                                    err=rows[method]["error"][:80], draws=len(draws),
                                    tok=sum(d["generated"] for d in draws))
        details.append(row_info)
        print(f"{problem.id} gold={item.gold} old={int(old_calc[problem.id])} "
              f"prog={int(row_info['program']['ok'])} diag={int(row_info['diag_adaptive']['ok'])} "
              f"adap={int(row_info['adaptive']['ok'])} ({row_info['adaptive']['draws']}c/{row_info['adaptive']['tok']}t) "
              f"src={row_info['adaptive']['src'][:100]}", flush=True)
    counts["pilot_n"] = count
    counts["pilot_calls"] = len(ledger.rows)
    summary = dict(counts=dict(counts),
                   mean_tokens={m: tokens[m] / count for m in arms},
                   mean_calls={m: calls[m] / count for m in arms},
                   details=details)
    if not offline:
        atomic_json(root / "development.json", summary)
    print("\nDEV SUMMARY (n=%d):" % count)
    print(f"  old_calculator: {counts['pilot_old_calculator']}/{count} ({100*counts['pilot_old_calculator']/count:.1f}%)")
    for m in arms:
        print(f"  {m:14s}: {counts['pilot_'+m]}/{count} ({100*counts['pilot_'+m]/count:.1f}%) | "
              f"{calls[m]/count:.2f} calls | {tokens[m]/count:.1f} out tok")
    return summary


def serve_and_run(root, gpu_dir, count, start_idx=0, lab=Path("../Panu-Algorithm-Lab/runs/llama")):
    model = lab / "Qwen3-4B-Q4_K_M.gguf"
    exe = lab / "b13758/llama-server.exe"
    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise RuntimeError("Model digest mismatch")
    version = subprocess.check_output([exe, "--version"], stderr=subprocess.STDOUT, text=True)
    if "df263f8d2" not in version:
        raise RuntimeError("Wrong server version")
    with socket.socket() as s:
        s.bind(("127.0.0.1", PORT))
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                   "--format=csv,noheader"], text=True).strip()
    flags = ["-m", str(model), "--alias", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
             "-c", "2048", "-ngl", "99", "-np", "1", "-b", "256", "-ub", "128", "-t", "8", "-tb", "8",
             "-lv", "4", "--fit", "off", "--jinja", "--reasoning", "off", "--reasoning-format", "deepseek",
             "--offline", "--no-webui", "--no-context-shift"]
    cmd = [sys.executable, "-m", "semantics.development", "--root", str(root), "--count", str(count), "--start", str(start_idx)]
    gpu_dir.mkdir(parents=True, exist_ok=False)
    log = gpu_dir / "server.log"
    samples = gpu_dir / "gpu.csv"
    meta = dict(utc=datetime.now(timezone.utc).isoformat(), gpu=gpu, version=version, flags=flags,
                sha256=SHA, command=cmd, python=sys.version, returncode=None)
    server = monitor = None
    with log.open("wb") as output, samples.open("wb") as stats:
        try:
            monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu",
                                        "--format=csv,noheader,nounits", "-lms", "500"], stdout=stats)
            time.sleep(.55)
            start = time.perf_counter()
            server = subprocess.Popen([exe, *flags], stdout=output, stderr=subprocess.STDOUT)
            while True:
                if server.poll() is not None or time.perf_counter() - start > 90:
                    raise RuntimeError(f"Server did not start, see {log}")
                try:
                    with urlopen(URL[:-3] + "/health", timeout=1) as r:
                        if json.load(r)["status"] == "ok":
                            break
                except OSError:
                    pass
                time.sleep(.2)
            meta["startup_s"] = time.perf_counter() - start
            evidence = log.read_text(errors="replace")
            if "offloaded 37/37 layers to GPU" not in evidence or "CUDA0" not in evidence or "thinking = 0" not in evidence:
                raise RuntimeError(f"Missing full CUDA offload, see {log}")
            atomic_json(gpu_dir / "session.json", meta)
            start = time.perf_counter()
            meta["returncode"] = subprocess.call(cmd)
            meta["workload_s"] = time.perf_counter() - start
        finally:
            finish(server)
            finish(monitor)
            with samples.open() as f:
                rows = [r for r in csv.reader(f) if len(r) == 4 and all(v.strip().isdigit() for v in r[1:])]
            if rows:
                meta.update(samples=len(rows), initial_MiB=int(rows[0][1]), peak_MiB=max(int(r[1]) for r in rows),
                            peak_C=max(int(r[3]) for r in rows))
            atomic_json(gpu_dir / "session.json", meta)
    sys.exit(meta["returncode"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--serve", type=Path, default=None, help="Start pinned server and log telemetry to this directory")
    args = p.parse_args()
    if args.serve:
        serve_and_run(args.root, args.serve, args.count, args.start)
    else:
        evaluate(args.root, args.offline, args.count, args.start)
