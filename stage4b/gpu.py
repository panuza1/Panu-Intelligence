"""Stage 4B GPU server launcher with real llama.cpp --reasoning-budget & 8,192 q8_0 support."""
import argparse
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

from panu.benchmark import atomic_json
from semantics.gpu import SHA, PORT, URL, MODEL, finish

DEFAULT_BUDGET_MSG = "\nThinking budget reached. Now write the concise verified final derivation and FINAL: answer.\n"


def launch(gpu_dir, module_cmd, thinking=False, ctx=8192, cache="q8_0", think_budget=None,
           think_msg=DEFAULT_BUDGET_MSG, lab=Path("../Panu-Algorithm-Lab/runs/llama")):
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
    mode = "on" if thinking else "off"
    flags = ["-m", str(model), "--alias", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
             "-c", str(ctx), "-fa", "on", "-ctk", cache, "-ctv", cache, "-ngl", "99", "-np", "1",
             "-b", "256", "-ub", "128", "-t", "8", "-tb", "8", "-lv", "4", "--fit", "off",
             "--jinja", "--reasoning", mode, "--reasoning-format", "deepseek",
             "--offline", "--no-webui", "--no-context-shift"]
    if thinking and think_budget is not None:
        flags += ["--reasoning-budget", str(think_budget)]
        if think_msg:
            flags += ["--reasoning-budget-message", think_msg]
    cmd = [sys.executable, "-m", *module_cmd]
    gpu_dir.mkdir(parents=True, exist_ok=False)
    log = gpu_dir / "server.log"
    samples = gpu_dir / "gpu.csv"
    meta = dict(utc=datetime.now(timezone.utc).isoformat(), gpu=gpu, version=version, flags=flags,
                sha256=SHA, command=cmd, python=sys.version, think_budget=think_budget, returncode=None)
    server = monitor = None
    with log.open("wb") as output, samples.open("wb") as stats:
        try:
            monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu",
                                        "--format=csv,noheader,nounits", "-lms", "500"], stdout=stats)
            time.sleep(0.55)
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
                time.sleep(0.2)
            meta["startup_s"] = time.perf_counter() - start
            evidence = log.read_text(errors="replace")
            if ("offloaded 37/37 layers to GPU" not in evidence or "CUDA0" not in evidence
                    or f"thinking = {int(thinking)}" not in evidence):
                raise RuntimeError(f"Missing full CUDA offload or mode mismatch, see {log}")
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
    return meta["returncode"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--cache", choices=["f16", "q8_0", "q4_0"], default="q8_0")
    p.add_argument("--think-budget", type=int, default=None)
    p.add_argument("out", type=Path)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    sys.exit(launch(args.out, args.command, args.thinking, args.ctx, args.cache, args.think_budget))
