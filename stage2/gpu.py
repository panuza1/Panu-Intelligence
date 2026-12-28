"""Validated GPU server runner & exact hardware/log verifier for Stage 2 experiments."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import socket
import statistics as st
import subprocess
import sys
import time
from urllib.request import urlopen

from panu.benchmark import atomic_json, read_json
from panu.tasks import digest, read_jsonl
from semantics.gpu import SHA, PORT, URL, MODEL, finish


def launch(gpu_dir, module_cmd, thinking=False, ctx=2048, lab=Path("../Panu-Algorithm-Lab/runs/llama")):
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
             "-c", str(ctx), "-ngl", "99", "-np", "1", "-b", "256", "-ub", "128", "-t", "8", "-tb", "8",
             "-lv", "4", "--fit", "off", "--jinja", "--reasoning", mode, "--reasoning-format", "deepseek",
             "--offline", "--no-webui", "--no-context-shift"]
    cmd = [sys.executable, "-m", *module_cmd]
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


def verify_session(gpu_dir, ledger_path, native=False, ctx=2048):
    """Exact token-by-token reconciliation between llama-server log, ledger, and nvidia-smi CSV."""
    meta = read_json(gpu_dir / "session.json")
    if meta["returncode"] != 0 or meta["sha256"] != SHA or "df263f8d2" not in meta["version"]:
        raise ValueError(f"Invalid session in {gpu_dir}")
    flags = meta["flags"]
    cfg = {"-c": str(ctx), "-ngl": "99", "-b": "256", "-ub": "128",
           "-np": "1", "-t": "8", "-tb": "8", "--reasoning": "on" if native else "off"}
    if any(flags[flags.index(k) + 1] != v for k, v in cfg.items()):
        raise ValueError("Incorrect server settings")
    rows = read_jsonl(ledger_path)
    if any(bool(r["reasoning_chars"]) != native for r in rows):
        raise ValueError("Unexpected reasoning mode")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate draw ids")
    tok, pp = [], []
    offloaded = mode = False
    path = gpu_dir / "server.log"
    timing = re.compile(rb"\|\s+(prompt )?eval time =\s+[\d.]+ ms /\s*(\d+) tokens?")
    with path.open("rb") as f:
        for line in f:
            if b"offloaded 37/37 layers to GPU" in line:
                offloaded = True
            if f"thinking = {int(native)}".encode() in line:
                mode = True
            if b"eval time =" in line:
                m = timing.search(line)
                if not m:
                    raise ValueError("Unknown timing line")
                (pp if m[1] else tok).append(int(m[2]))
    if (not offloaded or not mode or tok != [r["generated"] for r in rows]
            or pp != [r["timings"]["prompt_n"] for r in rows]):
        raise ValueError(f"Server/client token mismatch in {gpu_dir}: log={len(tok)} vs ledger={len(rows)}")
    for r in rows:
        if (r["timings"]["predicted_n"] != r["generated"]
                or r["usage"]["completion_tokens"] != r["generated"]
                or r["usage"]["prompt_tokens"] != r["prompt"]
                or r["generated"] > r["cap"]
                or r["prompt"] + r["cap"] > ctx):
            raise ValueError(f"Inconsistent token record {r['id']}")
    with (gpu_dir / "gpu.csv").open() as f:
        samples = [r for r in csv.reader(f) if len(r) == 4 and all(x.strip().isdigit() for x in r[1:])]
    peak_mib = max(int(r[1]) for r in samples)
    peak_c = max(int(r[3]) for r in samples)
    if (peak_mib, peak_c, len(samples)) != (meta["peak_MiB"], meta["peak_C"], meta["samples"]):
        raise ValueError("GPU telemetry mismatch")
    return dict(
        calls=len(rows), input=sum(r["prompt"] for r in rows), prefill=sum(pp),
        output=sum(tok), rate_median=st.median(r["timings"]["predicted_per_second"] for r in rows),
        http_s=sum(r["seconds"] for r in rows), wall_s=meta["workload_s"],
        max_reserved=max(r["prompt"] + r["cap"] for r in rows),
        log_sha256=digest(path), peak_MiB=peak_mib, peak_C=peak_c, samples=len(samples),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("out", type=Path)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    sys.exit(launch(args.out, args.command, thinking=args.thinking, ctx=args.ctx))
