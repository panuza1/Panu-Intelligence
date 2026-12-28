"""Run a Python module against the pinned Algorithm Lab server on loopback."""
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

SHA = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"
PORT = 18086
URL = f"http://127.0.0.1:{PORT}/v1"
MODEL = "qwen3-4b"
IDENTITY = f"Q4_K_M sha256={SHA} b13758/df263f8d2 RTX3050-laptop CUDA 37/37 ctx2048 np1 b256 ub128 t8 tb8 fit=off shift=off"


def finish(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, default=Path("../Panu-Algorithm-Lab/runs/llama"))
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("out", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error("Supply a Python module and its arguments after the telemetry directory")
    model = args.lab / "Qwen3-4B-Q4_K_M.gguf"
    exe = args.lab / "b13758/llama-server.exe"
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
    mode = "on" if args.thinking else "off"
    flags = ["-m", str(model), "--alias", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
             "-c", "2048", "-ngl", "99", "-np", "1", "-b", "256", "-ub", "128", "-t", "8", "-tb", "8",
             "-lv", "4", "--fit", "off", "--jinja", "--reasoning", mode, "--reasoning-format", "deepseek", "--offline", "--no-webui", "--no-context-shift"]
    cmd = [sys.executable, "-m", *args.command]
    if args.command[0] != "semantics.run" or (args.thinking != ("native" in args.command)):
        raise ValueError("Expected semantics.run and matching reasoning mode")
    args.out.mkdir(parents=True, exist_ok=False)
    log = args.out / "server.log"
    samples = args.out / "gpu.csv"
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
                if server.poll() is not None or time.perf_counter()-start > 90:
                    raise RuntimeError(f"Server did not start, see {log}")
                try:
                    with urlopen(URL[:-3]+"/health", timeout=1) as r:
                        if json.load(r)["status"] == "ok":
                            break
                except OSError:
                    pass
                time.sleep(.2)
            meta["startup_s"] = time.perf_counter()-start
            evidence = log.read_text(errors="replace")
            if "offloaded 37/37 layers to GPU" not in evidence or "CUDA0" not in evidence or f"thinking = {int(args.thinking)}" not in evidence:
                raise RuntimeError(f"Missing full CUDA offload, see {log}")
            atomic_json(args.out/"session.json", meta)
            start = time.perf_counter()
            meta["returncode"] = subprocess.call(cmd)
            meta["workload_s"] = time.perf_counter()-start
        finally:
            finish(server)
            finish(monitor)
            with samples.open() as f:
                rows = [r for r in csv.reader(f) if len(r) == 4 and all(v.strip().isdigit() for v in r[1:])]
            if rows:
                meta.update(samples=len(rows), initial_MiB=int(rows[0][1]), peak_MiB=max(int(r[1]) for r in rows),
                            peak_C=max(int(r[3]) for r in rows))
            atomic_json(args.out/"session.json", meta)
    sys.exit(meta["returncode"])


if __name__ == "__main__":
    main()
