"""Command line for standalone, dependency-free research experiments."""
import argparse
import json
from pathlib import Path

from .backend import FixtureChat, LocalChat
from .benchmark import run_benchmark, read_json, compare, export_frontier, import_frontier
from .classical import run_classical
from .engine import METHODS, Settings, Policy
from .evolve import evolve
from .tasks import generate, import_gsm


def model_args(p):
    p.add_argument("--backend", choices=["local", "fixture"], default="local")
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", default="qwen3-4b")
    p.add_argument("--identity", default="unspecified", help="Record GGUF hash, server version and hardware")
    p.add_argument("--thinking", choices=["no_think", "think", "default"], default="no_think")
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--budget", type=int, default=1024)
    p.add_argument("--calls", type=int, default=4)
    p.add_argument("--temperature", type=float, default=.7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int)
    p.add_argument("--compact", action="store_true", help="Request only a single FINAL line")


def setup(a):
    if a.timeout <= 0:
        raise ValueError("timeout must be positive")
    backend = FixtureChat() if a.backend == "fixture" else LocalChat(a.base_url, a.model, a.thinking, a.timeout)
    model = "fixture-no-model" if a.backend == "fixture" else a.model
    config = {"base_url": a.base_url, "thinking": a.thinking, "timeout": a.timeout, "identity": a.identity}
    return backend, model, config, Settings(a.budget, a.calls, a.temperature, a.seed, a.compact)


def main():
    parser = argparse.ArgumentParser(prog="python -m panu")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("generate", help="Generate disjoint synthetic dataset splits")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-cell", type=int, default=5, help="Problems per family/difficulty/split")
    p.add_argument("--seed", type=int, default=2026)

    p = sub.add_parser("run", help="Benchmark and resume local inference")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--policy", type=Path)
    model_args(p)

    p = sub.add_parser("evolve", help="Tune an adaptive controller on dev and validation only")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--penalty", type=float, default=.05)
    p.add_argument("--proposal", choices=["random", "model"], default="random")
    model_args(p)

    p = sub.add_parser("export-frontier", help="Produce ID-tagged prompts without reference answers")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("import-frontier", help="Score externally collected responses")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--answers", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--provenance", required=True)
    p.add_argument("--cap", type=int)

    p = sub.add_parser("compare", help="Paired accuracy difference and bootstrap interval")
    p.add_argument("--left", type=Path, required=True)
    p.add_argument("--left-method", required=True)
    p.add_argument("--right", type=Path, required=True)
    p.add_argument("--right-method", required=True)
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("classical", help="Measure deterministic controls on witness tasks")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--timeout", type=float, default=2.0)

    p = sub.add_parser("import-gsm8k", help="Import local official GSM8K JSONL")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    try:
        if a.command == "generate":
            print(json.dumps(generate(a.out, a.per_cell, a.seed), indent=2))
        elif a.command == "run":
            backend, model, config, settings = setup(a)
            policy = Policy(**read_json(a.policy)) if a.policy else Policy()
            run_benchmark(a.data, a.out, backend, model, a.methods, settings, policy, config, a.limit)
        elif a.command == "evolve":
            backend, model, config, settings = setup(a)
            evolve(a.data_dir, a.out, backend, model, config, settings, a.rounds, a.penalty, a.proposal, a.limit)
        elif a.command == "export-frontier":
            export_frontier(a.data, a.out)
        elif a.command == "import-frontier":
            import_frontier(a.data, a.answers, a.out, a.model, a.provenance, a.cap)
        elif a.command == "compare":
            print(json.dumps(compare(a.left, a.left_method, a.right, a.right_method, a.out), indent=2))
        elif a.command == "classical":
            run_classical(a.data, a.out, a.timeout)
        elif a.command == "import-gsm8k":
            print(f"Imported {import_gsm(a.source, a.out)} tasks")
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\nRerun the same command after resolving the problem; completed run rows are retained.\n")


if __name__ == "__main__":
    main()
