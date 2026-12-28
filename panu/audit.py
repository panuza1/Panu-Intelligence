"""Reconstruct the calls, selection, costs and final decisions with zero model access."""
import argparse
import contextlib
import io
from pathlib import Path
import statistics
import tempfile

from . import aime26
from .benchmark import atomic_json, read_json, run_benchmark
from .engine import Policy, Settings
from .evolve import evolve
from .game24 import DATA
from .study import CONFIG, DEFAULT_OUT, METHODS, MODEL, SEEDS, SharedDraws, TUNING, protocol
from .tasks import read_jsonl


class Offline:
    kind = "local-llm"

    def ask(self, *args, **kwargs):
        raise ValueError("Missing recorded draw. Offline checks never request inference.")


def check_equal(a, b):
    if a != b:
        raise ValueError(f"Replay mismatch for {str(a)[:100]} versus {str(b)[:100]}")


def verify_files(fresh, recorded):
    for f in fresh.rglob("*"):
        if f.suffix in (".json", ".jsonl"):
            target = recorded/f.relative_to(fresh)
            if not target.exists() or f.read_bytes() != target.read_bytes():
                raise ValueError(f"Mismatch in {target}")


def costs(path, hits, phases):
    requests = read_jsonl(path/"requests.jsonl")
    logical = []
    for summary in path.rglob("rows.jsonl"):
        for row in read_jsonl(summary):
            logical.extend(row["attempts"])
    logical += [r for r in requests if r["proposal"]]
    check_equal(hits, len(logical))
    for x in requests:
        if (x["completion_tokens"] > x["cap"] or x["cap"] + x["prompt_tokens"] > 1280
                or x["timings"]["predicted_n"] != x["completion_tokens"]):
            raise ValueError("Timing/usage mismatch")
    def total(xs):
        return dict(calls=len(xs), **{k:sum(r[k] for r in xs)
                                      for k in ("prompt_tokens","completion_tokens","seconds")})
    physical, charged = total(requests), total(logical)
    phases[path.name] = dict(physical=physical, logical=charged,
                             saved_calls=charged["calls"]-physical["calls"],
                             saved_completions=charged["completion_tokens"]-physical["completion_tokens"],
                             median_decode_tps=statistics.median(r["timings"]["predicted_per_second"] for r in requests),
                             max_context_reserved=max(x["cap"]+x["prompt_tokens"] for x in requests),
                             proposals=total([x for x in requests if x["proposal"]]),
                             length_stops=sum(r["finish_reason"]=="length" for r in requests))


def replay(root, stages):
    results = {}
    with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
        for stage in stages:
            if stage == "aime26":
                saved = root/"aime26"
                check_equal(read_json(saved/"freeze.json")["plan"], aime26.plan())
            else:
                study = root/"game24"
                plan = read_json(study/"freeze.json")["protocol"]
                check_equal(plan, protocol(study))
                saved = study/stage
            ledger = saved/"requests.jsonl"
            if not ledger.is_file() or not ledger.read_bytes().endswith(b"\n"):
                raise ValueError(f"Missing or incomplete ledger {ledger}")
            backend = SharedDraws(Offline(), ledger, CONFIG)
            temp = Path(td)/stage
            if stage == "tune":
                for mode in ("random", "model"):
                    evolve(DATA, temp/mode, backend, MODEL, CONFIG, TUNING, 3, .05, mode, None)
            elif stage == "test":
                for seed in SEEDS:
                    configs = dict(default=Policy(), **{k:Policy(**v) for k,v in plan["policies"].items()})
                    if seed == SEEDS[0]:
                        configs["diagnostic"] = Policy(strategy="decompose")
                    for name, policy in configs.items():
                        methods = METHODS if name == "default" else ["adaptive"]
                        run_benchmark(DATA/"test.jsonl", temp/str(seed)/name, backend, MODEL, methods,
                                      Settings(72,3,.7,seed,True), policy, CONFIG)
            elif stage == "aime26":
                run_benchmark(aime26.DATA, temp/"single", backend, MODEL, ["long"],
                              aime26.SETTINGS, Policy(), CONFIG)
            else:
                raise ValueError(stage)
            verify_files(temp, saved)
            costs(saved, backend.hits, results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUT.parent)
    parser.add_argument("--stages", nargs="+", default=["tune","test","aime26"])
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    results = replay(args.root, args.stages)
    if args.save:
        atomic_json(args.save, results)
    print(results)
