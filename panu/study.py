"""Costed real runs. Couple methods on common draws without requesting them twice."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .backend import LocalChat, Reply
from .benchmark import _append, _resume_rows, atomic_json, read_json, run_benchmark
from .engine import Policy, Settings
from .evolve import evolve
from .game24 import DATA
from .gpu import MODEL, IDENTITY, URL
from .tasks import digest, final_answer, load
from .repair import learn_order

CONFIG = dict(identity=IDENTITY+" reasoning=off", thinking="no_think", base_url=URL,
              reuse="shared stopped draws v1")
DEFAULT_OUT = Path("evidence/rtx/game24")
TUNING = Settings(72, 3, .7, 8, True)
SEEDS = (42, 43, 44)
METHODS = ["direct", "long", "majority", "verified", "adaptive", "no_repair", "no_verify"]


class SharedDraws:
    """Reuse an exact request, or a naturally stopped draw strictly inside both caps.

    Same model/configuration, prompt, temperature and seed within one phase. Do
    not extrapolate, splice truncated continuations, or store reasoning traces.
    """
    def __init__(self, backend, path, config):
        self.backend, self.kind, self.path = backend, backend.kind, path
        self.config = dict(config, kind=self.kind)
        self.cache = {}
        self.hits = 0
        for record in _resume_rows(path):
            if record["config"] != self.config:
                raise ValueError("Cache provenance mismatch")
            self.cache.setdefault(record["key"], []).append(record)

    def ask(self, prompt, cap, seed, temperature):
        key = hashlib.sha256(json.dumps([prompt, seed, temperature]).encode()).hexdigest()
        draws = self.cache.setdefault(key, [])
        for rec in draws:
            if (cap == rec["cap"] or
                    (rec["finish_reason"] == "stop" and rec["completion_tokens"] < min(cap, rec["cap"]))):
                self.hits += 1
                return Reply(**{k: rec[k] for k in Reply.__dataclass_fields__})
        reply = self.backend.ask(prompt, cap, seed, temperature)
        if reply.prompt_tokens + cap > 1280:
            raise RuntimeError("Insufficient context for this draw")
        value = asdict(reply)
        answer = final_answer(reply.text)
        value["text"] = "FINAL: " + answer if answer else ""
        rec = dict(config=self.config, key=key, cap=cap, seed=seed, temperature=temperature,
                   proposal=prompt.startswith("CONTROLLER_POLICY_JSON"), **value)
        _append(self.path, rec)
        draws.append(rec)
        return Reply(**value)


def client(out):
    out.mkdir(exist_ok=True, parents=True)
    return SharedDraws(LocalChat(URL, MODEL, "no_think", 180), out/"requests.jsonl", CONFIG)


def tune(out):
    backend = client(out)
    for mode in ("random", "model"):
        evolve(DATA, out/mode, backend, MODEL, CONFIG, TUNING, 3, .05, mode, None)
        print(mode, "complete, cumulative reused calls", backend.hits, flush=True)


def protocol(root):
    policies = {}
    for mode in ("random", "model"):
        state = read_json(root/"tune"/mode/"state.json")
        if len(state["history"]) != 3 or state["pending"] or state["config"]["settings"] != asdict(TUNING):
            raise ValueError("Incomplete or mismatched evolution")
        policies[mode] = state["incumbent"]
    manifest = read_json(DATA/"manifest.json")
    for split, h in manifest["sha256"].items():
        if digest(DATA/f"{split}.jsonl") != h:
            raise ValueError("Dataset changed")
    return dict(manifest=manifest, policies=policies, seeds=list(SEEDS), config=CONFIG,
                tree_order=read_json(root/"tune"/"coverage.json")["order"],
                methods=METHODS, settings=asdict(TUNING),
                sha256={p.as_posix(): digest(p) for p in [Path("docs/PROTOCOL.md"),
                        *[Path(f"panu/{file}.py") for file in
                          ("study","tasks","backend","engine","benchmark","gpu","game24","evolve","repair")]]})


def freeze(root):
    path = root/"freeze.json"
    if path.exists():
        raise FileExistsError(path)
    fit = learn_order([it.problem for it in load(DATA/"dev.jsonl")])
    atomic_json(root/"tune"/"coverage.json", fit)
    atomic_json(path, dict(utc=datetime.now(timezone.utc).isoformat(), protocol=protocol(root)))


def test(root):
    plan = read_json(root/"freeze.json")["protocol"]
    if plan != protocol(root):
        raise ValueError("Protocol, source or dataset changed after freeze")
    out = root/"test"
    backend = client(out)
    for seed in SEEDS:
        cfg = Settings(72, 3, .7, seed, True)
        configs = [("default", Policy()), *((k, Policy(**v)) for k,v in plan["policies"].items())]
        if seed == SEEDS[0]:
            configs.append(("diagnostic", Policy(strategy="decompose")))
        for name, policy in configs:
            methods = METHODS if name == "default" else ["adaptive"]
            run_benchmark(DATA/"test.jsonl", out/str(seed)/name, backend, MODEL, methods, cfg, policy, CONFIG)
            print(seed, name, "complete, reused", backend.hits, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["tune", "freeze", "test"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.stage == "tune":
        tune(args.out/"tune")
    elif args.stage == "freeze":
        freeze(args.out)
    else:
        test(args.out)
