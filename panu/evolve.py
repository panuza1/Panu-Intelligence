"""Bounded system-level improvement of controller parameters; never reads test items."""
from dataclasses import asdict
from pathlib import Path
import json
import random

from .benchmark import atomic_json, read_json, run_benchmark
from .engine import Policy, Settings, STRATEGIES
from .tasks import digest, final_answer, load


def mutate(parent: Policy, rng: random.Random) -> Policy:
    data = asdict(parent)
    field = rng.choice(list(data))
    options = {"exploration": [0., .25, .7, 1., 1.5, 2.],
               "repair_bias": [-1., -.5, 0., .15, .5, 1.],
               "agreement": [2, 3, 4],
               "base_share": [.5, .65, .8, 1., 1.25, 1.5], "strategy": list(STRATEGIES)}
    data[field] = rng.choice([x for x in options[field] if x != data[field]])
    return Policy(**data)


def _proposal(backend, parent, aggregate, rng, mode):
    candidate = mutate(parent, rng)
    record = {"requested": mode, "used": "random", "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
    if mode == "model":
        prompt = ("CONTROLLER_POLICY_JSON\nPropose one bounded controller policy mutation to improve "
                  "accuracy minus a small output-token cost. The controller chooses independent samples "
                  "or repairs by UCB and can exit on verified validity or answer agreement. "
                  "Change one or more values within exploration [0,2], repair_bias [-1,1], "
                  "agreement integer 2..4, base_share [.5,1.5], strategy one of default, decompose, backward, constraints, concise.\n"
                  f"Current policy: {json.dumps(asdict(parent))}\n"
                  f"Aggregate development/validation metrics: {json.dumps(aggregate)}\n"
                  "Output only one line FINAL: followed by a JSON object with the five exact keys.")
        reply = backend.ask(prompt, 256, rng.randrange(2**31), .7)
        record.update(prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens, seconds=reply.seconds)
        try:
            fields = json.loads(final_answer(reply.text))
            if not isinstance(fields, dict) or set(fields) != set(asdict(parent)):
                raise ValueError("Expected exact policy keys")
            proposed = Policy(**fields)
            if proposed == parent:
                raise ValueError("Unchanged policy")
            candidate = proposed
            record["used"] = "model"
        except (ValueError, TypeError):
            record["used"] = "random-fallback"
    return candidate, record


def evolve(data: Path, out: Path, backend, model: str, backend_config: dict,
           settings: Settings, rounds: int, penalty: float, mode: str, limit: int | None):
    if rounds < 1 or rounds > 100 or not 0 <= penalty <= 1 or mode not in ("random", "model"):
        raise ValueError("Invalid evolution arguments")
    manifest = read_json(data/"manifest.json")
    files = {s: data/f"{s}.jsonl" for s in ("dev", "validation")}
    hashes = {s: digest(p) for s,p in files.items()}
    if any(hashes[s] != manifest["sha256"][s] for s in files):
        raise ValueError("Manifest mismatch")
    dev_questions = {i.problem.question for i in load(files["dev"])}
    val_questions = {i.problem.question for i in load(files["validation"])}
    if dev_questions & val_questions or hashes["dev"] == hashes["validation"]:
        raise ValueError("Dev and validation overlap")
    out.mkdir(parents=True, exist_ok=True)
    config = {"hashes": hashes, "source": backend.kind, "model": model,
              "backend_config": backend_config, "settings": asdict(settings),
              "penalty": penalty, "proposal": mode, "limit": limit}
    state_path = out/"state.json"
    def evaluate(policy, label, split):
        stats = run_benchmark(files[split], out/label/split, backend, model, ["adaptive"],
                              settings, policy, backend_config, limit)["adaptive"]["overall"]
        stats["objective"] = stats["accuracy"]-penalty*stats["mean_completion_tokens"]/settings.budget
        return stats

    if state_path.exists():
        state = read_json(state_path)
        if state["config"] != config:
            raise ValueError("Evolution configuration mismatch")
    else:
        if (out/"policy.json").exists():
            raise ValueError("Policy exists without evolution state")
        default = Policy()
        state = {"config": config, "incumbent": asdict(default),
                 "dev": evaluate(default, "baseline", "dev"),
                 "validation": evaluate(default, "baseline", "validation"),
                 "history": [], "pending": None}
        atomic_json(state_path, state)
    for step in range(len(state["history"]), rounds):
        label = f"trial-{step+1:03d}"
        if state["pending"] is None:
            parent = Policy(**state["incumbent"])
            candidate, proposal = _proposal(backend, parent,
                {"dev": state["dev"], "validation": state["validation"]},
                random.Random(settings.seed+step), mode)
            state["pending"] = {"policy": asdict(candidate), "proposal": proposal}
            atomic_json(state_path, state)
        rec = state["pending"]
        candidate = Policy(**rec["policy"])
        dev = evaluate(candidate, label, "dev")
        val = None
        promoted = False
        if dev["objective"] > state["dev"]["objective"] + 1e-9:
            val = evaluate(candidate, label, "validation")
            if val["accuracy"] >= state["validation"]["accuracy"] and val["objective"] > state["validation"]["objective"]+1e-9:
                state.update(incumbent=asdict(candidate), dev=dev, validation=val)
                promoted = True
        state["history"].append({**rec, "step": step+1, "dev": dev, "validation": val, "promoted": promoted})
        state["pending"] = None
        atomic_json(state_path, state)
        atomic_json(out/"policy.json", state["incumbent"])
        print(f"Evolution {step+1}/{rounds}: {'promoted' if promoted else 'retained incumbent'}", flush=True)
    atomic_json(out/"policy.json", state["incumbent"])
    # Tuning cost includes all completed development/validation attempts and proposal calls.
    summaries = [read_json(p)["adaptive"]["overall"] for p in out.glob("*/*/summary.json")]
    costs = {k: sum(s["n"]*s[k] for s in summaries) for k in
             ("mean_prompt_tokens", "mean_completion_tokens", "mean_calls", "mean_seconds")}
    atomic_json(out/"tuning_cost.json", {
        "evaluation_prompt_tokens": costs["mean_prompt_tokens"],
        "evaluation_completion_tokens": costs["mean_completion_tokens"],
        "evaluation_calls": costs["mean_calls"], "evaluation_seconds": costs["mean_seconds"],
        "proposal_prompt_tokens": sum(r["proposal"]["prompt_tokens"] for r in state["history"]),
        "proposal_completion_tokens": sum(r["proposal"]["completion_tokens"] for r in state["history"]),
        "proposal_seconds": sum(r["proposal"]["seconds"] for r in state["history"]),
        "source": backend.kind})
    return state
