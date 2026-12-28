"""Resumable paired experiments, reports and independently supplied frontier answers."""
from dataclasses import asdict, replace
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import math
import os
import random
import statistics

from .engine import run_method, prompt_for, Settings, Policy
from .tasks import correct, digest, load, read_jsonl, write_jsonl, final_answer


def atomic_json(path: Path, value):
    temp = path.with_suffix(path.suffix+".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _resume_rows(path: Path):
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        # Only recover an interrupted final record. Earlier corruption is fatal.
        end = raw.rfind(b"\n")+1
        try:
            json.loads(raw[end:])
        except (ValueError, UnicodeError):
            path.write_bytes(raw[:end])
        else:
            with path.open("ab") as f:
                f.write(b"\n")
    return read_jsonl(path)


def _append(path: Path, row: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
        f.flush()
        os.fsync(f.fileno())


def records_summary(rows: list[dict]) -> dict:
    def stats(rs):
        n = len(rs)
        def mean(k):
            v = [r.get(k) for r in rs]
            return statistics.mean(v) if all(x is not None for x in v) else None
        seconds = [r.get("seconds") for r in rs]
        ncorrect = sum(r["correct"] for r in rs)
        ct = mean("completion_tokens")
        pt = mean("prompt_tokens")
        return {"n": n, "n_correct": ncorrect, "accuracy": ncorrect/n,
                "mean_completion_tokens": ct, "mean_prompt_tokens": pt,
                "mean_total_tokens": ct+pt if ct is not None and pt is not None else None,
                "mean_calls": mean("calls"), "mean_seconds": mean("seconds"),
                "p95_seconds": sorted(seconds)[math.ceil(.95*n)-1] if all(x is not None for x in seconds) else None,
                "correct_per_1000_completion_tokens": 1000*ncorrect/(ct*n) if ct else None}
    by = defaultdict(list)
    for r in rows:
        by[r["method"]].append(r)
    result = {}
    for method, rs in by.items():
        groups = defaultdict(list)
        levels = defaultdict(list)
        for r in rs:
            groups[r["family"]].append(r)
            levels[str(r["difficulty"])].append(r)
        result[method] = {"overall": stats(rs),
                          "families": {k: stats(v) for k,v in sorted(groups.items())},
                          "difficulty": {k: stats(v) for k,v in sorted(levels.items())}}
    return result


def _summary_markdown(meta, summary):
    def fmt(x):
        return f"{x:.2f}" if x is not None else "unknown"
    lines = ["# Benchmark report", "", f"Source: **{meta['source']}**",
             f"Model: **{meta['model']}**", f"Dataset SHA256: `{meta['dataset_sha256']}`", "",
             "| Method | Accuracy | N | Output tokens/problem | Input tokens/problem | Calls/problem | Latency s/problem |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for method, s in summary.items():
        x=s["overall"]
        lines.append(f"| {method} | {x['accuracy']:.1%} | {x['n']} | {fmt(x['mean_completion_tokens'])} | {fmt(x['mean_prompt_tokens'])} | {fmt(x['mean_calls'])} | {fmt(x['mean_seconds'])} |")
    if meta["source"] == "fixture":
        lines += ["", "**Synthetic smoke-test outputs. No language model was evaluated.**"]
    lines += ["", "See summary.json for per-family, difficulty and latency metrics. Token caps are completion-token caps, and input tokens and runtime are measured separately.", ""]
    return "\n".join(lines)


def write_report(out, meta, rows):
    summary = records_summary(rows)
    atomic_json(out/"summary.json", summary)
    (out/"report.md").write_text(_summary_markdown(meta, summary), encoding="utf-8")
    return summary


def run_benchmark(dataset: Path, out: Path, backend, model: str, methods: list[str],
                  settings: Settings, policy: Policy, backend_config: dict, limit: int | None = None):
    items = load(dataset)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        items = items[:limit]
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Methods must be unique")
    meta = {"schema": 1, "source": backend.kind, "model": model,
            "dataset_sha256": digest(dataset), "task_ids": [it.problem.id for it in items],
            "methods": methods, "settings": asdict(settings), "policy": asdict(policy),
            "backend_config": backend_config}
    out.mkdir(parents=True, exist_ok=True)
    mp = out/"meta.json"
    if mp.exists():
        if read_json(mp) != meta:
            raise ValueError("Run configuration mismatch; use a new output directory")
    else:
        if (out/"rows.jsonl").exists():
            raise ValueError("Rows exist without metadata")
        atomic_json(mp, meta)
    path = out/"rows.jsonl"
    rows = _resume_rows(path)
    expected = {(it.problem.id, m) for it in items for m in methods}
    done = {(r["id"], r["method"]) for r in rows}
    if len(done) != len(rows) or not done <= expected:
        raise ValueError("Invalid or duplicate checkpoint rows")
    by_id = {it.problem.id: it for it in items}
    for r in rows:
        if (r["correct"] != correct(by_id[r["id"]], r["answer"])
                or r["completion_tokens"] > settings.budget or r["calls"] > settings.calls):
            raise ValueError("Checkpoint row failed consistency check")
    for i, it in enumerate(items):
        seed = int.from_bytes(hashlib.sha256(f"{settings.seed}:{it.problem.id}".encode()).digest()[:4], "big") % 2**31
        order = list(methods)
        random.Random(seed).shuffle(order)
        for m in order:
            if (it.problem.id, m) in done:
                continue
            result = run_method(it.problem, backend, m, replace(settings, seed=seed), policy)
            row = {"id": it.problem.id, "family": it.problem.family, "difficulty": it.problem.difficulty,
                   "method": m, "correct": correct(it, result["answer"]), **result}
            _append(path, row)
            rows.append(row)
        if (i+1)%12 == 0 or i+1 == len(items):
            print(f"{out.name}: {i+1}/{len(items)} tasks", flush=True)
    return write_report(out, meta, rows)


def export_frontier(dataset: Path, out: Path):
    if out.exists():
        raise ValueError("Output exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    items = load(dataset)
    write_jsonl(out, [{"id": it.problem.id, "prompt": prompt_for(it.problem)} for it in items])


def import_frontier(dataset: Path, answers: Path, out: Path, model: str, provenance: str, cap: int | None):
    """Externally collected JSONL; imported costs are self-reported and may be absent."""
    if out.exists():
        raise ValueError("Use a fresh import directory")
    if cap is not None and cap <= 0:
        raise ValueError("Invalid cap")
    items = load(dataset)
    submitted = read_jsonl(answers)
    by_id = {r["id"]: r for r in submitted}
    if len(by_id) != len(submitted) or set(by_id) != {it.problem.id for it in items}:
        raise ValueError("Exactly one answer per dataset ID is required")
    rows = []
    for it in items:
        row = by_id[it.problem.id]
        if not isinstance(row["response"], str):
            raise ValueError("Response must be text")
        answer = final_answer(row["response"])
        metrics = {k: row.get(k) for k in ("prompt_tokens", "completion_tokens", "seconds")}
        for k, v in metrics.items():
            if v is not None and (type(v) not in ((int, float) if k == "seconds" else (int,)) or not math.isfinite(v) or v < 0):
                raise ValueError(f"Invalid {k}")
        if cap is not None and metrics["completion_tokens"] is not None and metrics["completion_tokens"] > cap:
            raise ValueError("Imported answer exceeded declared cap")
        rows.append({"id": it.problem.id, "family": it.problem.family, "difficulty": it.problem.difficulty,
                     "method": "frontier", "answer": answer, "correct": correct(it, answer),
                     "calls": 1, **metrics})
    meta = {"schema": 1, "source": "external-import", "model": model, "provenance": provenance,
            "declared_completion_cap": cap, "dataset_sha256": digest(dataset),
            "task_ids": [it.problem.id for it in items], "methods": ["frontier"]}
    out.mkdir(parents=True)
    atomic_json(out/"meta.json", meta)
    write_jsonl(out/"rows.jsonl", rows)
    return write_report(out, meta, rows)


def compare(left: Path, left_method: str, right: Path, right_method: str, out: Path):
    a, b = read_json(left/"meta.json"), read_json(right/"meta.json")
    if a["dataset_sha256"] != b["dataset_sha256"] or set(a["task_ids"]) != set(b["task_ids"]):
        raise ValueError("Comparison requires the same dataset and task IDs")
    if (a["source"] == "fixture") != (b["source"] == "fixture"):
        raise ValueError("Cannot compare synthetic fixture outputs with real model results")
    if left_method not in a["methods"] or right_method not in b["methods"]:
        raise ValueError("Unknown method for comparison")
    def select(directory, method):
        rows = [r for r in read_jsonl(directory/"rows.jsonl") if r["method"] == method]
        mapped = {r["id"]: r for r in rows}
        if len(mapped) != len(rows) or set(mapped) != set(a["task_ids"]):
            raise ValueError("Incomplete or duplicate comparison rows")
        return mapped
    x, y = select(left, left_method), select(right, right_method)
    ids = sorted(x)
    if any((x[i]["family"], x[i]["difficulty"]) != (y[i]["family"], y[i]["difficulty"]) for i in ids):
        raise ValueError("Mismatched task metadata")
    delta = [int(x[i]["correct"])-int(y[i]["correct"]) for i in ids]
    # Stratified paired bootstrap, keeping family/difficulty mixture fixed.
    strata = defaultdict(list)
    for i, d in zip(ids, delta):
        strata[(x[i]["family"], x[i]["difficulty"])].append(d)
    rng = random.Random(813)
    boots = sorted(sum(sum(rng.choices(s, k=len(s))) for s in strata.values())/len(ids) for _ in range(2000))
    result = {"left_model": a["model"], "left_source": a["source"], "left_method": left_method,
              "right_model": b["model"], "right_source": b["source"], "right_method": right_method,
              "dataset_sha256": a["dataset_sha256"], "n": len(ids),
              "left": records_summary(list(x.values()))[left_method], "right": records_summary(list(y.values()))[right_method],
              "left_minus_right_accuracy": statistics.mean(delta), "paired_bootstrap_95ci": [boots[50], boots[1949]],
              "left_only_correct": delta.count(1), "right_only_correct": delta.count(-1),
              "note": "Paired, stratified bootstrap; exploratory unless protocol preregistered. Check budgets and provenance."}
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(out, result)
    return result
