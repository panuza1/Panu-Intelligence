"""Deterministic non-LLM controls using only public task constraints."""
from fractions import Fraction
from itertools import combinations
import json
import time

from .tasks import Problem, correct, load, write_jsonl, digest
from .benchmark import atomic_json, write_report


def solve(problem: Problem, timeout: float = 2.0) -> tuple[str, str]:
    d = problem.data
    deadline = time.perf_counter() + timeout

    def check_time():
        if time.perf_counter() >= deadline:
            raise TimeoutError
    try:
        if problem.family == "subset":
            for size in range(len(d["numbers"])+1):
                for inds in combinations(range(len(d["numbers"])), size):
                    check_time()
                    if sum(d["numbers"][i] for i in inds) == d["target"]:
                        return json.dumps(inds), "solved"
        if problem.family == "coloring":
            neighbors = [set() for _ in range(d["n"])]
            for u,v in d["edges"]:
                neighbors[u].add(v)
                neighbors[v].add(u)
            colors = [-1]*d["n"]
            def dfs():
                check_time()
                uncolored = [i for i,c in enumerate(colors) if c == -1]
                if not uncolored:
                    return True
                v = max(uncolored, key=lambda i: (len({colors[j] for j in neighbors[i] if colors[j] >= 0}), len(neighbors[i]), -i))
                for c in range(d["k"]):
                    if all(colors[j] != c for j in neighbors[v]):
                        colors[v] = c
                        if dfs():
                            return True
                        colors[v] = -1
                return False
            if dfs():
                return json.dumps(colors), "solved"
        if problem.family == "countdown":
            failed = set()
            target = Fraction(d["target"])
            def dfs(vals):
                check_time()
                if len(vals) == 1:
                    return vals[0][1] if vals[0][0] == target else None
                key = tuple(sorted(v for v,_ in vals))
                if key in failed:
                    return None
                for i,j in combinations(range(len(vals)),2):
                    a,x = vals[i]
                    b,y = vals[j]
                    rest = [v for k,v in enumerate(vals) if k not in (i,j)]
                    options = [(a+b,f"({x}+{y})"),(a*b,f"({x}*{y})"),
                               (a-b,f"({x}-{y})"),(b-a,f"({y}-{x})")]
                    if b: options.append((a/b,f"({x}/{y})"))
                    if a: options.append((b/a,f"({y}/{x})"))
                    for pair in options:
                        answer = dfs(rest+[pair])
                        if answer:
                            return answer
                failed.add(key)
                return None
            expression = dfs([(Fraction(n), str(n)) for n in d["numbers"]])
            if expression:
                return expression, "solved"
        if problem.family == "wordmath":
            return "", "not_applicable"
        return "", "not_found"
    except TimeoutError:
        return "", "timeout"


def run_classical(dataset, out, timeout):
    if out.exists() or timeout <= 0:
        raise ValueError("Use a fresh output directory and positive timeout")
    rows = []
    for it in load(dataset):
        if it.problem.family == "wordmath":
            continue
        start = time.perf_counter()
        answer, status = solve(it.problem, timeout)
        rows.append({"id": it.problem.id, "family": it.problem.family, "difficulty": it.problem.difficulty,
                     "method": "classical", "correct": correct(it, answer), "answer": answer,
                     "status": status, "seconds": time.perf_counter()-start,
                     "completion_tokens": 0, "prompt_tokens": 0, "calls": 0})
    if not rows:
        raise ValueError("No witness tasks in dataset")
    out.mkdir(parents=True)
    meta = {"schema": 1, "source": "classical", "model": "deterministic CPU algorithms",
            "dataset_sha256": digest(dataset), "task_ids": [r["id"] for r in rows],
            "methods": ["classical"], "timeout_s_per_task": timeout}
    atomic_json(out/"meta.json", meta)
    write_jsonl(out/"rows.jsonl", rows)
    return write_report(out, meta, rows)
