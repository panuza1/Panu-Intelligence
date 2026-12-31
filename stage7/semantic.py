"""Pointwise checks for bounded PARC models and narrow, source-grounded contracts."""
import ast
from itertools import product
from math import prod
import re

from stage5.ir import parse_finite, _fd_possible, _fd_bounds, solve_finite
from stage7.bounds import extract


def compare(reference, candidate):
    """Compare under declared positional correspondence, including objective on every feasible tuple."""
    try:
        models = [parse_finite(s) for s in (reference, candidate)]
    except (SyntaxError, ValueError, RecursionError):
        return dict(status="invalid")
    for _, constraints, _, _, goal, _ in models:
        terms = [t for left, _, right in constraints for t in (left, right)] + ([goal] if goal else [])
        if len(terms) > 80 or any(sum(isinstance(n, ast.Pow) for n in ast.walk(t)) > 2 for t in terms):
            return dict(status="unknown")
    (d, _, _, mode, _, _), (other, _, _, mode2, _, _) = models
    if mode != mode2 or len(d) != len(other):
        return dict(status="signature_mismatch")
    axes = [range(min(a, c), max(b, e)+1) for (a,b),(c,e) in zip(d.values(), other.values())]
    if prod(map(len, axes)) > 100_000:
        return dict(status="unknown")

    def value(model, point):
        domains, constraints, _, _, target, _ = model
        if any(not lo <= v <= hi for v, (lo, hi) in zip(point, domains.values())):
            return None
        env = {name: (v,v) for name, v in zip(domains, point)}
        if not all(_fd_possible(a, op, b, env) for a, op, b in constraints):
            return None
        return _fd_bounds(target, env)[0] if target else 1

    for point in product(*axes):
        a, b = (value(m, point) for m in models)
        if a != b:
            return dict(status="different", point=list(point), reference=a, candidate=b)
    return dict(status="equivalent")


def contract(question):
    """Three archived templates only. Never consult an item ID, split, answer or family label."""
    four = r"(\d+), (\d+), (\d+), and (\d+)"
    vendor = re.fullmatch(
        r"A lab must buy exactly (\d+) batches, split among vendors A, B, C and D\. "
        rf"Each vendor can supply from 0 up to {four} batches respectively\. "
        rf"One batch from each vendor contributes {four} usable samples and costs {four} credits respectively\. "
        r"Purchase at least (\d+) usable samples in total\. What is the minimum possible total cost\?", question)
    if vendor:
        n, *nums, limit = map(int, vendor.groups())
        def weighted(coeff):
            return "+".join(f"{v}*{x}" for v,x in zip(coeff, "abcd"))
        decl = ";".join(f"VAR {x} 0 {v}" for x,v in zip("abcd", nums[:4]))
        return f"{decl};a+b+c+d={n};{weighted(nums[4:8])}>={limit};MIN {weighted(nums[8:])}"
    jobs = re.fullmatch(
        r"Schedule four jobs with integer start times t1, t2, t3, t4 each from 0 to (\d+) inclusive\. "
        r"Job 1 takes (\d+) hours and must finish before Job 2 and Job 3 start \(t1 \+ \2 <= t2 and t1 \+ \2 <= t3\)\. "
        r"Job 2 takes (\d+) hours and Job 3 takes (\d+) hours, and both must finish before Job 4 starts "
        r"\(t2 \+ \3 <= t4 and t3 \+ \4 <= t4\)\. Also require t1 \+ t2 \+ t3 \+ t4 >= (\d+)\. "
        r"What is the minimum possible weighted start cost (\d+\*t1 \+ \d+\*t2 \+ \d+\*t3 \+ \d+\*t4)\?", question)
    if jobs:
        h, a, b, c, total, cost = jobs.groups()
        decl = ";".join(f"VAR t{i} 0 {h}" for i in range(1,5))
        return f"{decl};t1+{a}<=t2;t1+{a}<=t3;t2+{b}<=t4;t3+{c}<=t4;t1+t2+t3+t4>={total};MIN {cost}"
    graph = re.fullmatch(
        r"A graph has 5 vertices v1, v2, v3, v4, v5 with undirected edges "
        r"(\(v[1-5], v[1-5]\)(?:, \(v[1-5], v[1-5]\))*)\. "
        r"Assign each vertex an integer color from 1 to 3 inclusive such that adjacent vertices "
        r"have different colors and v1 != ([123])\. (?:How many valid proper colorings "
        r"\(v1, v2, v3, v4, v5\) exist\?|The coloring cost is "
        r"(\d+\*v1 \+ \d+\*v2 \+ \d+\*v3 \+ \d+\*v4 \+ \d+\*v5)\. "
        r"What is the minimum possible coloring cost\?)", question)
    if graph:
        decl = [f"VAR v{i} 1 3" for i in range(1,6)]
        edges = [f"{u}!={v}" for u,v in re.findall(r"(v\d), (v\d)", graph[1])]
        return ";".join(decl + [f"v1!={graph[2]}"] + edges + ["MIN "+graph[3] if graph[3] else "COUNT"])
    return None


def repair(question, program):
    """Change only a unique literal RHS equality supported by an explicit inequality and a full recheck."""
    reference = contract(question)
    if reference is None:
        return dict(status="unsupported")
    result = compare(reference, program)
    if result["status"] != "different":
        return result
    pairs = extract(question, "explicit")
    for (op, num), count in pairs.items():
        if op == "=" or count != 1 or not num.isdigit() or sum(n for (_,v),n in pairs.items() if v==num) != 1:
            continue
        pattern = rf"(?<![=<>!])==?\s*{num}\s*(?=;)"
        changed, edits = re.subn(pattern, op+num, program)
        if edits == 1 and compare(reference, changed)["status"] == "equivalent":
            answer = solve_finite(changed)["answer"]
            if answer:
                result.update(repaired=changed, answer=answer)
            break
    return result
