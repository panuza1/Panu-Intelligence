"""Prospective GSM8K sample. No generated code or answer feedback."""
import argparse
import ast
from dataclasses import asdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
import operator
from pathlib import Path
import random
import re
import statistics
import tempfile
import time

from .aime26 import fetch
from .audit import Offline
from .benchmark import atomic_json, read_json, records_summary
from .results import paired
from .study import SharedDraws, client, CONFIG
from .tasks import digest, final_answer, import_gsm, load, number, correct, read_jsonl, write_jsonl

SOURCE = "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl"
EXPECTED = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
DATA = Path("data/gsm-sample.jsonl")
OUT = Path("evidence/rtx/transfer")
OPS = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul, ast.Div:operator.truediv}


def calculate(expr):
    expr = expr.strip()
    if len(expr) > 256 or not re.fullmatch(r"[0-9 .()+*/-]+", expr):
        raise ValueError("Invalid expression")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int,float):
            literal = ast.get_source_segment(expr, node)
            if len(literal) > 24:
                raise ValueError("Literal too large")
            return Fraction(literal)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd,ast.USub)):
            return visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.left),visit(node.right))
        raise ValueError("Unsupported arithmetic")

    return str(visit(ast.parse(expr, mode="eval").body))


def select(response, method):
    try:
        if method == "number":
            return str(number(response))
        if response.count("=") != 1:
            return ""
        lhs, rhs = response.split("=")
        return calculate(lhs) if method == "calculator" else str(number(rhs))
    except (ValueError, ZeroDivisionError, OverflowError, SyntaxError, RecursionError):
        return ""


def prompt(problem, mode):
    instruction = ("Give only the numeric answer. Format: FINAL: <number>" if mode == "number" else
                   "Write one arithmetic expression that solves the whole problem, then its numeric result. "
                   "Use only numbers, parentheses and + - * / in the expression. Use exactly one equals sign. "
                   "Format: FINAL: <expression> = <number>")
    return f"{problem.question.removesuffix('Return a single number.').strip()}\n{instruction}\n" \
           "Respond in one line starting with FINAL: and no units, markdown or explanation."


def prepare():
    path = Path("data/public/gsm8k.jsonl")
    fetch(path, SOURCE)
    if digest(path) != EXPECTED:
        raise ValueError("GSM8K source mismatch")
    with tempfile.TemporaryDirectory() as td:
        full = Path(td)/"all.jsonl"
        import_gsm(path, full)
        items = load(full)
    if len(items) != 1319:
        raise ValueError("Expected complete test file")
    sample = random.Random(20261229).sample(items, 200)
    if len({i.problem.question for i in sample}) != len(sample):
        raise ValueError("Duplicate question")
    write_jsonl(DATA,[asdict(i) for i in sample])


def plan():
    return dict(url=SOURCE, sha256=EXPECTED, selected=digest(DATA), config=CONFIG,
                ids=[i.problem.id for i in load(DATA)],
                files={p.as_posix():digest(p) for p in [Path("docs/TRANSFER.md"), *[
                    Path("panu")/(f+".py") for f in
                    ("transfer","study","backend","engine","tasks","benchmark","gpu","results")]]})


def collect(items, backend):
    for n, item in enumerate(items):
        p = item.problem
        key = int.from_bytes(hashlib.sha256(f"42:{p.id}".encode()).digest()[:4], "big") % 2**31
        seed = random.Random(key).randrange(2**31)
        modes = ["number","equation"]
        random.Random(key).shuffle(modes)
        for mode in modes:
            draw = backend.ask(prompt(p,mode), 96, seed, .7)
            line = final_answer(draw.text)
            for method in (["number"] if mode == "number" else ["rhs","calculator"]):
                start = time.perf_counter()
                answer = select(line,method)
                elapsed = time.perf_counter()-start
                yield dict(id=p.id, family=p.family, difficulty=3, method=method, seed=seed,
                           correct=correct(item,answer), answer=answer, candidate=line, calls=1,
                           completion_tokens=draw.completion_tokens, prompt_tokens=draw.prompt_tokens,
                           finish_reason=draw.finish_reason, selection_s=elapsed, seconds=draw.seconds+elapsed)
        if (n+1)%25==0:
            print(n+1,"items",flush=True)


def summarize(rows, ledger):
    summary = {k:v["overall"] for k,v in records_summary(rows).items()}
    scores = {}
    for m in summary:
        rs = [r for r in rows if r["method"]==m]
        scores[m] = {(r["id"],42):int(r["correct"]) for r in rs}
        if len(scores[m])!=200 or len(rs)!=200:
            raise ValueError("Missing or duplicate rows")
        summary[m].update(invalid=sum(not r["answer"] for r in rs),
                          length_stops=sum(r["finish_reason"]=="length" for r in rs),
                          mean_selection_s=statistics.mean(r["selection_s"] for r in rs))
    contrasts = {}
    for a,b in [("calculator","rhs"),("calculator","number"),("rhs","number")]:
        stats = paired(scores[a],scores[b])
        w,l = stats["positive_puzzles"], stats["negative_puzzles"]
        stats["sign_test_two_sided"] = min(1,2*sum(math.comb(w+l,j) for j in range(min(w,l)+1))/2**(w+l))
        contrasts[f"{a}-{b}"] = stats
    if len(ledger)!=400 or len({x["key"] for x in ledger}) != 400:
        raise ValueError("Unexpected physical call count")
    return dict(summary=summary,contrasts=contrasts,
                physical=dict(calls=len(ledger), prompt_tokens=sum(r["prompt_tokens"] for r in ledger),
                              completion_tokens=sum(r["completion_tokens"] for r in ledger),
                              seconds=sum(r["seconds"] for r in ledger),
                              median_decode_tps=statistics.median(r["timings"]["predicted_per_second"] for r in ledger)))


def run(out, stage):
    if stage == "prepare":
        prepare()
        return
    lock = out/"freeze.json"
    if stage == "freeze":
        out.mkdir(exist_ok=True,parents=True)
        if lock.exists():
            raise FileExistsError(lock)
        atomic_json(lock,dict(utc=datetime.now(timezone.utc).isoformat(), plan=plan()))
        return
    frozen = read_json(lock)["plan"]
    # The first archive predates the JSON seed-key correction in the replay check.
    # Bind the offline-only reader to both versions, without relaxing live checks.
    if stage=="replay" and (out/"replay_lock.json").exists():
        migration = read_json(out/"replay_lock.json")
        if (migration["freeze_sha256"] != digest(lock) or
                digest(out/"transfer.py.txt") != frozen["files"]["panu/transfer.py"]):
            raise ValueError("Archived transfer source mismatch")
        frozen["files"]["panu/transfer.py"] = migration["reader_sha256"]
    if plan()!=frozen:
        raise ValueError("Transfer plan changed")
    ledger = out/"requests.jsonl"
    if stage=="replay" and (not ledger.exists() or not ledger.read_bytes().endswith(b"\n")):
        raise ValueError("Invalid transfer ledger")
    backend = client(out) if stage=="test" else SharedDraws(Offline(), ledger, CONFIG)
    rows = list(collect(load(DATA),backend))
    path = out/"rows.jsonl"
    if stage=="replay" or path.exists():
        previous = read_jsonl(path)
        def stable(r):
            return {k:v for k,v in r.items() if k not in ("selection_s","seconds")}
        if list(map(stable,rows))!=list(map(stable,previous)):
            raise ValueError("Transfer replay mismatch")
        for a,b in zip(rows,previous):
            if abs((a["seconds"]-a["selection_s"])-(b["seconds"]-b["selection_s"]))>1e-9:
                raise ValueError("Transfer timing mismatch")
        rows = previous
    else:
        write_jsonl(path,rows)
    results = summarize(rows,read_jsonl(ledger))
    if stage=="test":
        atomic_json(out/"summary.json",results)
    elif read_json(out/"summary.json") != json.loads(json.dumps(results,allow_nan=False)):
        raise ValueError("Summary mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","freeze","test","replay"])
    parser.add_argument("--out",type=Path,default=OUT)
    args = parser.parse_args()
    run(args.out,args.stage)
