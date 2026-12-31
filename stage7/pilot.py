"""Local RTX 3050 pilot. One frozen Qwen draw per document, then a paired, zero-token intervention."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

from panu.benchmark import read_json
from stage2.gpu import verify_session
from stage4b.gpu import launch
from stage5.parc import GrammarClient, seed_for
from stage7.bounds import extract, number
from stage7.nl import questions, score
from stage7.verify import frozen, strict

ROOT = Path("runs/stage7")
GRAMMAR = r'''root ::= "MODEL: " ("NONE" | pair (";" pair)*)
pair ::= (">=" | "<=" | "=") [0-9]+ ("." [0-9]+)? "%"?
'''
PROMPT = """Extract each explicit numeric constraint limit from the optimization problem.
Report its direction and limit, excluding coefficients, prices per unit and objectives.
Preserve percentages. Remove thousands separators. Use >= for a lower bound, <= for an upper
bound, = for an exact total. Repeat a pair for separate constraints. Use MODEL: NONE if empty.
Example: At least 12 boxes, with a budget of $250. MODEL: >=12;<=250
Problem:
"""


def parse(draw):
    text = draw["visible"].strip()
    if draw["finish"] != "stop" or not text.startswith("MODEL: "):
        return None
    if text == "MODEL: NONE":
        return Counter()
    items = Counter()
    for term in text[7:].split(";"):
        m = re.fullmatch(r"(>=|<=|=)([0-9]{1,12}(?:\.[0-9]{1,10})?%?)", term)
        if not m:
            return None
        items[m[1], number(m[2])] += 1
    return items


def project(raw, anchors):
    """Only a single unambiguous text mention may add or redirect a singleton bound."""
    out = raw.copy()
    for (op, val), count in anchors.items():
        if count != 1 or sum(v for (_, n), v in anchors.items() if n == val) != 1:
            continue
        existing = [p for p in raw if p[1] == val]
        if sum(raw[k] for k in existing) <= 1:
            for k in existing:
                del out[k]
            out[op, val] = 1
    return out


def draws(split, offline):
    directory = ROOT/split
    ledger = directory/"draws.jsonl"
    client = GrammarClient(ledger, offline=offline)
    public = questions(split)
    if split == "dev":
        public = dict(list(public.items())[:12])
    raw, projected, rules = {}, {}, {}
    invalid = []
    for uid, q in public.items():
        messages = [dict(role="user", content=PROMPT + q + "\n/no_think")]
        draw = client.draw(uid, "parc_limits", messages, 128, seed=seed_for(uid), grammar=GRAMMAR)
        parsed = parse(draw)
        if parsed is None:
            invalid.append(uid)
        raw[uid] = parsed or Counter()
        rules[uid] = extract(q)
        projected[uid] = project(raw[uid], rules[uid]) if parsed is not None else Counter()
    if client.used != set(client.rows):
        raise ValueError("Orphan draws")
    return dict(qwen=raw, projected=projected, rules=rules), invalid


def audit(split, commit):
    directory = ROOT/split
    meta = read_json(directory/"gpu/session.json")
    if read_json(directory/"request.json") != dict(freeze=commit, split=split):
        raise ValueError("Run was not bound to this freeze")
    log = (directory/"gpu/server.log").read_bytes()
    if b"failed to parse grammar" in log or b"CUDA0" not in log:
        raise ValueError("Grammar or CUDA failure")
    if "RTX 3050 Laptop" not in meta["gpu"] or "--offline" not in meta["flags"] or meta["peak_MiB"] > 4096:
        raise ValueError("Unqualified device or run")
    hardware = verify_session(directory/"gpu", directory/"draws.jsonl", native=False, ctx=8192)
    predictions, invalid = draws(split, offline=True)
    if hardware["calls"] != len(predictions["qwen"]):
        raise ValueError("Incomplete pilot")
    if split == "dev":
        if invalid or hardware["calls"] != 12:
            raise ValueError("Dev pilot must produce 12 complete, parseable records")
        result = dict(dev_records=12)
    else:
        result = score(split, predictions)
    return dict(freeze=commit, hardware=hardware, invalid=invalid, result=result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    commit = frozen()
    split = args.split
    directory = ROOT/split
    if args.worker:
        if read_json(directory/"request.json") != dict(freeze=commit, split=split):
            raise ValueError("Wrong pre-run record")
        draws(split, offline=False)
        return
    strict()
    device = subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],text=True)
    if not re.fullmatch(r"NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB", device.strip()):
        raise ValueError("Requires the single RTX 3050 Laptop GPU 4096 MiB")
    if split == "test":
        prior = read_json(ROOT/"dev/report.json")
        if prior != audit("dev", commit):
            raise ValueError("Unverified pilot")
    directory.mkdir(parents=True, exist_ok=False)
    (directory/"request.json").write_text(json.dumps(dict(freeze=commit, split=split)),encoding="utf-8")
    if launch(directory/"gpu", ["stage7.pilot", split, "--worker"]) != 0 or frozen() != commit:
        raise RuntimeError("Incomplete run")
    report = audit(split, commit)
    (directory/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(directory/"report.json")


if __name__ == "__main__":
    main()
