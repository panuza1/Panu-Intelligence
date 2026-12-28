"""AIME 2026 single-pass stress test. No answer-dependent prompting or retries."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from urllib.request import urlopen

from .benchmark import atomic_json, read_json, run_benchmark
from .engine import Policy, Settings
from .gpu import MODEL
from .study import client, CONFIG
from .tasks import digest, Item, Problem, write_jsonl

DATA = Path("data/aime26.jsonl")
SOURCE = "https://huggingface.co/datasets/MathArena/aime_2026/resolve/d61f486805306e6e6b5913504c07763a99e1b112/data/train-00000-of-00001.parquet"
EXPECTED = "ae72853349a46c5f08666feb42db2d09fb4ac4fd4768c726b29702df21c7768e"
BOARD = "https://matharena.ai/competition_tables/aime--aime_2026"
SETTINGS = Settings(640, 1, .7, 42)
OUT = Path("evidence/rtx/aime26")


def fetch(path, url):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(url, timeout=90) as response:
            path.write_bytes(response.read())


def prepare():
    import pyarrow.parquet as pq
    path = Path("data/public/aime26.parquet")
    fetch(path, SOURCE)
    if digest(path) != EXPECTED:
        raise ValueError("AIME file digest mismatch")
    rows = pq.read_table(path).to_pylist()
    if ([r["problem_idx"] for r in rows] != list(range(1,31)) or
            len(set(r["problem"] for r in rows)) != 30):
        raise ValueError("Expected the complete two exams")
    items = []
    for r in rows:
        if type(r["answer"]) is not int or not 0 <= r["answer"] <= 999:
            raise ValueError("Invalid AIME label")
        public = r["problem"] + ("\nUse concise reasoning, at most 150 words. Reserve space for the final answer. "
                                 "End with a line FINAL: followed by the integer alone, without LaTeX.")
        items.append(asdict(Item(Problem(f"aime26-{r['problem_idx']:02}", "wordmath", 3, public, {}),
                                 str(r["answer"]))))
    write_jsonl(DATA, items)


def board_snapshot(out):
    """Store a small provenance extract, with no test labels or model traces."""
    path = Path("data/public/board.json")
    fetch(path, BOARD)
    table = read_json(path)["problem_table"]
    row, = [r for r in table.split("</tr>") if 'data-config="openai/gpt-52-high"' in r]
    fields = re.sub(r"\s+", " ", re.sub("<[^>]*>", "", row)).strip()
    columns = re.findall(r'class="problem ([^"]+)"\s*data-competition-key="aime--aime_2026"\s*data-problem-name="(\d+)"', row)
    if [int(n) for _, n in columns] != list(range(1,31)) or 'data-predicted="no"' not in row:
        raise ValueError("Unexpected leaderboard format or imputed score")
    atomic_json(out, dict(url=BOARD, retrieved_utc=datetime.now(timezone.utc).isoformat(),
                          sha256=digest(path), model="openai/gpt-52-high", reported=fields,
                          score_cell_classes=dict((k, v) for v,k in columns), observed=True))


def plan():
    return dict(data_sha256=digest(DATA), source=SOURCE, parquet_sha256=EXPECTED,
                settings=asdict(SETTINGS), config=CONFIG,
                files={str(p):digest(p) for p in [Path("docs/PROTOCOL.md"), *[
                    Path("panu")/(f+".py") for f in
                    ("aime26","study","gpu","tasks","engine","benchmark","backend")]]})


def run(out, stage):
    if stage == "prepare":
        prepare()
    elif stage == "freeze":
        out.mkdir(parents=True, exist_ok=True)
        if (out/"freeze.json").exists():
            raise FileExistsError(out/"freeze.json")
        atomic_json(out/"freeze.json", dict(utc=datetime.now(timezone.utc).isoformat(), plan=plan()))
    elif stage == "board":
        board_snapshot(out/"board.json")
    elif stage == "test":
        if read_json(out/"freeze.json")["plan"] != plan():
            raise ValueError("AIME inputs or implementation changed")
        run_benchmark(DATA, out/"single", client(out), MODEL, ["long"], SETTINGS, Policy(), CONFIG)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare","freeze","test","board"])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.out, args.stage)
