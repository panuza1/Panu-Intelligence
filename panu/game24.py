"""Pinned Game of 24 imports. Only the offline audit reads the GPT-4 logs."""
import csv
from dataclasses import asdict
from pathlib import Path
import json
from urllib.request import urlopen

from .benchmark import atomic_json
from .tasks import Item, Problem, correct, digest, load, write_jsonl

ROOT = "https://raw.githubusercontent.com/princeton-nlp/tree-of-thought-llm/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/"
CSV = "src/tot/data/24/24.csv"
IO = "naive_standard_sample_100"
TOT = "propose1_value3_greedy5"
HASH = {"24.csv": "b9f12b3e36d987a3c714c4cef17d89a137d7c59da26532fcfb93b4821d8111b5",
        IO+".json": "1147c5c0bd61d59ce7320bb11dd2b897f56cf19e1dade865bf4649f63173169d",
        TOT+".json": "e08f019024c99e83e540f8feec99acf619f30b0cf047278a03f62ff45888571b"}
DATA = Path("data/game24")


def fetch(name):
    path = Path("data/public")/name
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        rel = CSV if name == "24.csv" else f"logs/game24/gpt-4_0.7_{path.stem}_start900_end1000.json"
        with urlopen(ROOT+rel, timeout=90) as response:
            path.write_bytes(response.read())
    if digest(path) != HASH[name]:
        raise ValueError(f"Wrong digest for {path}")
    return path


def prepare():
    with fetch("24.csv").open(encoding="utf-8", newline="") as f:
        puzzles = list(csv.DictReader(f))
    seen = set()
    manifest = {"source": ROOT+CSV, "source_sha256": HASH["24.csv"], "sha256": {}}
    DATA.mkdir(exist_ok=True, parents=True)
    for split, ranks in [("dev", range(701, 721)), ("validation", range(801, 821)), ("test", range(901, 1001))]:
        items = []
        for rank in ranks:
            rec = puzzles[rank-1]
            nums = list(map(int, rec["Puzzles"].split()))
            key = tuple(sorted(nums))
            if int(rec["Rank"]) != rank or len(nums) != 4 or key in seen:
                raise ValueError("Misindexed or overlapping puzzle")
            seen.add(key)
            q = (f"Game of 24. Use each number in {nums} exactly once to make 24. "
                 "Return an arithmetic expression using only + - * / and parentheses.")
            p = Problem(f"g24-{rank:04}", "countdown", 3, q, {"numbers": nums, "target": 24})
            items.append(asdict(Item(p)))
        file = DATA/f"{split}.jsonl"
        write_jsonl(file, items)
        manifest["sha256"][split] = digest(file)
    atomic_json(DATA/"manifest.json", manifest)


def audit(out):
    """Independent rational rescore of final expressions under the Panu whitelist."""
    items = load(DATA/"test.jsonl")
    results = {}
    for tag, width in [(IO, 100), (TOT, 5)]:
        rows = json.loads(fetch(tag+".json").read_text(encoding="utf-8"))
        if [r["idx"] for r in rows] != list(range(900, 1000)):
            raise ValueError("Wrong GPT-4 puzzle indices")
        stats = []
        for item, row in zip(items, rows, strict=True):
            answers = [s.strip().split("\n")[-1].lower().replace("answer: ", "").split("=")[0].strip()
                       for s in row["ys"]]
            labels = row["accs"] if tag == IO else [x["r"] for x in row["infos"]]
            if len(answers) != width or len(labels) != width or int(item.problem.id[4:]) != row["idx"]+1:
                raise ValueError("Unexpected answer count or alignment")
            checked = [correct(item, a) for a in answers]
            stats.append(dict(id=item.problem.id, original=sum(labels), rechecked=sum(checked),
                              first=checked[0], any_pass=any(checked),
                              differences=sum(x != y for x, y in zip(labels, checked))))
        results[tag] = dict(hash=HASH[tag+".json"], source=ROOT+f"logs/game24/gpt-4_0.7_{tag}_start900_end1000.json",
                            reported_tokens={k:v for k,v in rows[-1]["usage_so_far"].items() if k.endswith("_tokens")},
                            width=width, rows=stats)
    atomic_json(out, results)


if __name__ == "__main__":
    prepare()
