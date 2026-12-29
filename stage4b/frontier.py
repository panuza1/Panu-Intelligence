"""Independently rescore released MathArena GPT-5.2 (high) traces for the 9 untouched Stage 4B AIME 2025 items."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from panu.benchmark import atomic_json, read_json
from stage3.frontier import MODEL, read
from stage4b.data import DATA

OUT = Path("evidence/stage4b/contest/aime-rescore.json")


if __name__ == "__main__":
    key = read_json(DATA / "contest_key.json")
    ids = sorted(uid for uid, info in key.items() if info["group"] == "aime")
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda uid: read(uid, key), ids))
    records = [r for item in results for r in item["runs"]]
    out = dict(
        model=MODEL,
        verified_utc=datetime.now(timezone.utc).isoformat(),
        items=len(ids),
        draws=len(records),
        correct=sum(r["correct"] for r in records),
        matched=sum(r["answer"] == r["publisher_answer"] for r in records),
        results=results,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT, out)
    print({k: v for k, v in out.items() if k != "results"})
