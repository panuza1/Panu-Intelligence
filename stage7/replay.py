"""Retrospective diagnostics only. Never write back to a frozen ledger."""
from collections import Counter
from pathlib import Path

from panu.benchmark import read_json
from panu.tasks import read_jsonl
from stage4b import fds_repair
from stage5 import parc, ood, hybrid, hybrid_gates
from stage5.ir import solve_finite
from stage7.semantic import repair, contract


def archive():
    studies = [
        ("4B", "stage4b/finite", fds_repair.run_nonthinking, "fds_repair", "stage4b/finite/scored"),
        ("5A", "stage5/test", parc.run_nt, "parc_full", "stage5/parc/test-scored"),
        ("5C", "stage5c/ood", ood.run_nt, "parc_cegar_ood", "stage5c/ood/ood-scored"),
    ]
    results = {}
    for label, prefix, replay, arm, file in studies:
        public = read_json(Path(f"data/{prefix}_public.json"))
        records = replay(offline=True)
        proposals = {u: repair(q, records[u][arm]["program"]) for u, q in public.items()}
        # Only after proposal generation do we read the evaluator.
        keys = read_json(Path(f"data/{prefix}_key.json"))
        scored = {r["uid"]: r["answer"] for r in read_jsonl(Path(f"evidence/{file}.jsonl")) if r["method"] == arm}
        if {u: v[arm]["answer"] for u, v in records.items()} != scored:
            raise ValueError(f"Archived replay drift: {label}")
        rows = []
        for u, report in sorted(proposals.items()):
            if report["status"] == "unsupported":
                continue
            ref = solve_finite(contract(public[u]))
            if ref["answer"] != keys[u]["answer"]:
                raise ValueError(f"Bad reference: {u}")
            program = records[u][arm]["program"]
            sol = solve_finite(program)
            rows.append(dict(uid=u, program=program, group=keys[u]["group"], original=scored[u],
                             gold=ref["answer"], reference_feasible=ref["feasible"],
                             candidate_feasible=None if sol["error"] else sol["feasible"], **report))
        results[label] = dict(method=arm, n=len(public), covered=len(rows),
                              original=sum(scored[u] == k["answer"] for u, k in keys.items()),
                              after=sum(proposals[u].get("answer", scored[u]) == k["answer"] for u, k in keys.items()),
                              verdicts=dict(Counter(r["status"] for r in rows)), rows=rows)
    return results


def hybrid_replay():
    summaries = {}
    for split, root, data, method in [
        ("test", hybrid.ROOT, hybrid.DATA, "parc_hybrid_fast"),
        ("fresh", hybrid_gates.FRESH_ROOT, hybrid_gates.FRESH_DATA, "hybrid_guarded"),
    ]:
        replay = hybrid_gates.eval_guards_offline(split, root, data)
        arm = "hybrid_base" if split == "test" else method
        archived = {r["uid"]: r["answer"] for r in read_jsonl(root/f"{split}-scored.jsonl") if r["method"] == method}
        if archived != {r["uid"]: r["answer"] for r in replay["rows"] if r["method"] == arm}:
            raise ValueError(f"Hybrid replay drift: {split}")
        summaries[split] = {m: v["correct"] for m,v in replay["sections"]["all"]["metrics"].items()}
    return summaries
