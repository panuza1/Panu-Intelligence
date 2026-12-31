"""Check the original and extended OR-Library certificates independently of wall-clock cutoffs."""
from pathlib import Path
import json

from stage7.external import instances
from stage7.ir import execute


def validate(primary, retry):
    rows = {r["uid"]:r for r in primary}
    pending = {u for u,r in rows.items() if "unresolved" in r}
    if len(rows) != len(primary) or len(retry) != len(pending) or {r["uid"] for r in retry} != pending:
        raise ValueError("Overlapping or incomplete longer runs")
    rows.update({r["uid"]:r for r in retry})
    tied = different = 0
    for uid, ir, value, kind in instances():
        record = rows.pop(uid)
        chosen = record["selected"]
        if (sorted(set(chosen)) != chosen
                or any(type(i) is not int or not 0 <= i < len(ir["values"]) for i in chosen)):
            raise ValueError(uid)
        if (record["kind"] != kind or record["reference"] != value or record["answer"] != value
                or sum(ir["values"][i] for i in chosen) != value
                or any(sum(r[i] for i in chosen) > c for r,c in zip(ir["rows"],ir["caps"]))):
            raise ValueError(f"Original solution mismatch: {uid}")
        if execute({**ir,"rows":ir["rows"][:1],"caps":ir["caps"][:1]})["answer"] != record["projected"]:
            raise ValueError(f"DP mismatch: {uid}")
        if record["separation"]:
            x = record["separation"]["witness"]
            if len(x) != len(ir["values"]) or any(type(i) is not int or i not in (0,1) for i in x):
                raise ValueError(uid)
            residuals = [sum(a*b for a,b in zip(row,x))-limit for row,limit in zip(ir["rows"],ir["caps"])]
            if (max(residuals[1:])>0 or residuals[0]<=0 or record["separation"]["excess"] != residuals[0]):
                raise ValueError(f"Bad counterexample: {uid}")
            different += 1
            tied += record["relaxed"] == value
    if rows or len(primary) != 76 or (different,tied) != (75,25):
        raise ValueError("Aggregate mismatch")
    print("76 original witnesses, 76 first-row DP values, 75 separating witnesses, 25 objective ties")


if __name__ == "__main__":
    def load(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))
    primary = load("evidence/stage7/primary.json")
    extended = load("evidence/stage7b/longer.json")
    validate(primary["or_library"]["rows"], extended["rows"])
    for name in ("repeat","results"):
        replica = load(f"evidence/stage7/{name}.json")
        for key in ("frontier","replay","hybrid","nl4opt"):
            if replica[key] != primary[key]:
                raise ValueError(f"Replay mismatch: {name} {key}")
        complete = {r["uid"]:r for r in primary["or_library"]["rows"] + extended["rows"]}
        rows = replica["or_library"]["rows"]
        if len(rows)!=76 or {r["uid"] for r in rows} != set(complete):
            raise ValueError("Missing or duplicate replica IDs")
        for r in rows:
            if "unresolved" in r:
                continue
            for field in ("answer","projected","relaxed"):
                if r[field] != complete[r["uid"]][field]:
                    raise ValueError(f"Disagreement: {name} {r['uid']} {field}")
        print(name, sum("unresolved" not in r for r in rows), "completed within budget")
