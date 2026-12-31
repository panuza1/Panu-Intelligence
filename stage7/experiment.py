"""Frozen CPU campaign. Run in a fresh checkout with data prepared."""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import sys

import numpy
import scipy

from stage7.external import instances, PINS, require, ROOT
from stage7.ir import execute, separation, dot
from stage7.nl import experiment
from stage7.replay import archive, hybrid_replay
from stage7.verify import frozen, strict, frontier


def probe(uid, ir, reference, kind):
    n = len(ir["values"])
    row, *rest = ir["rows"]
    cap, *limits = ir["caps"]
    full = execute(ir)
    # Isolate backend parity on a one-resource projection, distinct from the published task.
    projection = {**ir, "rows": [row], "caps": [cap]}
    dp = execute(projection)
    cross = execute(projection, force_highs=True)
    if dp["backend"] != "dp" or dp["answer"] != cross["answer"] or dot(dp["witness"],row) > cap:
        raise ValueError(f"DP disagreement on {uid}")
    relaxed = {**ir, "rows": rest, "caps": limits}
    alt = execute(relaxed)
    witness = separation(relaxed, row, cap)
    if alt["answer"] < full["answer"] or (alt["answer"] > full["answer"] and witness is None):
        raise ValueError(f"Contradictory solve on {uid}")
    if witness:
        x = witness["witness"]
        if dot(x,row) <= cap or any(dot(x,r) > b for r,b in zip(rest,limits)):
            raise ValueError(f"Bad separation witness: {uid}")
    # Negative control. A row implied by doubling a retained constraint cannot be violated.
    if separation(relaxed, [2*v for v in rest[0]], 2*limits[0]) is not None:
        raise ValueError(f"False positive on {uid}")
    return dict(uid=uid, n=n, m=len(ir["rows"]), reference=reference, kind=kind, answer=full["answer"],
                selected=[i for i,v in enumerate(full["witness"]) if v],
                projected=dp["answer"], relaxed=alt["answer"], separation=witness)


def packing():
    rows = []
    for uid, ir, ref, kind in instances():
        try:
            result = probe(uid, ir, ref, kind)
        except RuntimeError as exc:
            result = dict(uid=uid, kind=kind, unresolved=str(exc))
        rows.append(result)
        print(f"OR-Library {len(rows)}/76 {uid}", flush=True)
    if len(rows) != 76 or len({r["uid"] for r in rows}) != 76:
        raise ValueError("Invalid OR-Library coverage")
    done = [r for r in rows if "unresolved" not in r]
    proven = [r for r in done if r["separation"]]
    comparisons = Counter((r["kind"] + "_" + ("equal" if r["answer"] == r["reference"] else
                          "above" if r["answer"] > r["reference"] else "below")) for r in done)
    return dict(n=len(rows), resolved=len(done), reference=dict(comparisons), dp_matches=len(done),
                controls_clean=len(done), changed_optimum=sum(r["relaxed"] != r["answer"] for r in done),
                proven_different=len(proven), hidden=sum(r["relaxed"] == r["answer"] for r in proven), rows=rows)


def run():
    commit = frozen()
    strict()
    for name, (_, digest) in PINS.items():
        require(ROOT/name, digest)
    results = dict(freeze=commit, python=sys.version.split()[0], platform=platform.system(),
                   numpy=numpy.__version__, scipy=scipy.__version__, model_calls=0,
                   frontier=frontier(), replay=archive(), hybrid=hybrid_replay())
    results["nl4opt"] = experiment("test")
    results["or_library"] = packing()
    if frozen() != commit:
        raise ValueError("Checkout changed during evaluation")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["dev", "run", "check"])
    args = parser.parse_args()
    if args.action == "dev":
        print(json.dumps(experiment("dev")["metrics"], indent=2))
    else:
        dest = Path("runs/stage7/results.json")
        if args.action == "run" and dest.exists():
            raise FileExistsError(dest)
        results = run()
        if args.action == "check":
            expected = json.loads(Path("evidence/stage7/results.json").read_text(encoding="utf-8"))
            # Compare all scientific outputs, excluding only runtime version metadata.
            for field in ("platform", "python", "scipy", "numpy"):
                expected.pop(field)
                results.pop(field)
            if expected != results:
                raise ValueError("Evidence mismatch")
            print("All scientific outputs reproduced")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("x", encoding="utf-8", newline="\n") as out:
                json.dump(results, out, indent=2, allow_nan=False)
                out.write("\n")
            print(dest)
