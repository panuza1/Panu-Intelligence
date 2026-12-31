"""Exploratory OR-Library check. Ask for a separating witness before attempting any optimization."""
from collections import Counter
from pathlib import Path
import json
import math

from scipy.optimize import Bounds, LinearConstraint, milp

from stage7.external import instances
from stage7.ir import dot
from stage7.verify import clean, git


def find(rows, caps, demand, limit):
    n = len(demand)
    # Try packing items with the largest omitted-row load first.
    x = [0]*n
    used = [0]*len(caps)
    for i in sorted(range(n), key=lambda i: -demand[i]):
        new = [s + r[i] for s,r in zip(used, rows)]
        if all(v <= b for v,b in zip(new,caps)):
            x[i], used = 1,new
    source = "greedy"
    if dot(demand,x) <= limit:
        # Integrality turns strict violation into a one-unit lower bound.
        result = milp([0]*n, integrality=1, bounds=Bounds(0,1),
                      constraints=[LinearConstraint(rows,-math.inf,caps),
                                   LinearConstraint(demand,limit+1,math.inf)],
                      options={"time_limit": 5.0})
        if result.status != 0:
            return dict(outcome="infeasible_reported" if result.status==2 else "unknown")
        if any(min(abs(v),abs(v-1)) > 1e-6 for v in result.x):
            raise ValueError("Fractional solution")
        x,source = [round(float(v)) for v in result.x],"feasibility"
    if dot(demand,x)<=limit or any(dot(x,r)>b for r,b in zip(rows,caps)):
        raise ValueError("Invalid separating point")
    return dict(outcome=source, selected=[i for i,v in enumerate(x) if v], excess=dot(demand,x)-limit)


def run():
    clean()
    cases = {}
    for uid, problem, _, _ in instances():
        row, *rest = problem["rows"]
        limit, *caps = problem["caps"]
        case = find(rest,caps,row,limit)
        control = find(rest,caps,[2*v for v in rest[0]],2*caps[0])
        if "selected" in control:
            raise ValueError("Negative control failed")
        cases[uid] = dict(**case,control=control["outcome"])
    return dict(code=git("log","-1","--format=%H","--","scripts/stage7_separation.py"),
                outcomes=dict(Counter(x["outcome"] for x in cases.values())),
                controls=dict(Counter(x["control"] for x in cases.values())), cases=cases)


if __name__ == "__main__":
    result = run()
    path = Path("runs/separation.json")
    path.parent.mkdir(exist_ok=True)
    with path.open("x", encoding="utf-8",newline="\n") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(result["outcomes"],result["controls"])
