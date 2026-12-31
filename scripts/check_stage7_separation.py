"""Independently check all stored positive witnesses and look for single-row dominance proofs."""
from fractions import Fraction
from pathlib import Path
import json

from stage7.external import instances


def upper_bound(profits, weights, limit):
    # For any q >= 0: p*x <= q*b + sum(max(0, p_i-q*w_i)) when w*x <= b and x is binary.
    slopes = {Fraction(p,w) for p,w in zip(profits,weights) if w} | {Fraction(0)}
    return min((q*limit+sum(max(0,p-q*w) for p,w in zip(profits,weights)),q) for q in slopes)


if __name__ == "__main__":
    results = json.loads(Path("evidence/stage7b/separation.json").read_text(encoding="utf-8"))["cases"]
    verified = proofs = 0
    for uid, ir, _, _ in instances():
        row, *rest = ir["rows"]
        cap, *caps = ir["caps"]
        case = results.pop(uid)
        if "selected" in case:
            idx = case["selected"]
            if sorted(set(idx)) != idx or any(type(i) is not int or not 0 <= i < len(row) for i in idx):
                raise ValueError(uid)
            excess = sum(row[i] for i in idx) - cap
            if excess <= 0 or excess != case["excess"] or any(
                    sum(r[i] for i in idx)>b for r,b in zip(rest,caps)):
                raise ValueError(uid)
            verified += 1
        else:
            bound, multiplier, j = min((*upper_bound(row,r,b),j) for j,(r,b) in enumerate(zip(rest,caps),2))
            if bound >= cap+1:
                raise ValueError(f"No single-row proof for {uid}")
            print(f"{uid} row {j} multiplier {multiplier} gives bound {bound} below {cap+1}")
            proofs += 1
    if results or verified + proofs != 76:
        raise ValueError("Coverage mismatch")
    print(f"Verified {verified} strict counterexamples and {proofs} redundant rows using integers and fractions")
