"""Derive error counts, campaign totals, and a paired-effects figure from archived records."""
import argparse
from collections import Counter
import math
from pathlib import Path
from xml.sax.saxutils import escape

from .benchmark import atomic_json, read_json
from .game24 import DATA
from .results import baseline_rows, SEEDS
from .tasks import load, number, read_jsonl, _expression


def forest(stats, out):
    series = [("adaptive-long","Adaptive − direct"),
              ("adaptive-verified","Adaptive − fixed verification"),
              ("verified-majority","Fixed verification − voting"),
              ("verified-long","Fixed verification − direct"),
              ("adaptive-no_verify","Adaptive − no verification"),
              ("adaptive-no_repair","Adaptive − no repair"),
              ("hybrid_3-coverage_3","Qwen grouping − CPU ranking¹")]
    def x(v):
        return 566 + v*24
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="470" viewBox="0 0 960 470" role="img">',
           '<title>Game of 24 differences in accuracy with 95% paired intervals</title>',
           '<rect width="960" height="470" fill="#fbfcfe" rx="12"/>',
           '<g font-family="Segoe UI,Arial,sans-serif" fill="#182c45" font-size="16">',
           '<text x="25" y="35" font-size="23" font-weight="700">Game of 24  /  Paired accuracy differences</text>',
           '<text x="25" y="62" fill="#40576e">Percentage points across 100 puzzles and three seeds. Positive values favor the first method.</text>',
           '<text x="931" y="99" text-anchor="end" font-weight="600">Estimate [95% interval]</text>']
    for val in (-8,-6,-4,-2,0,2,4,6):
        col="#54677c" if val==0 else "#dde3eb"
        svg.append(f'<path d="M{x(val)} 109 V389" stroke="{col}" />')
        svg.append(f'<text x="{x(val)}" y="97" fill="#53687c" text-anchor="middle">{val}</text>')
    for i,(k,label) in enumerate(series):
        row=stats[k]
        y=129+i*40
        d,lo,hi=[v*100 for v in (row["delta"],*row["bootstrap95"])]
        color=("#204d99" if i==0 else "#00796e" if lo>0 or hi<0 else "#546779")
        label=escape(label)
        svg += [f'<text x="25" y="{y+5}" font-weight="{700 if i==0 else 400}">{label}</text>',
                f'<path d="M{x(lo)} {y} H{x(hi)} M{x(lo)} {y-5} v10 M{x(hi)} {y-5} v10" stroke="{color}" stroke-width="2.6"/>',
                f'<circle cx="{x(d)}" cy="{y}" r="5.3" fill="{color}"/>',
                f'<text x="931" y="{y+5}" text-anchor="end" font-variant-numeric="tabular-nums">{d:+.1f} [{lo:.1f}, {hi:.1f}]</text>']
    svg += ['<path d="M25 397 H934" stroke="#c9d3df"/>',
            '<text x="25" y="424" font-size="15" fill="#40576e">The first row is the primary test. Intervals resample puzzles 10,000 times and keep all three seeds together.</text>',
            '<text x="25" y="448" font-size="15" fill="#40576e">¹ Both arms search up to three groupings. The Qwen arm puts a usable model suggestion first.</text>',
            '</g></svg>']
    out.write_text("\n".join(svg),encoding="utf-8")


def generate(root, figure):
    game = root/"game24"
    summary = read_json(game/"analysis.json")
    forest(summary["contrasts"], figure)
    items = {i.problem.id:i for i in load(DATA/"test.jsonl")}
    counts = Counter()
    diversity = Counter()
    for r in baseline_rows(game,SEEDS):
        if r["method"]=="long":
            try:
                val=_expression(r["answer"],items[r["id"]].problem.data["numbers"])
                counts["valid" if val==24 else "wrong_value"]+=1
            except (ZeroDivisionError, SyntaxError, ValueError, TypeError, RecursionError, OverflowError):
                counts["invalid"]+=1
        elif r["method"]=="verified":
            diversity[len(set(a["answer"] for a in r["attempts"]))]+=1
    telemetry=read_json(root/"telemetry.json")
    total={k:sum(x[k] for x in telemetry.values()) for k in ("calls","prompt_tokens","completion_tokens","workload_s")}
    total.update({k:max(x[k] for x in telemetry.values()) for k in ("peak_MiB","peak_C")})
    rows=read_jsonl(root/"aime26/single/rows.jsonl")
    nums=[]
    for r in rows:
        try:
            nums.append(number(r["answer"]))
        except (ValueError,ZeroDivisionError):
            pass
    n=len(rows)
    p=sum(r["correct"] for r in rows)/n
    z=1.959964
    span=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    ci=[max(0,min(1,(p+z*z/(2*n)+s*span)/(1+z*z/n))) for s in (-1,1)]
    result=dict(physical_totals=total, direct=counts, unique_per_fixed_draw_set=diversity,
                aime=dict(n=n,accuracy=p,wilson95=ci,missing=sum(not r["answer"] for r in rows),
                          numeric=len(nums),out_of_range=sum(not 0<=x<=999 for x in nums),
                          length=sum(r["attempts"][0]["finish_reason"]=="length" for r in rows)))
    atomic_json(root/"diagnostics.json",result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("evidence/rtx"))
    parser.add_argument("--figure",type=Path,default=Path("docs/effects.svg"))
    args=parser.parse_args()
    print(generate(args.root,args.figure))
