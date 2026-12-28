"""Score completed draws offline, with labels accessible only in this module and the builder."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
import math
import random
import statistics as st
import time

from panu.benchmark import atomic_json, read_json
from panu.tasks import read_jsonl, write_jsonl
from panu.transfer import select
from .data import DATA,OUT,public
from .run import run
from .solver import execute
from .translator import cascade


def replay(root):
    inputs={t.uid:t.question for t in public()}
    ledger={}
    outputs=defaultdict(dict)
    for phase in ("native","base","translate"):
        for draw in read_jsonl(root/(phase+".jsonl")):
            if draw["id"] in ledger:
                raise ValueError("Duplicate request identity")
            ledger[draw["id"]]=draw
        for method,item in run(phase,root,offline=True):
            first=ledger[item["draws"][0]] if "draws" in item else item
            key=first["uid"],first["rep"]
            if method in outputs[key]:
                raise ValueError("Duplicate method")
            outputs[key][method]=item
    results=[]
    audit=set(read_json(DATA/"audit.json"))
    if len(audit)!=24 or set(outputs)!=({(k,73) for k in inputs}|{(k,151) for k in audit}):
        raise ValueError("Incomplete set of requests")
    for (uid,rep),methods in outputs.items():
        expected={"direct256","equation","program","projected","take_revision","diag_adaptive","adaptive"}
        if uid in audit and rep==73:
            expected|={"native256","native1536","direct96"}
        if uid.startswith("gsm-") and rep==73:
            expected.add("compact96")
        if set(methods)!=expected:
            raise ValueError((uid,rep,set(methods)^expected))
        q=inputs[uid]
        eq=methods["equation"]
        methods["cascade"]=cascade(q,eq,methods["projected"])
        methods["rhs"]=eq
        for method,item in methods.items():
            draws=[ledger[i] for i in item["draws"]] if "draws" in item else [item]
            if any((d["uid"],d["rep"])!=(uid,rep) for d in draws):
                raise ValueError("Mixed item identities")
            if sum(d["generated"] for d in draws)>(1536 if method=="native1536" else 256):
                raise ValueError("Budget overrun")
            if method in ("equation","rhs"):
                start=time.perf_counter()
                answer=select(item["candidate"],"calculator" if method=="equation" else "rhs")
                source="?"+item["candidate"].split("=")[0].strip() if answer and method=="equation" else ""
                cpu=time.perf_counter()-start
            else:
                answer=item["answer"]
                source=item.get("source","")
                cpu=item.get("seconds_cpu",0)
            results.append(dict(uid=uid,rep=rep,method=method,answer=answer,source=source,
                issue_count=len(item.get("issues",[])),error=item.get("error",""),
                route=item.get("route",""),strict=item.get("strict",""),
                selected=item.get("selected",""),draws=[r["id"] for r in draws],
                prompt=sum(r["prompt"] for r in draws),generated=sum(r["generated"] for r in draws),
                http_s=sum(r["seconds"] for r in draws),cpu_s=cpu,
                length=any(r["finish"]=="length" for r in draws),
                no_visible=all(not r["visible_chars"] for r in draws),
                reasoning=any(r["reasoning_chars"]>0 for r in draws)))
    return sorted(results,key=lambda r:(r["uid"],r["rep"],r["method"]))


def score(rows):
    keys=read_json(DATA/"key.json")
    questions={t.uid:t.question for t in public()}
    for r in rows:
        label=keys[r["uid"]]
        r["group"]=label["group"]
        r["suite"]=r["group"].rstrip("0123456789")
        r["correct"]=r["answer"]==label["answer"]
        r["strict_correct"]=r["strict"]==label["answer"]
        if r["suite"]=="fresh" and r["method"] in (
                "equation","program","projected","diag_adaptive","adaptive","take_revision","cascade"):
            # Rebind explicit numerical mentions by position; derived constants stay fixed.
            q=questions[r["uid"]]
            src=r["source"]
            matches=execute(src,q)["answer"]==r["answer"] and bool(r["answer"])
            r["probe_answers"]=[execute(src,q,p["values"])["answer"] if matches else ""
                                for p in label["probes"]]
            r["probe_hits"]=sum(p["answer"]==a for p,a in zip(label["probes"],r["probe_answers"],strict=True))
            r["robust"]=r["correct"] and r["probe_hits"]==3
    return rows


def stats(rs):
    n=len(rs)
    hits=sum(r["correct"] for r in rs)
    p=hits/n
    z=1.959964
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    def mean(k):
        return st.mean(r[k] for r in rs)
    result=dict(n=n,correct=hits,accuracy=p,wilson95=[max(0,min(1,(p+z*z/(2*n)+s*half)/(1+z*z/n)))
                                                   for s in (-1,1)],
        invalid=sum(not r["answer"] for r in rs),length=sum(r["length"] for r in rs),
        length_no_answer=sum(r["length"] and not r["answer"] for r in rs),
        no_visible=sum(r["no_visible"] for r in rs),reasoning=sum(r["reasoning"] for r in rs),
        strict_correct=sum(r["strict_correct"] for r in rs),
        formats=dict(Counter(r["route"] for r in rs if r["route"])),
        calls=st.mean(len(r["draws"]) for r in rs),input=mean("prompt"),output=mean("generated"),
        mean_total=mean("prompt")+mean("generated"),mean_s=mean("http_s"),cpu_ms=mean("cpu_s")*1000,
        p95_s=sorted(r["http_s"] for r in rs)[math.ceil(.95*n)-1],
        solves_per_1k_output=1000*p/mean("generated"),
        solves_per_1k_total=1000*p/(mean("prompt")+mean("generated")))
    if all("robust" in r for r in rs):
        result.update(robust=sum(r["robust"] for r in rs),probe_hits=sum(r["probe_hits"] for r in rs))
    return result


def paired(x,y,key="correct"):
    left,right=({r["uid"]:r for r in rs} for rs in (x,y))
    if not left or left.keys()!=right.keys() or len(left)!=len(x) or len(right)!=len(y):
        raise ValueError("Invalid pair")
    diffs=[]
    delta_cpu=[]
    delta_cost=[]
    groups=defaultdict(list)
    for uid in sorted(left):
        l,r=left[uid],right[uid]
        d=int(l[key])-int(r[key])
        diffs.append(d)
        delta_cpu.append(l["http_s"]-r["http_s"])
        delta_cost.append(l["generated"]-r["generated"])
        groups[l["group"]].append(d)
    def interval(values):
        rng=random.Random(813)
        n=len(values)
        res=sorted(sum(rng.choices(values,k=n))/n for _ in range(10000))
        return [res[250],res[9749]]
    w,v=diffs.count(1),diffs.count(-1)
    sign=min(1,2*sum(math.comb(w+v,i) for i in range(min(w,v)+1))/2**(w+v))
    result=dict(n=len(x),delta=st.mean(diffs),wins=w,losses=v,
                bootstrap95=interval(diffs),mcnemar_exact=sign,
                http_s_delta=st.mean(delta_cpu),output_delta=st.mean(delta_cost))
    if len(groups)==6 and all(k.startswith("fresh") for k in groups):
        result["template_bootstrap95"]=interval([st.mean(vs) for vs in groups.values()])
    return result


def summarize(rows):
    audit=set(read_json(DATA/"audit.json"))
    sections={}
    for suite in ("gsm","math","fresh","audit","repeat"):
        subset=[r for r in rows if (suite in ("audit","repeat") and r["uid"] in audit or r["suite"]==suite)
                and r["rep"]==(151 if suite=="repeat" else 73)
                and (suite=="audit" or r["method"] not in ("direct96","native256","native1536"))]
        methods=defaultdict(list)
        for r in subset:
            if suite in ("audit","repeat") and r["method"]=="compact96":
                continue
            methods[r["method"]].append(r)
        contrasts={}
        pairs=[("adaptive","equation"),("adaptive","direct256"),("adaptive","program"),
               ("adaptive","diag_adaptive"),("diag_adaptive","equation"),("diag_adaptive","program"),
               ("diag_adaptive","take_revision"),("program","equation"),("adaptive","take_revision"),
               ("cascade","adaptive"),("cascade","equation"),("equation","rhs"),("projected","program")]
        if suite=="gsm":
            pairs.append(("direct256","compact96"))
        if suite=="audit":
            pairs+=[("native1536","native256"),("native256","direct256"),
                    ("native1536","direct256"),("direct256","direct96"),("adaptive","native1536")]
        for a,b in pairs:
            contrasts[a+"-"+b]=paired(methods[a],methods[b])
            if suite=="fresh" and a in ("adaptive","diag_adaptive","program","cascade") and b in ("equation","program","diag_adaptive","adaptive"):
                contrasts["robust_"+a+"-"+b]=paired(methods[a],methods[b],"robust")
        sections[suite]=dict(metrics={k:stats(v) for k,v in methods.items()},contrasts=contrasts)
    cells=defaultdict(list)
    for r in rows:
        if r["rep"]==73:
            cells[(r["group"],r["method"])].append(r)
    sections["subgroups"]={g+"/"+m:stats(rs) for (g,m),rs in cells.items()}
    return sections


def measure(root,save=False):
    path=root/"scored.jsonl"
    results=score(replay(root))
    if path.exists():
        old=read_jsonl(path)
        for a,b in zip(results,old,strict=True):
            a["cpu_s"]=b["cpu_s"]
            if a!=b:
                raise ValueError(f"Replay mismatch {a['uid']} {a['method']}")
    elif save:
        write_jsonl(path,results)
    else:
        raise FileNotFoundError("Supply --save for a fresh run")
    summary=summarize(results)
    file=root/"analysis.json"
    if file.exists():
        if read_json(file)!=summary:
            raise ValueError("Statistics differ from archived results")
    elif save:
        atomic_json(file,summary)
    else:
        raise FileNotFoundError(file)
    print(len(results),"verified decisions")
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=OUT)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    measure(args.root,args.save)
