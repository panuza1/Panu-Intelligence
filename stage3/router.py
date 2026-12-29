"""Calibrated routing and evidence-constrained resolution of complementary answers."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import sys

from panu.benchmark import read_json
from panu.tasks import read_jsonl
from semantics.run import direct
from semantics.solver import execute
from semantics.translator import extract,translate
from stage2.cm_nsv import majority_vote
from stage3.client import Client
from stage3.data import DATA,ROOT
from stage3.freeze import lock

THRESHOLD=.88
PRIOR_WEIGHT=12


def stratum(q):
    flags=(
        r"(?:cost|sold|bought).{0,120}(?:each|per).{0,100}(?:receipts|together|in all|total)",
        r"(?:moved|transferred).{0,100}(?:times as many|twice as many)",
        r"(?:minimum|maximum|fewest|most) number of|how many \w+ can \w+ afford",
        r"(?:%|percent).{0,45}solution|solution.{0,45}(?:%|percent)",
        r"(?:speed).{0,95}(?:slower|faster).{0,130}(?:total distance)",
    )
    return "constraint" if any(re.search(expr,q,re.I|re.S) for expr in flags) else "general"


def relation(cot,sym):
    return "agree" if cot and cot==sym else "disagree" if cot and sym else "one_or_none"


def feature(method,row):
    if not row["answer"]:
        return "invalid"
    if method=="cot":
        return "short" if row["generated"]<100 else "extended"
    src=row["source"]
    return "constraints" if re.search(r"\b(?:minint|maxint)\(",src) or src.count("=")>=2 else "simple"


def calibration(exclude=()):
    pub=read_json(Path("data/stage2/s2a_public.json"))
    rows=read_jsonl(Path("evidence/stage2a/scored.jsonl"))
    buckets=defaultdict(lambda:[0,0])
    by_uid=defaultdict(dict)
    for row in rows:
        by_uid[row["uid"]][row["method"]]=row
    for uid,methods in by_uid.items():
        if uid in exclude:
            continue
        cot,sym=methods["direct256"],methods["dp_nsv"]
        rel=relation(cot["answer"],sym["answer"])
        s=stratum(pub[uid])
        for method,row in (("cot",cot),("symbol",sym)):
            f=feature(method,row)
            for key in ((method,"all","any"),(method,"all",rel),(method,s,"any"),(method,s,rel),
                        (method,"all",f),(method,s,f)):
                buckets[key][0]+=int(row["correct"])
                buckets[key][1]+=1
    return dict(buckets)


def probability(model,method,s,rel="any"):
    hits,n=model.get((method,s,rel),(0,0))
    global_hits,global_n=model.get((method,"all",rel),(0,0))
    if not global_n:
        global_hits,global_n=model.get((method,"all","any"),(0,0))
    prior=(global_hits+1)/(global_n+2)
    return (hits+PRIOR_WEIGHT*prior)/(n+PRIOR_WEIGHT)


def pack(answer,draws,route,confidence=None,source=""):
    return dict(answer=answer,draws=draws,route=route,confidence=confidence,source=source)


@dataclass(frozen=True)
class Item:
    uid:str
    question:str


class SymbolAdapter:
    """Call the frozen 256-token DP controller through the new request ledger."""
    def __init__(self,api):
        self.api=api

    def draw(self,task,rep,tag,prompt,cap,offset=0):
        message=[dict(role="user",content=prompt+" /no_think")]
        row=self.api.draw(task.uid,"symbol-"+tag,message,cap,seed(task.uid,offset+20))
        return {**row,"candidate":extract(row["visible"])}


def seed(uid,offset):
    return int.from_bytes(sha256(f"341:{uid}:{offset}".encode()).digest()[:4],"big")%2**31


def correction_prompt(q, model):
    return (
        "Re-read the story. Independently check the quantities and the requested target. "
        "The following equation may encode a different relationship. Correct that relationship if needed. "
        "Do all arithmetic symbolically and emit one line only, MODEL: equations; ?target. "
        "Use *, /, +, -, parentheses, and decimal literals. No Python code. "
        "Do not put a computed number alone after ?. Check units and direction of inequalities.\n\n"
        f"Story:\n{q}\n\nCandidate relations:\n{model[:540]}\n/no_think")


def evaluate(client,uid,q,model):
    messages=[dict(role="user", content=direct(q)+" /no_think")]
    cots=[client.draw(uid,f"cot{i}",messages,256,seed(uid,i)) for i in range(3)]
    cot=cots[0]
    direct_long=cot if cot["finish"]=="stop" and cot["generated"]<256 else client.draw(uid,"long",messages,768,seed(uid,0))
    rows=dict(translate(Item(uid,q),0,SymbolAdapter(client)))
    translated=rows["adaptive"]
    sym=translated["answer"]
    sc=majority_vote([d["answer"] for d in cots])
    sym_draws=[client.rows[k] for k in translated["draws"]]
    s=stratum(q)
    ca=cot["answer"]
    rel=relation(ca,sym)
    p0={k:probability(model,k,s) for k in ("cot","symbol")}
    p1={k:probability(model,k,s,rel) for k in p0}
    ans={"cot":ca,"symbol":sym}
    src={"cot":"","symbol":translated["source"]}
    charged={"cot":[cot],"symbol":sym_draws}
    first=max(p0,key=p0.get)
    winner=max(p1,key=lambda k:p1[k] if ans[k] else -1)
    pf=probability(model,first,s,feature(first,cot if first=="cot" else translated))
    initial=pack(ans[first],charged[first],first,pf if ans[first] else 0,src[first])
    both=charged[first]+charged["cot" if first=="symbol" else "symbol"]
    fixed=pack(ans[winner],both,rel+"_"+winner,p1[winner] if ans[winner] else 0,src[winner])
    def gate(threshold):
        return initial if ans[first] and pf>=threshold else fixed
    adaptive=gate(THRESHOLD)
    focused=adaptive
    blind=adaptive
    if adaptive is fixed and rel=="disagree":
        blind=pack(majority_vote([ca,sym,cots[1]["answer"]]),both+[cots[1]],"blind_vote")
        query=[dict(role="user",content=correction_prompt(q,translated["source"]))]
        corrected=client.draw(uid,"step-correction",query,256,seed(uid,31))
        expression=extract(corrected["visible"])
        result=execute(expression,q)
        proposed=result["answer"] if result.get("ops",0) or result.get("constraints",0) else ""
        if proposed in (ca,sym) and proposed:
            focused=pack(proposed,both+[corrected],"correction_supported",p1["cot" if ca==proposed else "symbol"],expression)
        else:
            focused=pack(adaptive["answer"],both+[corrected],"correction_retained",adaptive["confidence"],adaptive["source"])
    return dict(direct=pack(ca,[cot],"cot"),long=pack(direct_long["answer"],[direct_long],"long"),
                sc3=pack(sc,cots,"vote"),symbol=pack(sym,sym_draws,"symbol",source=src["symbol"]),
                static=initial,always_both=fixed,gate85=gate(.85),adaptive=adaptive,gate94=gate(.94),
                focused=focused,blind=blind)


def run(root=ROOT,offline=False):
    lock("router",root=root)
    model=calibration()
    client=Client(root/"router.jsonl",offline=offline)
    public=read_json(DATA/"public.json")
    ids=[uid for uid in public if uid.startswith(("gsm-","fresh3-"))]
    output={}
    for i,uid in enumerate(ids):
        output[uid]=evaluate(client,uid,public[uid],model)
        if not offline and ((i+1)%6==0 or i+1==len(ids)):
            print("router",i+1,len(ids),flush=True)
    if client.used!=set(client.rows):
        raise ValueError("Orphan router draw")
    return output


if __name__=="__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
