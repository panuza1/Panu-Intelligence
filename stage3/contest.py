"""Run a direct baseline and interactive versus unavailable-tool ablation."""
from hashlib import sha256
from pathlib import Path
import re
import sys

from panu.benchmark import read_json
from stage3.client import Client,ask
from stage3.data import ROOT,DATA
from stage3.freeze import lock
from stage3.math_tool import calculate

CAP=1024
STOP="</calc>"
TOOL="""Solve the problem using concise reasoning. You may use an exact calculator for a specific intermediate step.
Write <calc>command</calc> and pause immediately. A user message will return the result. Continue deriving the answer after that.
Commands: arithmetic with parentheses and ^, choose(n,k), fact(n), gcd(a,b), exact sqrt, roots(a,b,c) for ax^2+bx+c=0, or linear equations.
Example calls: <calc>choose(20,6)*7/13</calc> or <calc>x+y=12;2*x+3*y=26;?x</calc>.
Use at most two calls. End with a single line FINAL: followed by the exact number or fraction.
"""


def seed(uid):
    return int.from_bytes(sha256(uid.encode()).digest()[:4],"big") % (2**31)


def request(draw):
    """Server can strip the stop delimiter. Reject an unmatched opening on a length stop."""
    if draw["finish"]!="stop" or draw["answer"] or "<calc>" not in draw["visible"]:
        return ""
    tail=draw["visible"].rsplit("<calc>",1)[1].split(STOP,1)[0].strip()
    return tail if "\n" not in tail else ""


def interleave(client,uid,q,sham=False):
    messages=[dict(role="user",content=q+"\n"+TOOL+"\n/no_think")]
    draws=[]
    calls=[]
    remaining=CAP
    for step in range(3):
        if remaining<1:
            break
        # Reserve tokens only by counting recorded generations. Each branch has the same cap.
        tag="tool-start" if not step else f"{'sham' if sham else 'tool'}-{step}"
        draw=client.draw(uid,tag,messages,remaining,seed(uid)+step,stop=STOP if step<2 else None)
        draws.append(draw)
        remaining-=draw["generated"]
        command=request(draw)
        if not command or step==2 or remaining<16:
            break
        result="Unavailable. Continue using your own arithmetic." if sham else calculate(command)
        calls.append(dict(command=command,result=result))
        completed=draw["visible"].rstrip().removesuffix(STOP)+STOP
        messages=messages+[dict(role="assistant",content=completed),
                           dict(role="user",content=f"Calculator result: {result}\nContinue from the previous work. /no_think")]
    return dict(answer=draws[-1]["answer"],draws=draws,tools=calls)


def run(root=ROOT,offline=False,pilot=False):
    if pilot:
        public=read_json(Path("data/stage2/s2b_dev_public.json"))
        ids=list(public)[:4]
    else:
        lock("contest",root=root)
        public=read_json(DATA/"public.json")
        ids=read_json(DATA/"contest.json")
    ledger=Client(root/("contest-pilot.jsonl" if pilot else "contest.jsonl"),offline=offline)
    results={}
    for i,uid in enumerate(ids):
        q=public[uid]
        methods={}
        order=("direct","interactive","unavailable") if i%2==0 else ("unavailable","interactive","direct")
        for method in order:
            if method=="direct":
                move=ledger.draw(uid,"direct1024",ask(q),CAP,seed(uid))
                methods[method]=dict(answer=move["answer"],draws=[move],tools=[])
            else:
                methods[method]=interleave(ledger,uid,q,method=="unavailable")
        results[uid]=methods
        if not offline:
            print(i+1,len(ids),uid,{k:(sum(d["generated"] for d in v["draws"]),len(v["tools"])) for k,v in methods.items()},flush=True)
    if ledger.used!=set(ledger.rows):
        raise ValueError("Orphan contest draw")
    return results


if __name__=="__main__":
    run(pilot="pilot" in sys.argv)
