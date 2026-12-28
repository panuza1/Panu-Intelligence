"""Direct, calculator and symbolic runs. No model reasoning text is retained."""
import json
import hashlib
import random
import sys
from datetime import datetime,timezone
from pathlib import Path
import time
from urllib.request import Request, urlopen

from panu.benchmark import atomic_json,read_json,_append,_resume_rows
from panu.tasks import load,digest,final_answer
from .data import DATA,OUT,public,build
from .field import read_answer,old_prompt
from .gpu import URL, MODEL


def query(prompt, cap, seed, native=False):
    switch = "/think" if native else "/no_think"
    body = dict(model=MODEL, messages=[dict(role="user",content=prompt+" "+switch)],
                max_tokens=cap, seed=seed, stream=False, temperature=.6 if native else .7,
                top_p=.95 if native else .8, top_k=20, min_p=0.0)
    req = Request(URL+"/chat/completions",data=json.dumps(body).encode(),
                  headers={"Content-Type":"application/json"})
    start=time.perf_counter()
    with urlopen(req,timeout=180) as response:
        data=json.load(response)
    seconds=time.perf_counter()-start
    choice=data["choices"][0]
    msg=choice["message"]
    usage=data["usage"]
    stats=data["timings"]
    out=msg.get("content") or ""
    thought=msg.get("reasoning_content") or ""
    pt,ct=usage["prompt_tokens"],usage["completion_tokens"]
    if not 0<ct<=cap or pt+cap>2048 or stats["predicted_n"]!=ct:
        raise RuntimeError(f"Invalid count or request beyond reserved context {usage}")
    if "<think>" in out or (thought and not native):
        raise RuntimeError("Unexpected reasoning mode")
    return out, dict(seconds=seconds,reasoning_chars=len(thought),visible_chars=len(out),prompt=pt,
                     generated=ct,finish=choice["finish_reason"],timings=stats,usage=usage)


def direct(q):
    return (q+"\nSolve the problem step by step. Keep your solution concise. "
            "End with a separate line FINAL: followed by just the numeric answer. No units or LaTeX on that line.")


def pilot():
    task=load(Path("data/gsm-sample.jsonl"))[0]
    q=task.problem.question.removesuffix("Return a single number.").strip()
    text,record=query(direct(q),1536,2903,True)
    record.update(id=task.problem.id,has_final="FINAL:" in text)
    atomic_json(Path("evidence/semantic/preflight.json"),record)
    print(record)


def lock(stage,root):
    files=["semantics/"+s+".py" for s in ("data","field","run","gpu")]
    files+=["panu/benchmark.py","panu/tasks.py","panu/transfer.py","docs/SEMANTIC_PROTOCOL.md"]
    if stage=="translate":
        files+=["semantics/solver.py","semantics/translator.py","docs/TRANSLATION.md"]
    state=dict(source={f:digest(Path(f)) for f in files},
               data={n:digest(DATA/f"{n}.json") for n in ("public","key","audit")})
    path=root/(stage+"-freeze.json")
    if path.exists():
        if read_json(path)["state"]!=state:
            raise ValueError(f"Changed inputs for {stage}")
    else:
        if sys.argv[1]!="freeze":
            raise ValueError("Freeze before inference")
        root.mkdir(exist_ok=True,parents=True)
        atomic_json(path,dict(utc=datetime.now(timezone.utc).isoformat(),state=state))


def seed_for(task,rep,offset=0):
    return int.from_bytes(hashlib.sha256(f"{rep}:{task.uid}:{offset}".encode()).digest()[:4],"big")%2**31


class Ledger:
    def __init__(self,path,offline=False):
        self.path=path
        self.offline=offline
        self.rows={}
        self.used=set()
        for r in _resume_rows(path):
            if r["id"] in self.rows:
                raise ValueError("Duplicate draw")
            self.rows[r["id"]]=r

    def draw(self,t,rep,tag,prompt,cap,offset=0):
        seed=seed_for(t,rep,offset)
        native=tag=="native"
        key=hashlib.sha256(json.dumps([seed,tag,prompt,cap]).encode()).hexdigest()
        self.used.add(key)
        if key not in self.rows:
            if self.offline:
                raise ValueError("Missing draw in offline replay")
            text,stats=query(prompt,cap,seed,native)
            if tag in ("direct","native"):
                saved=read_answer(text)
            elif tag=="equation":
                saved=dict(candidate=final_answer(text))
            else:
                from .translator import extract
                saved=dict(candidate=extract(text))
            row=dict(id=key,uid=t.uid,rep=rep,seed=seed,tag=tag,cap=cap,**saved,**stats)
            _append(self.path,row)
            self.rows[key]=row
        row=self.rows[key]
        if (row["uid"],row["rep"],row["seed"],row["tag"],row["cap"])!=(t.uid,rep,seed,tag,cap):
            raise ValueError("Identity mismatch")
        if not 0<row["generated"]<=cap or row["prompt"]+cap>2048:
            raise ValueError("Invalid saved usage")
        return row


def run(phase,root,offline=False):
    lock("base",root)
    if phase=="translate":
        lock("translate",root)
    subset=set(read_json(DATA/"audit.json"))
    ledger=Ledger(root/(phase+".jsonl"),offline)
    results=[]
    for rep in ([73] if phase=="native" else [73,151]):
        tasks=[t for t in public() if (rep==73 and phase!="native") or t.uid in subset]
        for i,t in enumerate(tasks):
            q=t.question
            if phase=="translate":
                from .translator import translate
                results.extend(translate(t,rep,ledger))
            elif phase=="native":
                short=ledger.draw(t,rep,"native",direct(q),256)
                long=short if short["finish"]=="stop" and short["generated"]<256 else ledger.draw(t,rep,"native",direct(q),1536)
                results.extend([("native256",short),("native1536",long)])
            else:
                order=["direct","equation"]
                random.Random(seed_for(t,rep)).shuffle(order)
                for mode in order:
                    if mode=="equation":
                        results.append((mode,ledger.draw(t,rep,mode,old_prompt(q),96)))
                    else:
                        audit=rep==73 and t.uid in subset
                        small=ledger.draw(t,rep,mode,direct(q),96) if audit else None
                        if small:
                            results.append(("direct96",small))
                        full=small if small and small["finish"]=="stop" and small["generated"]<96 else ledger.draw(t,rep,mode,direct(q),256)
                        results.append(("direct256",full))
            if not offline and ((i+1)%8==0 or i+1==len(tasks)):
                print(phase,rep,i+1,len(tasks),flush=True)
    if ledger.used!=set(ledger.rows):
        raise ValueError("Orphan request or plan mismatch")
    return results


if __name__=="__main__":
    stage=sys.argv[1]
    folder=Path(sys.argv[2]) if len(sys.argv)>2 else OUT
    if stage=="freeze":
        folder=Path(sys.argv[3]) if len(sys.argv)>3 else OUT
        lock(sys.argv[2],folder)
    elif stage=="native" and sys.argv[2:]==["pilot"]:
        pilot()
    elif stage in ("base","native","translate"):
        run(stage,folder)
    else:
        raise ValueError(stage)
