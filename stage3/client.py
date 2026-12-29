"""Local optional playbacks with exact request identity and bounded context."""
from hashlib import sha256
from urllib.request import Request, urlopen
from pathlib import Path
import json
import time

from panu.benchmark import _append, _resume_rows
from semantics.gpu import URL, MODEL
from stage2.sandbox import read_math_response


def post(route, data):
    req = Request(URL.removesuffix("/v1")+route, data=json.dumps(data).encode(),
                  headers={"Content-Type":"application/json"})
    with urlopen(req, timeout=155) as response:
        return json.load(response)


class Client:
    def __init__(self, path, context=4096, offline=False):
        self.path = path
        self.context = context
        self.offline = offline
        rows = _resume_rows(path)
        self.rows = {r["id"]:r for r in rows}
        self.used = set()
        if len(rows)!=len(self.rows):
            raise ValueError("Duplicate recorded request")

    def draw(self, uid, tag, messages, cap, seed=301, native=False, stop=None, budget=None):
        body = dict(model=MODEL,messages=messages,max_tokens=cap,seed=seed,temperature=.6 if native else .7,
                    top_p=.95 if native else .8,top_k=20,min_p=0,stream=False)
        if stop:
            body["stop"]=[stop]
        if budget is not None:
            body["reasoning_budget"]=budget
        key=sha256(json.dumps([uid,tag,body],sort_keys=True).encode()).hexdigest()
        self.used.add(key)
        if key in self.rows:
            return self.rows[key]
        if self.offline:
            raise ValueError(f"Missing request {uid} {tag}")
        prompt = post("/apply-template",{"messages":messages})["prompt"]
        pt = len(post("/tokenize",dict(content=prompt,add_special=True,parse_special=True))["tokens"])
        if pt+cap>self.context:
            raise ValueError(f"Context overflow for {uid} {tag} ({pt}+{cap})")
        start=time.perf_counter()
        r=post("/v1/chat/completions",body)
        elapsed=time.perf_counter()-start
        choice=r["choices"][0]
        content=choice["message"].get("content") or ""
        reason=choice["message"].get("reasoning_content") or ""
        pt,ct=(r["usage"][k] for k in ("prompt_tokens","completion_tokens"))
        if not (0<=ct<=cap and pt+cap<=self.context and ct==r["timings"]["predicted_n"]):
            raise ValueError("Inconsistent inference accounting")
        # Tool continuations require visible work only. Direct baselines store final answers.
        parsed=read_math_response(content)
        row=dict(id=key,uid=uid,tag=tag,cap=cap,seed=seed,prompt=pt,generated=ct,
                 usage=r["usage"],seconds=elapsed,finish=choice["finish_reason"],timings=r["timings"],
                 reasoning_chars=len(reason),visible_chars=len(content),**parsed)
        if tag.startswith(("tool","sham","symbol","step")):
            row["visible"]=content
        _append(self.path,row)
        self.rows[key]=row
        return row


def ask(question, native=False):
    mode="/think" if native else "/no_think"
    return [dict(role="user",content=f"{question}\nGive concise reasoning and end with a single line FINAL: followed by the exact number or fraction.\n{mode}")]
