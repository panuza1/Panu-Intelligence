"""Run one-stage-at-a-time inference with the frozen calibrated policy."""
import argparse
from pathlib import Path

from semantics.run import direct
from semantics.solver import execute
from semantics.translator import extract,translate
from stage3.client import Client
from stage3.router import (
    Item, SymbolAdapter, THRESHOLD, calibration, correction_prompt, feature,
    pack, probability, relation, seed, stratum,
)


def solve(client,uid,question,model,threshold=THRESHOLD,focus=True,preserve_model=False):
    """Prefer the first expected route and allocate calls only after checking its output."""
    group=stratum(question)
    probabilities={k:probability(model,k,group) for k in ("cot","symbol")}

    def query(mode):
        if mode=="cot":
            prompt=[dict(role="user",content=direct(question)+" /no_think")]
            row=client.draw(uid,"cot0",prompt,256,seed(uid,0))
            return row,[row],""
        symbolic=dict(translate(Item(uid,question),0,SymbolAdapter(client)))["adaptive"]
        return symbolic,[client.rows[k] for k in symbolic["draws"]],symbolic["source"]

    first=max(probabilities,key=probabilities.get)
    initial,draws,source=query(first)
    first_estimate=probability(model,first,group,feature(first,initial)) if initial["answer"] else 0
    if initial["answer"] and first_estimate>=threshold:
        return pack(initial["answer"],draws,first,first_estimate,source)
    second="cot" if first=="symbol" else "symbol"
    other,more,other_source=query(second)
    pairs={first:(initial,source),second:(other,other_source)}
    draws=draws+more
    cot=pairs["cot"][0]["answer"]
    symbolic=pairs["symbol"][0]["answer"]
    rel=relation(cot,symbolic)
    estimates={mode:probability(model,mode,group,rel) for mode in ("cot","symbol")}
    winner=max(estimates,key=lambda k:estimates[k] if pairs[k][0]["answer"] else -1)
    record,expression=pairs[winner]
    answer=record["answer"]
    if preserve_model and answer and answer==symbolic:
        expression=pairs["symbol"][1]
    chosen=pack(answer,draws,rel+"_"+winner,estimates[winner] if answer else 0,expression)
    if not focus or rel!="disagree":
        return chosen
    prompt=[dict(role="user",content=correction_prompt(question,pairs["symbol"][1]))]
    correction=client.draw(uid,"step-correction",prompt,256,seed(uid,31))
    proposed=extract(correction["visible"])
    executed=execute(proposed,question)
    if executed["answer"] in (cot,symbolic) and (executed.get("ops") or executed.get("constraints")):
        return pack(executed["answer"],draws+[correction],"correction_supported",
                    estimates["cot" if cot==executed["answer"] else "symbol"],proposed)
    return pack(answer,draws+[correction],"correction_retained",chosen["confidence"],expression)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question_file",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--threshold",type=float,default=THRESHOLD)
    parser.add_argument("--show-model",action="store_true")
    args=parser.parse_args()
    text=args.question_file.read_text(encoding="utf-8")
    args.out.parent.mkdir(exist_ok=True,parents=True)
    response=solve(Client(args.out),"local",text,calibration(),args.threshold,preserve_model=args.show_model)
    print("Answer",response["answer"])
    print("Route",response["route"],"confidence",response["confidence"])
    print("Requests",len(response["draws"]),"generated tokens",sum(d["generated"] for d in response["draws"]))
    if args.show_model and response["source"]:
        print("Model",response["source"])
