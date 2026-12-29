"""Native thinking baseline and longer reasoning sensitivity on a fixed subset."""
from hashlib import sha256
import sys

from panu.benchmark import read_json
from stage3.client import Client,ask
from stage4.data import ROOT,DATA

CAP=2048
LONG_CAP=6144


def seed(uid,offset=0):
    return (int.from_bytes(sha256(f"440:{uid}:{offset}".encode()).digest()[:4],"big") % (2**30))


def native_run(offline=False):
    data=read_json(DATA/"public.json")
    ids=read_json(DATA/"splits.json")["audit"]
    client=Client(ROOT/"native.jsonl",context=8192,offline=offline)
    results={}
    for i,uid in enumerate(ids):
        prompt=ask(data[uid],True)
        base=client.draw(uid,"native2048",prompt,CAP,seed(uid),native=True)
        rows={"native2048":[base]}
        if i in (0,2,4,5):
            long=base if base["finish"]=="stop" and base["generated"]<CAP else client.draw(
                uid,"native6144",prompt,LONG_CAP,seed(uid),native=True)
            rows["native6144"]=[long]
        results[uid]=rows
        if not offline:
            print("native",i+1,len(ids),uid,[(k,v[0]["generated"],v[0]["finish"]) for k,v in rows.items()],flush=True)
    if client.used!=set(client.rows):
        raise ValueError("Orphan native request")
    return results


if __name__=="__main__":
    native_run("replay" in sys.argv)
