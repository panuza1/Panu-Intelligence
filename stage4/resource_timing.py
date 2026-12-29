"""Measure wall time including suffix preprocessing on every structured test graph."""
from collections import defaultdict
import random
import statistics as stats
import time

from panu.benchmark import atomic_json,read_json
from stage4.data import ROOT
from stage4.resource_study import TEST
from stage4.resources import dense,generated,search

if __name__=="__main__":
    chosen=read_json(ROOT/"resource-study.json")["policy"]["price"]
    modes={"dense":dense,"fee_order":lambda job:search(job,128),
           "learned":lambda job:search(job,128,chosen),
           "dual":lambda job:search(job,128,chosen,dual=True)}
    by_name=defaultdict(list)
    rng=random.Random(1044)
    for repeat in range(5):
        for seed in TEST:
            job=generated(seed)
            order=list(modes)
            rng.shuffle(order)
            for name in order:
                start=time.perf_counter_ns()
                modes[name](job)
                elapsed=time.perf_counter_ns()-start
                by_name[name].append(dict(seed=seed,repeat=repeat,nanoseconds=elapsed))
    report={name:dict(n=len(rows),median_us=stats.median(r["nanoseconds"] for r in rows)/1000,
                      mean_us=stats.mean(r["nanoseconds"] for r in rows)/1000)
            for name,rows in by_name.items()}
    path=ROOT/"resource-timing.json"
    if path.exists():
        raise FileExistsError(path)
    atomic_json(path,dict(summary=report,rows=by_name))
    print(report)
