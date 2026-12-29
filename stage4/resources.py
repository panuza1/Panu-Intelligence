"""Exact and anytime search for public resource-constrained scheduling graphs."""
from dataclasses import dataclass
import random
import re

INF=10**12


@dataclass(frozen=True)
class Job:
    # Each arc is (target, fee, resource used). All quantities are nonnegative.
    layers:tuple
    exit_fees:tuple
    capacity:int


def generated(seed,width=7,depth=12,degree=4):
    rng=random.Random(seed)
    layers=tuple(tuple(tuple((j,rng.randint(4,45),rng.randint(1,16))
                             for j in sorted(rng.sample(range(width),degree)))
                       for _ in range(width)) for _ in range(depth))
    exit_fees=tuple(rng.randrange(6,28) for _ in range(width))
    minimum=[0]*width
    for layer in reversed(layers):
        minimum=[min(r+minimum[to] for to,_,r in ns) for ns in layer]
    slack=(4,12,24)[seed%3]
    return Job(layers,exit_fees,minimum[0]+slack)


def parse_shipping(text):
    heading,notation,*lines=text.splitlines()
    if "Each row lists shift, station" not in notation:
        raise ValueError("Missing transition notation")
    fees=re.search(r"exit surcharges by station index are \[(.*?)\]",heading)
    if not fees:
        raise ValueError("Missing terminal fees")
    fees=tuple(map(int,fees[1].split(",")))
    rows={}
    for line in lines:
        match=re.fullmatch(r"(\d+),(\d+): (.+)",line)
        if not match:
            raise ValueError("Malformed transition row")
        i,j=map(int,match.groups()[:2])
        arcs=tuple((*map(int,pair.split("=")),0) for pair in match[3].split(", "))
        if (i,j) in rows or any(not 0<=v<len(fees) or w<0 for v,w,_ in arcs):
            raise ValueError("Duplicate or invalid row")
        rows[i,j]=arcs
    n=max(i for i,j in rows)+1
    return Job(tuple(tuple(rows[i,j] for j in range(len(fees))) for i in range(n)),fees,0)


def dense(job):
    """Reference recurrence over exact used resource, independent of branch ordering."""
    states={(0,0):0}
    for layer in job.layers:
        nxt={}
        for (station,used),cost in states.items():
            for other,fee,resource in layer[station]:
                if used+resource<=job.capacity:
                    key=other,used+resource
                    nxt[key]=min(nxt.get(key,INF),cost+fee)
        states=nxt
    value=min((cost+job.exit_fees[s] for (s,_),cost in states.items()),default=INF)
    return value if value<INF else None


def potential(job,resource_price=0):
    suffix=[list(job.exit_fees)]
    for layer in reversed(job.layers):
        suffix.append([min(fee+resource_price*r+suffix[-1][to] for to,fee,r in edges) for edges in layer])
    return suffix[::-1]


def resource_minima(job):
    remaining=[[0]*len(job.exit_fees)]
    for layer in reversed(job.layers):
        remaining.append([min(r+remaining[-1][to] for to,_,r in edges) for edges in layer])
    return remaining[::-1]


def witness(job,path):
    if len(path)!=len(job.layers)+1 or path[0]!=0:
        raise ValueError("Invalid witness length or start")
    used=fees=0
    for layer,a,b in zip(job.layers,path,path[1:]):
        edge=[(cost,r) for other,cost,r in layer[a] if other==b]
        if len(edge)!=1:
            raise ValueError("Impossible transition")
        expense,resource=edge[0]
        fees+=expense
        used+=resource
    if used>job.capacity:
        raise ValueError("Witness violates capacity")
    return fees+job.exit_fees[path[-1]]


class Search:
    """Resumable depth-first branch and bound with a checkable incumbent."""
    def __init__(self,job,price=0,bound=True,dominance=True,dual=False):
        self.job=job
        self.price=price
        self.bound=bound
        self.dominance=dominance
        self.lower=potential(job)
        self.weighted=potential(job,price)
        self.minimum=resource_minima(job)
        self.relaxations=[(p,potential(job,p)) for p in (1,2,4,8)] if dual else []
        self.stack=[(0,0,0,0,(0,))]
        self.skyline={}
        self.best=INF
        self.path=()
        self.visited=0
        self.pruned=0

    def lower_bound(self,depth,origin,cost,used):
        return max([cost+self.lower[depth][origin]]+[
            cost+p[depth][origin]-weight*(self.job.capacity-used)
            for weight,p in self.relaxations])

    def step(self,delta):
        stop=self.visited+delta
        while self.stack and self.visited<stop:
            depth,origin,cost,used,path=self.stack.pop()
            self.visited+=1
            if (used>self.job.capacity or self.bound and (
                used+self.minimum[depth][origin]>self.job.capacity or self.lower_bound(depth,origin,cost,used)>=self.best
            )):
                self.pruned+=1
                continue
            if self.dominance:
                past=self.skyline.setdefault((depth,origin),[])
                if any(resources<=used and expense<=cost for resources,expense in past):
                    self.pruned+=1
                    continue
                past[:]=[(resources,expense) for resources,expense in past
                         if resources<used or expense<cost]
                past.append((used,cost))
            if depth==len(self.job.layers):
                value=cost+self.job.exit_fees[origin]
                if value<self.best:
                    self.best,self.path=value,path
            else:
                edges=sorted(self.job.layers[depth][origin],
                             key=lambda e:(e[1]+self.price*e[2]+self.weighted[depth+1][e[0]],e[0]),reverse=True)
                self.stack.extend((depth+1,to,cost+fee,used+r,path+(to,)) for to,fee,r in edges)

    def result(self):
        if self.path and witness(self.job,self.path)!=self.best:
            raise ValueError("Search emitted an invalid witness")
        return dict(cost=self.best if self.best<INF else None,path=list(self.path),
                    visited=self.visited,pruned=self.pruned,exhaustive=not self.stack)


def search(job,visit_cap,price=0,bound=True,dominance=True,dual=False):
    worker=Search(job,price,bound,dominance,dual)
    worker.step(visit_cap)
    return worker.result()
