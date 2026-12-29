"""A closed finite-domain constraint language with interval pruning.

The model can specify small integer domains, arithmetic, comparisons and an
aggregation. The interpreter has no Python execution, imports or side effects.
"""
import ast
from dataclasses import dataclass
import re

MAX_NODES=80000
MAX_EXPR=100


def expression(src,variables):
    if len(src)>MAX_EXPR:
        raise ValueError("Expression too long")
    tree=ast.parse(src.strip(),mode="eval").body
    def check(n):
        if isinstance(n,ast.Constant) and type(n.value) is int and abs(n.value)<=10000:
            return
        if isinstance(n,ast.Name) and n.id in variables:
            return
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.USub,ast.UAdd)):
            return check(n.operand)
        if isinstance(n,ast.BinOp) and isinstance(n.op,(ast.Add,ast.Sub,ast.Mult,ast.Mod)):
            if isinstance(n.op,ast.Mod) and not (isinstance(n.right,ast.Constant)
                    and type(n.right.value) is int and 1<=n.right.value<=100):
                raise ValueError("Modulus must be 1..100")
            check(n.left)
            check(n.right)
            return
        raise ValueError("Unsupported expression")
    if len(list(ast.walk(tree)))>40:
        raise ValueError("Too many operations")
    check(tree)
    return tree


def bounds(node,environment):
    if isinstance(node,ast.Constant):
        return node.value,node.value
    if isinstance(node,ast.Name):
        return environment[node.id]
    if isinstance(node,ast.UnaryOp):
        lo,hi=bounds(node.operand,environment)
        return (-hi,-lo) if isinstance(node.op,ast.USub) else (lo,hi)
    a,b=bounds(node.left,environment)
    c,d=bounds(node.right,environment)
    if isinstance(node.op,ast.Add):
        return a+c,b+d
    if isinstance(node.op,ast.Sub):
        return a-d,b-c
    if isinstance(node.op,ast.Mult):
        corners=[a*c,a*d,b*c,b*d]
        return min(corners),max(corners)
    if a==b:
        value=a%c
        return value,value
    return 0,c-1


def possible(left,op,right,domain):
    a,b=bounds(left,domain)
    c,d=bounds(right,domain)
    if op in ("=","=="):
        return a<=d and c<=b
    if op=="!=":
        return not (a==b==c==d)
    if op=="<=":
        return a<=d
    if op==">=":
        return b>=c
    if op=="<":
        return a<d
    return b>c


@dataclass(frozen=True)
class Problem:
    domain:dict
    constraints:tuple
    mode:str
    target:object


def parse(text):
    text=text.strip()
    if len(text)>1000:
        raise ValueError("Model too long")
    lines=[s.strip() for s in text.split(";") if s.strip()]
    if not 2<=len(lines)<=16:
        raise ValueError("Expected variable declarations and aggregate")
    domains={}
    constraints=[]
    for line in lines[:-1]:
        m=re.fullmatch(r"VAR ([a-z][a-z0-9]{0,10}) (-?\d{1,3}) (-?\d{1,3})",line)
        if m:
            name,lo,hi=m.groups()
            lo,hi=int(lo),int(hi)
            if not (lo<=hi and hi-lo<=18 and abs(lo)<=30 and abs(hi)<=30 and name not in domains):
                raise ValueError("Invalid integer domain")
            domains[name]=(lo,hi)
            continue
        left,op,right=re.split(r"(!=|==|<=|>=|=|<|>)",line)
        constraints.append((left,op,right))
    if not 1<=len(domains)<=6:
        raise ValueError("Expected 1..6 variables")
    constraints=tuple((expression(a,domains),op,expression(b,domains)) for a,op,b in constraints)
    mode,_,target=lines[-1].partition(" ")
    if mode not in ("COUNT","MIN","MAX","SUM") or (mode=="COUNT" and target):
        raise ValueError("Invalid aggregate")
    target=None if mode=="COUNT" else expression(target,domains)
    return Problem(domains,constraints,mode,target)


def solve(program,prune=True,cap=MAX_NODES):
    try:
        p=parse(program)
        order=sorted(p.domain,key=lambda k:(p.domain[k][1]-p.domain[k][0],k))
        dom=p.domain.copy()
        visits=removed=solutions=0
        aggregate=0 if p.mode in ("COUNT","SUM") else None
        def walk(level):
            nonlocal visits,removed,solutions,aggregate
            visits+=1
            if visits>cap:
                raise TimeoutError
            if (prune or level==len(order)) and not all(possible(a,op,b,dom) for a,op,b in p.constraints):
                removed+=1
                return
            if level==len(order):
                solutions+=1
                val=1 if p.mode=="COUNT" else bounds(p.target,dom)[0]
                if p.mode in ("COUNT","SUM"):
                    aggregate+=val
                elif aggregate is None or (val<aggregate if p.mode=="MIN" else val>aggregate):
                    aggregate=val
                return
            name=order[level]
            base=dom[name]
            for v in range(base[0],base[1]+1):
                dom[name]=(v,v)
                walk(level+1)
            dom[name]=base
        walk(0)
        return dict(answer=str(aggregate) if aggregate is not None else "",visits=visits,
                    removed=removed,feasible=solutions,error="" if aggregate is not None else "empty domain")
    except TimeoutError:
        return dict(answer="",error="node budget exceeded")
    except (SyntaxError,ValueError,TypeError,RecursionError) as e:
        return dict(answer="",error=str(e)[:100])
