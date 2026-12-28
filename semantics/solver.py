"""Small, closed arithmetic language with exact rational linear constraints.

A program is a sequence of equations or comparisons separated by semicolons
and a query prefixed by '?'. Never execute model-provided code.
"""
import ast
from dataclasses import dataclass
from fractions import Fraction as F
import math
import re


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def bounded(v):
    require(max(v.numerator.bit_length(),v.denominator.bit_length())<=512,"value too large")
    return v


def mentions(question):
    """Bind an explicit numeric quantity only when it occurs once in the text."""
    tokens=re.findall(r"(?<![a-zA-Z0-9.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|(?<!\d)\.\d+",question)
    return tuple(F(s.replace(",","")) for s in tokens if len(s)<=24)


@dataclass
class Linear:
    value:F
    coeff:dict

    def scale(self,k):
        return Linear(bounded(self.value*k),{n:bounded(v*k) for n,v in self.coeff.items() if k*v})

    def plus(self,other):
        d=self.coeff.copy()
        for n,v in other.coeff.items():
            d[n]=bounded(d.get(n,0)+v)
            if not d[n]:
                del d[n]
        return Linear(bounded(self.value+other.value),d)

    def number(self):
        require(not self.coeff,"nonlinear expression with unresolved variables")
        return self.value


def scalar(v):
    return Linear(bounded(F(v)),{})


def function(name,args):
    if name in ("min","max"):
        require(1<=len(args)<=12,"min or max arity")
        return (min if name=="min" else max)(args)
    if name=="choose":
        require(len(args)==2 and all(n.denominator==1 for n in args)
                and 0<=args[1]<=args[0]<=200,"choose requires small integers")
        return math.comb(*map(int,args))
    require(len(args)==1,"expected one function argument")
    x=args[0]
    if name=="sqrt":
        require(x>=0,"negative square root")
        root=F(math.isqrt(x.numerator),math.isqrt(x.denominator))
        require(root*root==x,"irrational square root")
        return root
    require(name in ("ceil","floor","abs"),"unknown function")
    return {"ceil":math.ceil,"floor":math.floor,"abs":abs}[name](x)


class Program:
    def __init__(self,source,question,override=None,bind=True):
        require(0<len(source)<=600,"missing or oversized program")
        self.inputs=mentions(question)
        current=self.inputs if override is None else tuple(map(F,override))
        require(len(current)==len(self.inputs),"incorrect parameter count")
        self.binding={x:y for x,y in zip(self.inputs,current) if self.inputs.count(x)==1} if bind else {}
        self.literals=set()
        self.names=set()
        self.operators=0
        self.env={}
        self.constraints=[]
        self.bound_query=None
        source=source.replace("×","*").replace("÷","/").replace("−","-").replace("^","**")
        source=re.sub(r"(\d+(?:\.\d+)?)%",r"(\1/100)",source)
        lines=[line.strip() for line in source.strip(" ;").split(";") if line.strip()]
        require(1<=len(lines)<=16,"empty program or too many constraints")
        last=lines.pop()
        require(last.startswith("?"),"end with ? followed by the target expression")
        self.target=last[1:].strip()
        m=re.fullmatch(r"(minint|maxint)\(\s*([a-z][a-z0-9_]*)\s*\)",self.target)
        if m:
            self.bound_query,self.target=m.groups()
        for line in lines:
            parts=re.split(r"(<=|>=|==|=)",line)
            require(len(parts)==3,"one relation per statement")
            a,op,b=parts
            self.constraints.append((self.parse(a),op,self.parse(b)))
        self.query=self.parse(self.target)
        require(len(self.names)<=15,"too many unknowns")

    def parse(self,src):
        src=src.strip()
        require(re.fullmatch(r"[a-zA-Z0-9_ +*/(),.-]+",src),"unsupported expression characters")
        root=ast.parse(src,mode="eval").body
        require(sum(1 for _ in ast.walk(root))<=100,"expression too complex")
        for node in ast.walk(root):
            if isinstance(node,ast.Constant):
                token=ast.get_source_segment(src,node)
                require(len(token)<=24 and re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)",token),"decimal literals only")
                node.exact=F(token)
                self.literals.add(node.exact)
            if isinstance(node,ast.Name):
                require(re.fullmatch("[a-zA-Z][a-zA-Z0-9_]{0,27}",node.id),"invalid variable name")
                self.names.add(node.id)
            if isinstance(node,(ast.BinOp,ast.Call)):
                self.operators+=1
        return root

    def expr(self,node):
        if isinstance(node,ast.Constant):
            return scalar(self.binding.get(node.exact,node.exact))
        if isinstance(node,ast.Name):
            if node.id in self.env:
                return scalar(self.env[node.id])
            return Linear(F(0),{node.id:F(1)})
        if isinstance(node,ast.UnaryOp) and type(node.op) in (ast.USub,ast.UAdd):
            return self.expr(node.operand).scale(-1 if isinstance(node.op,ast.USub) else 1)
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords:
            return scalar(function(node.func.id,[self.expr(a).number() for a in node.args]))
        if isinstance(node,ast.BinOp):
            a,b=self.expr(node.left),self.expr(node.right)
            if isinstance(node.op,ast.Add):
                return a.plus(b)
            if isinstance(node.op,ast.Sub):
                return a.plus(b.scale(-1))
            if isinstance(node.op,ast.Mult):
                return a.scale(b.number()) if a.coeff else b.scale(a.value)
            if isinstance(node.op,ast.Div):
                return a.scale(1/b.number())
            if isinstance(node.op,ast.Pow):
                k=b.number()
                require(k.denominator==1 and -12<=k<=12,"power outside supported bounds")
                return scalar(a.number()**int(k))
        raise ValueError("unsupported operation")

    def difference(self,a,b):
        return self.expr(a).plus(self.expr(b).scale(-1))

    def solve(self):
        # Substitute resolved quantities first, including non-linear arithmetic
        # on earlier definitions. Remaining simultaneous equalities are affine.
        pending=[(a,b) for a,op,b in self.constraints if op in ("=","==")]
        while pending:
            prev=len(pending)
            later=[]
            for a,b in pending:
                try:
                    eq=self.difference(a,b)
                except ValueError as e:
                    if not str(e).startswith("nonlinear"):
                        raise
                    later.append((a,b))
                    continue
                if not eq.coeff:
                    require(eq.value==0,"inconsistent equality")
                elif len(eq.coeff)==1:
                    name,k=next(iter(eq.coeff.items()))
                    self.env[name]=bounded(-eq.value/k)
                else:
                    later.append((a,b))
            pending=later
            if len(pending)==prev:
                self.eliminate([self.difference(a,b) for a,b in pending])
                break
        if self.bound_query:
            self.optimize()
        # Independent substitution check, including redundant equalities.
        for a,op,b in self.constraints:
            gap=self.difference(a,b).number()
            require((gap<=0 if op=="<=" else gap>=0 if op==">=" else gap==0),
                    "solution contradicts a constraint")
        return self.expr(self.query).number()

    def eliminate(self,rows):
        pivots={}
        for name in sorted(set().union(*(r.coeff.keys() for r in rows))):
            i=next((j for j,r in enumerate(rows) if name in r.coeff),None)
            require(i is not None,"not enough independent equations")
            pivot=rows.pop(i)
            pivot=pivot.scale(1/pivot.coeff[name])
            def cancel(r):
                return r.plus(pivot.scale(-r.coeff[name])) if name in r.coeff else r
            rows=[cancel(r) for r in rows]
            pivots={k:cancel(r) for k,r in pivots.items()}
            pivots[name]=pivot
        require(all(not r.coeff and r.value==0 for r in rows),"inconsistent equations")
        self.env.update({k:-r.value for k,r in pivots.items()})

    def optimize(self):
        """Project constraints onto a single remaining integer variable."""
        target=self.target
        if target in self.env:
            require(self.env[target].denominator==1,"target is not an integer")
            return
        lo,hi=[],[]
        for a,op,b in self.constraints:
            if op not in ("<=",">="):
                continue
            r=self.difference(a,b)
            if op==">=":
                r=r.scale(-1)
            if not r.coeff:
                require(r.value<=0,"infeasible bound")
                continue
            require(set(r.coeff)=={target},"use one free variable for integer bounds")
            slope=r.coeff[target]
            bound=-r.value/slope
            if slope>0:
                hi.append(math.floor(bound))
            else:
                lo.append(math.ceil(bound))
        require(not lo or not hi or max(lo)<=min(hi),"empty integer interval")
        options=lo if self.bound_query=="minint" else hi
        require(options,"missing bound for integer objective")
        self.env[target]=bounded(F(max(lo) if options is lo else min(hi)))


def execute(source,question,override=None,bind=True):
    try:
        p=Program(source,question,override,bind)
        value=p.solve()
        return dict(answer=str(value),error="",used=sorted(map(str,p.literals)),
                    missing=sorted(map(str,set(p.inputs)-p.literals)),
                    variables={k:str(v) for k,v in sorted(p.env.items())},
                    constraints=len(p.constraints),ops=p.operators)
    except (ValueError,ZeroDivisionError,SyntaxError,OverflowError,RecursionError) as exc:
        return dict(answer="",error=str(exc)[:100])
