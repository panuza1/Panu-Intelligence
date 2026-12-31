"""Recognize a bounded subset of counting loops. No generated Python is executed."""
import ast
from collections import Counter, defaultdict
import json
import sys


def check(ok):
    if not ok:
        raise ValueError("Unsupported counting loop")


def integer(t):
    if isinstance(t, ast.Constant) and type(t.value) is int:
        n = t.value
    elif isinstance(t, ast.BinOp) and isinstance(t.op,(ast.Add,ast.Pow)):
        a, b = integer(t.left), integer(t.right)
        if isinstance(t.op, ast.Pow):
            check(b <= 12)
            n = a**b
        else:
            n = a+b
    else:
        raise ValueError("Not a bounded integer")
    check(0 <= n <= 1_000_000)
    return n


def terms(t):
    if isinstance(t, ast.BinOp) and isinstance(t.op,ast.Add):
        return terms(t.left) + terms(t.right)
    if isinstance(t, ast.Name):
        return [(t.id,1)]
    check(isinstance(t,ast.BinOp) and isinstance(t.op,ast.Pow) and isinstance(t.left,ast.Name))
    return [(t.left.id, integer(t.right))]


def parse(code):
    """Require a pure, complete zero-argument counter and exactly one final ANSWER."""
    check(0 < len(code) <= 4000)
    *prefix, fn, answer = ast.parse(code).body
    check(isinstance(fn, ast.FunctionDef))
    defined = set()
    for node in prefix+[fn]:
        if isinstance(node, ast.ImportFrom):
            check(node.level == 0 and len(node.names)==1 and node.names[0].asname is None)
            name = node.names[0].name
            check((node.module,name) in {("itertools","product"),("math","gcd")})
        else:
            check(isinstance(node,ast.FunctionDef))
            name = node.name
            args = node.args
            check(not node.decorator_list and not node.returns and not getattr(node,"type_params",())
                  and not args.defaults and not args.kwonlyargs and not args.posonlyargs
                  and not args.vararg and not args.kwarg and all(a.annotation is None for a in args.args)
                  and name not in ("product","range","ANSWER"))
        check(name not in defined)
        defined.add(name)
    check("product" in defined and not fn.args.args)
    init, loop, ret = fn.body
    check(isinstance(init,ast.Assign) and len(init.targets)==1 and isinstance(init.targets[0],ast.Name)
          and integer(init.value)==0 and isinstance(ret, ast.Return))
    acc = init.targets[0].id
    check(isinstance(ret.value,ast.Name) and ret.value.id==acc)
    check(isinstance(loop,ast.For) and not loop.orelse and isinstance(loop.target,ast.Tuple))
    names = [v.id for v in loop.target.elts if isinstance(v,ast.Name)]
    check(len(loop.target.elts)==len(names)==len(set(names)) and 2<=len(names)<=6
          and acc not in names and not {acc,*names} & {"product","range"})
    call = loop.iter
    check(isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=="product"
          and len(call.keywords)==1 and call.keywords[0].arg=="repeat"
          and integer(call.keywords[0].value)==len(names))
    domain, = call.args
    check(isinstance(domain,ast.Call) and isinstance(domain.func,ast.Name)
          and domain.func.id=="range" and not domain.keywords)
    lo, stop = map(integer,domain.args)
    check(0 <= lo < stop <= 1001)
    condition, = loop.body
    check(isinstance(condition,ast.If) and not condition.orelse)
    inc, = condition.body
    check(isinstance(inc,ast.AugAssign) and isinstance(inc.op,ast.Add) and isinstance(inc.target,ast.Name)
          and inc.target.id==acc and integer(inc.value)==1)
    test = condition.test
    check(isinstance(test,ast.Compare) and len(test.ops)==1 and isinstance(test.ops[0],ast.Eq)
          and isinstance(test.left,ast.BinOp) and isinstance(test.left.op,ast.Mod))
    powers = sorted(terms(test.left.left))
    check([k for k,_ in powers]==sorted(names) and all(1<=p<=5 for _,p in powers))
    m, target = integer(test.left.right),integer(test.comparators[0])
    check(1 <= m <= 4096 and target < m)
    check(isinstance(answer,ast.Assign) and len(answer.targets)==1 and isinstance(answer.targets[0],ast.Name)
          and answer.targets[0].id=="ANSWER" and isinstance(answer.value,ast.BinOp)
          and isinstance(answer.value.op,ast.Mod))
    output = integer(answer.value.right)
    last = answer.value.left
    check(output>0 and isinstance(last,ast.Call) and isinstance(last.func,ast.Name)
          and last.func.id==fn.name and not last.args and not last.keywords)
    return dict(lo=lo, stop=stop, powers=[p for _,p in powers], modulus=m, target=target, output=output)


def count(lo, stop, powers, modulus, target, output):
    """Aggregate equal partial sums with their multiplicities, preserving ordered tuple counts."""
    dp = {0:1}
    updates = 0
    for p in powers:
        freq = Counter(x**p % modulus for x in range(lo,stop))
        updates += len(dp)*len(freq)
        check(updates <= 5_000_000)
        nxt = defaultdict(int)
        for s, ways in dp.items():
            for term, multiplicity in freq.items():
                nxt[(s+term)%modulus] += ways*multiplicity
        dp = nxt
    return dict(count=dp.get(target,0), answer=dp.get(target,0)%output,
                tuples=(stop-lo)**len(powers), updates=updates)


if __name__ == "__main__":
    try:
        ir = parse(sys.stdin.read(4001))
        result = dict(ir=ir, **count(**ir))
    except (ValueError, SyntaxError, RecursionError):
        result = None
    print(json.dumps(result))
