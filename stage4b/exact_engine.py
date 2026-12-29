"""Closed, bounded exact mathematical, modular, recurrence, and finite-domain AST interpreter.

Zero exec(), zero eval(), zero imports, zero host OS/filesystem access.
Supports:
1. Finite-domain constraint search with interval pruning (VAR, COUNT, SUM, MIN, MAX, implicit *, MIN(expr)).
2. Bounded exact mathematical expressions & iterations (SUM_I, PROD_I, COUNT_I, MODPOW, MODINV,
   DIVISORS, NUMDIV, SUMDIV, ISPRIME, TOTIENT, FIBMOD, GCD, LCM, COMB, PERM, FACT, SQRT, RREF).
"""
import ast
from fractions import Fraction as F
import math
import re

from semantics.solver import execute as execute_linear

MAX_NODES = 120_000
MAX_LOOP = 25_000
MAX_BITS = 512


def _bounded(v):
    v = F(v)
    if max(v.numerator.bit_length(), v.denominator.bit_length()) > MAX_BITS:
        raise ValueError("value exceeds 512-bit safety limit")
    return v


def _is_prime(n):
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def _divisors(n):
    n = abs(int(n))
    if n == 0 or n > 10_000_000:
        raise ValueError("divisors domain 1..10^7")
    small, large = [], []
    d = 1
    while d * d <= n:
        if n % d == 0:
            small.append(d)
            if d * d != n:
                large.append(n // d)
        d += 1
    return small + large[::-1]


def _totient(n):
    n = int(n)
    if n < 1 or n > 10_000_000:
        raise ValueError("totient domain 1..10^7")
    res = n
    p = 2
    t = n
    while p * p <= t:
        if t % p == 0:
            while t % p == 0:
                t //= p
            res -= res // p
        p += 1
    if t > 1:
        res -= res // t
    return res


def _fibmod(n, m):
    n, m = int(n), int(m)
    if n < 0 or n > 10**18 or m < 1 or m > 10**9:
        raise ValueError("fibmod bounds")
    def pair(k):
        if k == 0:
            return 0, 1
        a, b = pair(k >> 1)
        c = (a * ((2 * b - a) % m)) % m
        d = (a * a + b * b) % m
        return (d, (c + d) % m) if (k & 1) else (c, d)
    return pair(n)[0] % m


# ==============================================================================
# PART 1: Enhanced Finite-Domain Constraint Solver with Diagnostic Verifier
# ==============================================================================

def _norm_fd_expr(src):
    src = src.strip().replace("×", "*").replace("−", "-").replace("–", "-").replace("^", "**")
    src = re.sub(r"(?<![a-zA-Z0-9_])(\d+)\s*\(", r"\1*(", src)
    src = re.sub(r"(?<![a-zA-Z0-9_])(\d+)\s*([a-zA-Z][a-zA-Z0-9_]*)", r"\1*\2", src)
    src = re.sub(r"\)\s*\(", ")*(", src)
    src = re.sub(r"\)\s*([a-zA-Z0-9])", r")*\1", src)
    return src


def _fd_expr(src, variables):
    src = _norm_fd_expr(src)
    if not src or len(src) > 160:
        raise ValueError("expression empty or too long")
    tree = ast.parse(src, mode="eval").body
    if sum(1 for _ in ast.walk(tree)) > 60:
        raise ValueError("expression too complex")
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant):
            if type(n.value) is not int or abs(n.value) > 100_000:
                raise ValueError("integer literals <= 100000 only")
        elif isinstance(n, ast.Name):
            if n.id not in variables:
                raise ValueError(f"undefined variable: {n.id}")
        elif isinstance(n, ast.UnaryOp):
            if not isinstance(n.op, (ast.USub, ast.UAdd)):
                raise ValueError("unsupported unary op")
        elif isinstance(n, ast.BinOp):
            if isinstance(n.op, ast.Mod):
                if not (isinstance(n.right, ast.Constant) and type(n.right.value) is int and 1 <= n.right.value <= 1000):
                    raise ValueError("modulus must be constant integer 1..1000")
            elif isinstance(n.op, ast.Pow):
                if not (isinstance(n.right, ast.Constant) and type(n.right.value) is int and 0 <= n.right.value <= 4):
                    raise ValueError("power must be integer 0..4")
            elif not isinstance(n.op, (ast.Add, ast.Sub, ast.Mult)):
                raise ValueError("unsupported binary op")
        elif not isinstance(n, (ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Mod, ast.Pow, ast.USub, ast.UAdd)):
            raise ValueError("unsupported syntax")
    return tree


def _fd_bounds(node, env):
    if isinstance(node, ast.Constant):
        return node.value, node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        lo, hi = _fd_bounds(node.operand, env)
        return (-hi, -lo) if isinstance(node.op, ast.USub) else (lo, hi)
    a, b = _fd_bounds(node.left, env)
    c, d = _fd_bounds(node.right, env)
    if isinstance(node.op, ast.Add):
        return a + c, b + d
    if isinstance(node.op, ast.Sub):
        return a - d, b - c
    if isinstance(node.op, ast.Mult):
        xs = (a * c, a * d, b * c, b * d)
        return min(xs), max(xs)
    if isinstance(node.op, ast.Pow):
        k = node.right.value
        if k == 0:
            return 1, 1
        if k % 2 == 0:
            if a <= 0 <= b:
                return 0, max(a**k, b**k)
            xs = (a**k, b**k)
            return min(xs), max(xs)
        return a**k, b**k
    if a == b:
        v = a % c
        return v, v
    return 0, c - 1


def _fd_possible(left, op, right, dom):
    a, b = _fd_bounds(left, dom)
    c, d = _fd_bounds(right, dom)
    if op in ("=", "=="):
        return a <= d and c <= b
    if op == "!=":
        return not (a == b == c == d)
    if op == "<=":
        return a <= d
    if op == ">=":
        return b >= c
    if op == "<":
        return a < d
    return b > c


def parse_finite(text):
    text = text.strip().strip("` ").replace("≤", "<=").replace("≥", ">=").replace("≠", "!=")
    if not text or len(text) > 1200:
        raise ValueError("missing or oversized finite model")
    lines = [s.strip() for s in text.split(";") if s.strip()]
    if not 2 <= len(lines) <= 20:
        raise ValueError("expected variable declarations, constraints, and aggregate")
    domains = {}
    constraints = []
    literals = set()
    for line in lines[:-1]:
        # Accept: VAR x 0 6   OR   VAR x 0..6   OR   VAR x [0,6]
        m = re.fullmatch(r"VAR\s+([a-zA-Z][a-zA-Z0-9_]{0,14})\s+(-?\d{1,4})\s*(?:\.\.|to|,|\s)\s*(-?\d{1,4})", line, re.I)
        if not m:
            m = re.fullmatch(r"VAR\s+([a-zA-Z][a-zA-Z0-9_]{0,14})\s*[\[(]\s*(-?\d{1,4})\s*,\s*(-?\d{1,4})\s*[\])]", line, re.I)
        if m:
            name, lo, hi = m.group(1), int(m.group(2)), int(m.group(3))
            if not (lo <= hi and hi - lo <= 24 and abs(lo) <= 100 and abs(hi) <= 100 and name not in domains):
                raise ValueError(f"invalid integer domain for {name}: {lo}..{hi}")
            domains[name] = (lo, hi)
            literals.update((lo, hi))
            continue
        # Support chained inequalities like 7 <= a+b+c+d <= 23!
        parts = re.split(r"(!=|==|<=|>=|=|<|>)", line)
        if len(parts) < 3 or len(parts) % 2 == 0 or len(parts) > 5:
            raise ValueError(f"invalid constraint statement: {line[:50]}")
        for idx in range(0, len(parts) - 2, 2):
            constraints.append((parts[idx], parts[idx + 1], parts[idx + 2]))
    if not 1 <= len(domains) <= 6:
        raise ValueError("expected 1..6 VAR declarations")
    parsed_cons = []
    for a, op, b in constraints:
        ea, eb = _fd_expr(a, domains), _fd_expr(b, domains)
        for t in (ea, eb):
            for node in ast.walk(t):
                if isinstance(node, ast.Constant) and type(node.value) is int:
                    literals.add(node.value)
        parsed_cons.append((ea, op, eb))
    # Parse aggregate: COUNT | MIN expr | MIN(expr) | MIN: expr | MAX ... | SUM ...
    last = lines[-1].strip()
    m_agg = re.fullmatch(r"(COUNT|MIN|MAX|SUM)(?:\s*:\s*|\s*\(\s*|\s+)?(.*?)(?:\s*\))?$", last, re.I)
    if not m_agg:
        raise ValueError(f"invalid aggregate: {last[:40]}")
    mode = m_agg.group(1).upper()
    rest = last[len(mode):].strip()
    if rest.startswith(":"):
        rest = rest[1:].strip()
    if mode == "COUNT":
        if rest and rest not in ("()", "1"):
            raise ValueError("COUNT takes no target expression")
        target = None
    else:
        if not rest:
            raise ValueError(f"{mode} requires a target expression")
        target = _fd_expr(rest, domains)
        for node in ast.walk(target):
            if isinstance(node, ast.Constant) and type(node.value) is int:
                literals.add(node.value)
    return domains, tuple(parsed_cons), mode, target, literals


def solve_finite(program, prune=True, cap=MAX_NODES):
    try:
        domains, constraints, mode, target, literals = parse_finite(program)
        order = sorted(domains, key=lambda k: (domains[k][1] - domains[k][0], k))
        dom = domains.copy()
        visits = removed = solutions = 0
        aggregate = 0 if mode in ("COUNT", "SUM") else None

        def walk(level):
            nonlocal visits, removed, solutions, aggregate
            visits += 1
            if visits > cap:
                raise TimeoutError
            if (prune or level == len(order)) and not all(_fd_possible(a, op, b, dom) for a, op, b in constraints):
                removed += 1
                return
            if level == len(order):
                solutions += 1
                val = 1 if mode == "COUNT" else _fd_bounds(target, dom)[0]
                if mode in ("COUNT", "SUM"):
                    aggregate += val
                elif aggregate is None or (val < aggregate if mode == "MIN" else val > aggregate):
                    aggregate = val
                return
            name = order[level]
            base = dom[name]
            for v in range(base[0], base[1] + 1):
                dom[name] = (v, v)
                walk(level + 1)
            dom[name] = base

        walk(0)
        return dict(
            answer=str(aggregate) if aggregate is not None else "",
            visits=visits, removed=removed, feasible=solutions,
            domains=domains, literals=sorted(literals),
            error="" if aggregate is not None else "no feasible solution found",
        )
    except TimeoutError:
        return dict(answer="", error="node budget exceeded", visits=cap, feasible=0)
    except (SyntaxError, ValueError, TypeError, RecursionError) as exc:
        return dict(answer="", error=str(exc)[:120], visits=0, feasible=0)


# ==============================================================================
# PART 2: Closed Bounded Iteration / Number-Theory / Recurrence Evaluator
# ==============================================================================

def _eval_closed_expr(node, env, steps):
    steps[0] += 1
    if steps[0] > MAX_LOOP:
        raise TimeoutError("step limit exceeded")
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return _bounded(F(str(node.value)))
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"undefined name: {node.id}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval_closed_expr(node.operand, env, steps)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a = _eval_closed_expr(node.left, env, steps)
        b = _eval_closed_expr(node.right, env, steps)
        if isinstance(node.op, ast.Add): return _bounded(a + b)
        if isinstance(node.op, ast.Sub): return _bounded(a - b)
        if isinstance(node.op, ast.Mult): return _bounded(a * b)
        if isinstance(node.op, ast.Div):
            if b == 0: raise ZeroDivisionError("division by zero")
            return _bounded(a / b)
        if isinstance(node.op, ast.FloorDiv):
            if b == 0: raise ZeroDivisionError("division by zero")
            return _bounded(F(math.floor(a / b)))
        if isinstance(node.op, ast.Mod):
            if a.denominator != 1 or b.denominator != 1 or b == 0:
                raise ValueError("mod requires nonzero integers")
            return F(int(a) % int(b))
        if isinstance(node.op, ast.Pow):
            if b.denominator != 1 or not (-20 <= int(b) <= 64):
                raise ValueError("exponent out of bounds -20..64")
            return _bounded(a ** int(b))
        raise ValueError("unsupported binary op")
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        a = _eval_closed_expr(node.left, env, steps)
        b = _eval_closed_expr(node.comparators[0], env, steps)
        op = node.ops[0]
        ok = (a == b if isinstance(op, ast.Eq) else a != b if isinstance(op, ast.NotEq)
              else a < b if isinstance(op, ast.Lt) else a <= b if isinstance(op, ast.LtE)
              else a > b if isinstance(op, ast.Gt) else a >= b if isinstance(op, ast.GtE) else False)
        return F(1 if ok else 0)
    if isinstance(node, ast.BoolOp):
        vals = [_eval_closed_expr(v, env, steps) != 0 for v in node.values]
        return F(1 if (all(vals) if isinstance(node.op, ast.And) else any(vals)) else 0)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        fn = node.func.id.lower()
        # Iteration forms: sum_i(i, lo, hi, expr), prod_i(i, lo, hi, expr), count_i(i, lo, hi, cond)
        if fn in ("sum_i", "prod_i", "count_i", "min_i", "max_i"):
            if len(node.args) != 4 or not isinstance(node.args[0], ast.Name):
                raise ValueError(f"{fn} expects (var, lo, hi, expr)")
            vname = node.args[0].id
            lo = _eval_closed_expr(node.args[1], env, steps)
            hi = _eval_closed_expr(node.args[2], env, steps)
            if lo.denominator != 1 or hi.denominator != 1 or hi - lo > 10_000:
                raise ValueError(f"{fn} integer range too large (>10000)")
            saved = env.get(vname)
            acc = F(1) if fn == "prod_i" else F(0) if fn in ("sum_i", "count_i") else None
            try:
                for iv in range(int(lo), int(hi) + 1):
                    env[vname] = F(iv)
                    val = _eval_closed_expr(node.args[3], env, steps)
                    if fn == "sum_i": acc = _bounded(acc + val)
                    elif fn == "prod_i": acc = _bounded(acc * val)
                    elif fn == "count_i": acc += F(1 if val != 0 else 0)
                    elif fn == "min_i": acc = val if acc is None or val < acc else acc
                    elif fn == "max_i": acc = val if acc is None or val > acc else acc
            finally:
                if saved is None: env.pop(vname, None)
                else: env[vname] = saved
            if acc is None:
                raise ValueError(f"{fn} over empty range")
            return acc
        args = [_eval_closed_expr(a, env, steps) for a in node.args]
        if fn in ("min", "max"):
            return (min if fn == "min" else max)(args)
        if fn == "abs" and len(args) == 1: return abs(args[0])
        if fn == "floor" and len(args) == 1: return F(math.floor(args[0]))
        if fn == "ceil" and len(args) == 1: return F(math.ceil(args[0]))
        if fn == "sqrt" and len(args) == 1:
            x = args[0]
            if x < 0: raise ValueError("negative sqrt")
            r = F(math.isqrt(x.numerator), math.isqrt(x.denominator))
            if r * r != x: raise ValueError("irrational sqrt")
            return r
        if fn in ("gcd", "lcm") and len(args) >= 2 and all(x.denominator == 1 for x in args):
            return F((math.gcd if fn == "gcd" else math.lcm)(*(int(x) for x in args)))
        if fn in ("choose", "comb") and len(args) == 2 and all(x.denominator == 1 for x in args):
            n, k = int(args[0]), int(args[1])
            if not (0 <= k <= n <= 500): raise ValueError("comb bounds")
            return _bounded(math.comb(n, k))
        if fn == "perm" and len(args) == 2 and all(x.denominator == 1 for x in args):
            n, k = int(args[0]), int(args[1])
            if not (0 <= k <= n <= 200): raise ValueError("perm bounds")
            return _bounded(math.perm(n, k))
        if fn == "fact" and len(args) == 1 and args[0].denominator == 1:
            n = int(args[0])
            if not (0 <= n <= 100): raise ValueError("fact bounds")
            return _bounded(math.factorial(n))
        if fn == "modpow" and len(args) == 3 and all(x.denominator == 1 for x in args):
            a, b, m = map(int, args)
            if m <= 0 or b < 0: raise ValueError("modpow bounds")
            return F(pow(a, b, m))
        if fn == "modinv" and len(args) == 2 and all(x.denominator == 1 for x in args):
            return F(pow(int(args[0]), -1, int(args[1])))
        if fn == "isprime" and len(args) == 1 and args[0].denominator == 1:
            return F(1 if _is_prime(int(args[0])) else 0)
        if fn == "numdiv" and len(args) == 1 and args[0].denominator == 1:
            return F(len(_divisors(int(args[0]))))
        if fn == "sumdiv" and len(args) == 1 and args[0].denominator == 1:
            return _bounded(sum(_divisors(int(args[0]))))
        if fn == "totient" and len(args) == 1 and args[0].denominator == 1:
            return F(_totient(int(args[0])))
        if fn == "fibmod" and len(args) == 2 and all(x.denominator == 1 for x in args):
            return F(_fibmod(int(args[0]), int(args[1])))
        raise ValueError(f"unknown function: {fn}")
    raise ValueError("unsupported closed expression")


def execute_safe(program, question=""):
    """Unified closed exact engine: dispatches finite-domain models, linear/1D systems, or closed loops."""
    src = program.strip()
    if not src:
        return dict(answer="", error="empty program", mode="none")
    # 1. Finite-domain constraint model (starts with VAR ...)
    if re.match(r"(?i)^VAR\s+", src):
        res = solve_finite(src, prune=True)
        res["mode"] = "finite"
        return res
    # 2. Try Stage 1 exact rational RREF / 1D algebraic / integer-bound solver first
    lin = execute_linear(src, question, bind=False)
    if lin["answer"]:
        lin["mode"] = "linear"
        return lin
    # 3. Try closed sequential assignments + bounded iterations / number theory (e.g. a=1; ?sum_i(i,1,100,i%7==0))
    try:
        clean = src.replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**")
        lines = [ln.strip() for ln in clean.strip(" ;").split(";") if ln.strip()]
        if not 1 <= len(lines) <= 20 or not lines[-1].startswith("?"):
            return dict(answer="", error=lin.get("error", "invalid program"), mode="closed")
        env = {}
        steps = [0]
        for ln in lines[:-1]:
            m = re.fullmatch(r"([a-zA-Z][a-zA-Z0-9_]{0,20})\s*=\s*(.+)", ln)
            if not m:
                return dict(answer="", error=lin.get("error", "invalid assignment"), mode="closed")
            name, rhs = m.groups()
            env[name] = _eval_closed_expr(ast.parse(rhs.strip(), mode="eval").body, env, steps)
        ans = _eval_closed_expr(ast.parse(lines[-1][1:].strip(), mode="eval").body, env, steps)
        return dict(answer=str(ans), error="", mode="closed", steps=steps[0])
    except (ValueError, ZeroDivisionError, SyntaxError, TimeoutError, OverflowError, RecursionError) as exc:
        return dict(answer="", error=str(exc)[:120], mode="closed")
