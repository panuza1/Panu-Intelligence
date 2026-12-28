"""Small, closed arithmetic language with exact rational linear and 1D algebraic constraints.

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
    require(max(v.numerator.bit_length(), v.denominator.bit_length()) <= 512, "value too large")
    return v


def mentions(question):
    """Bind an explicit numeric quantity only when it occurs once in the text."""
    tokens = re.findall(r"(?<![a-zA-Z0-9.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|(?<!\d)\.\d+", question)
    return tuple(F(s.replace(",", "")) for s in tokens if len(s) <= 24)


def _strip_thousands_commas(src):
    """Remove thousands separators like 1,000 outside multi-arg function calls."""
    out = []
    fn_depth = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "(":
            # Check if preceded by a multi-argument function name.
            prefix = "".join(out).rstrip()
            is_multi = bool(re.search(r"\b(?:min|max|choose)$", prefix))
            fn_depth.append(is_multi)
            out.append(ch)
            i += 1
        elif ch == ")":
            if fn_depth:
                fn_depth.pop()
            out.append(ch)
            i += 1
        elif ch == "," and not any(fn_depth):
            # Strip comma only when it is part of a thousands-grouped number.
            if out and out[-1].isdigit() and i + 3 < n and src[i + 1:i + 4].isdigit() and (
                    i + 4 == n or not src[i + 4].isdigit()):
                i += 1
                continue
            out.append(ch)
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _normalize_expr(src):
    """Normalize safe math notation (currency, thousands, implicit multiplication)."""
    src = src.strip()
    src = re.sub(r"\$(?=\d|\.\d)", "", src)
    src = _strip_thousands_commas(src)
    # Implicit multiplication: 2(x+1) -> 2*(x+1), 2x -> 2*x, (a)(b) -> (a)*(b), (a)x -> (a)*x.
    # Preserve identifiers like x2 and leave scientific notation (e.g. 1e300) for parse() to reject.
    src = re.sub(r"(?<![a-zA-Z0-9_.])(\d+(?:\.\d+)?)\s*\(", r"\1*(", src)
    src = re.sub(r"(?<![a-zA-Z0-9_.])(\d+(?:\.\d+)?)\s*([a-zA-Z][a-zA-Z0-9_]*)",
                 lambda m: m.group(0) if re.fullmatch(r"[eE]\d+", m.group(2)) else m.group(1) + "*" + m.group(2), src)
    src = re.sub(r"\)\s*\(", ")*(", src)
    src = re.sub(r"\)\s*([a-zA-Z0-9])", r")*\1", src)
    return src


@dataclass
class Linear:
    value: F
    coeff: dict

    def scale(self, k):
        return Linear(bounded(self.value * k), {n: bounded(v * k) for n, v in self.coeff.items() if k * v})

    def plus(self, other):
        d = self.coeff.copy()
        for n, v in other.coeff.items():
            d[n] = bounded(d.get(n, F(0)) + v)
            if not d[n]:
                del d[n]
        return Linear(bounded(self.value + other.value), d)

    def number(self):
        if self.coeff:
            raise ValueError("unresolved variable(s): " + ", ".join(sorted(self.coeff)))
        return self.value


def scalar(v):
    return Linear(bounded(F(v)), {})


def _poly_add(a, b, sign=1):
    n = max(len(a), len(b))
    res = [bounded((a[i] if i < len(a) else F(0)) + sign * (b[i] if i < len(b) else F(0))) for i in range(n)]
    while len(res) > 1 and res[-1] == 0:
        res.pop()
    return tuple(res)


def _poly_mul(a, b):
    deg = (len(a) - 1) + (len(b) - 1)
    require(deg <= 2, "nonlinear degree exceeds quadratic")
    res = [F(0)] * (deg + 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            res[i + j] = bounded(res[i + j] + x * y)
    while len(res) > 1 and res[-1] == 0:
        res.pop()
    return tuple(res)


def _poly_eval(p, x):
    acc = F(0)
    for c in reversed(p):
        acc = bounded(acc * x + c)
    return acc


def _exact_sqrt(x):
    if x < 0:
        return None
    root = F(math.isqrt(x.numerator), math.isqrt(x.denominator))
    return root if root * root == x else None


def function(name, args):
    if name in ("min", "max"):
        require(1 <= len(args) <= 12, "min or max arity")
        return (min if name == "min" else max)(args)
    if name == "choose":
        require(len(args) == 2 and all(n.denominator == 1 for n in args)
                and 0 <= args[1] <= args[0] <= 200, "choose requires small integers")
        return math.comb(*map(int, args))
    if name in ("gcd", "lcm"):
        require(2 <= len(args) <= 6 and all(n.denominator == 1 for n in args), f"{name} requires integers")
        ints = [int(n) for n in args]
        return math.gcd(*ints) if name == "gcd" else math.lcm(*ints)
    require(len(args) == 1, "expected one function argument")
    x = args[0]
    if name == "fact":
        require(x.denominator == 1 and 0 <= x <= 50, "fact requires integer 0..50")
        return math.factorial(int(x))
    if name == "sqrt":
        root = _exact_sqrt(x)
        require(root is not None, "negative or irrational square root")
        return root
    require(name in ("ceil", "floor", "abs"), "unknown function")
    return {"ceil": math.ceil, "floor": math.floor, "abs": abs}[name](x)


class Program:
    def __init__(self, source, question, override=None, bind=True):
        require(0 < len(source) <= 600, "missing or oversized program")
        self.inputs = mentions(question)
        current = self.inputs if override is None else tuple(map(F, override))
        require(len(current) == len(self.inputs), "incorrect parameter count")
        self.binding = {x: y for x, y in zip(self.inputs, current) if self.inputs.count(x) == 1} if bind else {}
        self.literals = set()
        self.names = set()
        self.operators = 0
        self.env = {}
        self.linear_env = {}
        self.constraints = []
        self.bound_query = None
        source = (source.replace("×", "*").replace("·", "*").replace("÷", "/")
                        .replace("−", "-").replace("–", "-").replace("—", "-")
                        .replace("≤", "<=").replace("≥", ">=").replace("^", "**"))
        source = re.sub(r"(\d+(?:\.\d+)?)%", r"(\1/100)", source)
        source = re.sub(r"\b([a-zA-Z][a-zA-Z0-9_]*)%", r"(\1/100)", source)
        lines = [line.strip() for line in source.strip(" ;").split(";") if line.strip()]
        require(1 <= len(lines) <= 16, "empty program or too many constraints")
        last = lines.pop()
        require(last.startswith("?"), "end with ? followed by the target expression")
        self.target = last[1:].strip()
        m = re.fullmatch(r"(minint|maxint)\(\s*([a-zA-Z][a-zA-Z0-9_]*)\s*\)", self.target)
        if m:
            self.bound_query, self.target = m.groups()
        self.query = None
        alias = {}
        seen_lhs = set()
        step_id = 0
        def apply_alias(expr_str):
            if not alias:
                return expr_str
            return re.sub(r"\b([a-zA-Z][a-zA-Z0-9_]*)\b", lambda m: alias.get(m.group(1), m.group(1)), expr_str)
        for line in lines:
            aug = re.fullmatch(r"([a-zA-Z][a-zA-Z0-9_]*)\s*(\+=|-=|\*=|/=)\s*(.+)", line)
            if aug:
                var, aop, rhs = aug.groups()
                require(var in seen_lhs, "augmented update on undefined variable")
                prev_name = alias.get(var, var)
                rhs_sub = apply_alias(rhs)
                step_id += 1
                new_name = f"{var}__s{step_id}"
                alias[var] = new_name
                seen_lhs.add(var)
                self.constraints.append((self.parse(new_name), "=", self.parse(f"({prev_name}) {aop[0]} ({rhs_sub})")))
                continue
            parts = re.split(r"(<=|>=|==|<|>|=)", line)
            require(len(parts) >= 3 and len(parts) % 2 == 1 and len(parts) <= 7, "one relation per statement")
            for idx in range(0, len(parts) - 2, 2):
                a, op, b = parts[idx], parts[idx + 1], parts[idx + 2]
                for side in (a, b):
                    for nm in re.findall(r"\b([a-zA-Z][a-zA-Z0-9_]*)\b", side):
                        if nm not in ("min", "max", "choose", "gcd", "lcm", "fact", "sqrt", "ceil", "floor", "abs", "minint", "maxint"):
                            seen_lhs.add(nm)
                self.constraints.append((self.parse(apply_alias(a)), op, self.parse(apply_alias(b))))
        if self.bound_query:
            self.target = alias.get(self.target, self.target)
        else:
            self.target = apply_alias(self.target)
        self.query = self.parse(self.target)
        require(len(self.names) <= 20, "too many unknowns")

    def parse(self, src):
        src = _normalize_expr(src)
        require(bool(src) and re.fullmatch(r"[a-zA-Z0-9_ +*/(),.-]+", src), "unsupported expression characters")
        root = ast.parse(src, mode="eval").body
        require(sum(1 for _ in ast.walk(root)) <= 100, "expression too complex")
        for node in ast.walk(root):
            if isinstance(node, ast.Constant):
                token = ast.get_source_segment(src, node)
                require(token is not None and len(token) <= 24
                        and re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)", token), "decimal literals only")
                node.exact = F(token)
                self.literals.add(node.exact)
            if isinstance(node, ast.Name):
                require(re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,27}", node.id), "invalid variable name")
                self.names.add(node.id)
            if isinstance(node, (ast.BinOp, ast.Call)):
                self.operators += 1
        return root

    def _substitute_linear(self, lin):
        """Substitute any newly resolved scalar or linear definitions into lin."""
        val = lin.value
        coeff = {}
        for name, k in lin.coeff.items():
            if name in self.env:
                val = bounded(val + k * self.env[name])
            elif name in self.linear_env:
                sub = self.linear_env[name]
                val = bounded(val + k * sub.value)
                for u, c in sub.coeff.items():
                    coeff[u] = bounded(coeff.get(u, F(0)) + k * c)
                    if not coeff[u]:
                        del coeff[u]
            else:
                coeff[name] = bounded(coeff.get(name, F(0)) + k)
                if not coeff[name]:
                    del coeff[name]
        return Linear(val, coeff)

    def _sync_env(self):
        changed = True
        while changed:
            changed = False
            for name in list(self.linear_env):
                sub = self._substitute_linear(self.linear_env[name])
                self.linear_env[name] = sub
                if not sub.coeff and name not in self.env:
                    self.env[name] = sub.value
                    changed = True

    def expr(self, node):
        if isinstance(node, ast.Constant):
            return scalar(self.binding.get(node.exact, node.exact))
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return scalar(self.env[node.id])
            if node.id in self.linear_env:
                return self._substitute_linear(self.linear_env[node.id])
            return Linear(F(0), {node.id: F(1)})
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
            return self.expr(node.operand).scale(-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            return scalar(function(node.func.id, [self.expr(a).number() for a in node.args]))
        if isinstance(node, ast.BinOp):
            a, b = self.expr(node.left), self.expr(node.right)
            if isinstance(node.op, ast.Add):
                return a.plus(b)
            if isinstance(node.op, ast.Sub):
                return a.plus(b.scale(-1))
            if isinstance(node.op, ast.Mult):
                return a.scale(b.number()) if a.coeff else b.scale(a.value)
            if isinstance(node.op, ast.Div):
                if not b.coeff:
                    return a.scale(1 / b.number())
                # Exact cancellation for homogeneous ratios (e.g., 0.96*p / p).
                if a.value == 0 and b.value == 0 and set(a.coeff) == set(b.coeff) and b.coeff:
                    ratios = {bounded(a.coeff[k] / b.coeff[k]) for k in b.coeff}
                    if len(ratios) == 1:
                        return scalar(next(iter(ratios)))
                raise ValueError("nonlinear expression with unresolved variables")
            if isinstance(node.op, ast.Pow):
                k = b.number()
                require(k.denominator == 1 and -12 <= k <= 12, "power outside supported bounds")
                return scalar(a.number() ** int(k))
        raise ValueError("unsupported operation")

    def _rational_1d(self, node, var):
        """Evaluate AST as exact rational function P(var)/Q(var) of degree <= 2."""
        if isinstance(node, ast.Constant):
            return (bounded(self.binding.get(node.exact, node.exact)),), (F(1),)
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return (self.env[node.id],), (F(1),)
            if node.id in self.linear_env:
                lin = self._substitute_linear(self.linear_env[node.id])
                require(set(lin.coeff) <= {var}, "multiple unresolved variables")
                c1 = lin.coeff.get(var, F(0))
                return ((lin.value, c1) if c1 else (lin.value,)), (F(1),)
            require(node.id == var, "multiple unresolved variables")
            return (F(0), F(1)), (F(1),)
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
            p, q = self._rational_1d(node.operand, var)
            return (_poly_mul(p, (F(-1),)) if isinstance(node.op, ast.USub) else p), q
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            return (scalar(function(node.func.id, [self.expr(a).number() for a in node.args])).value,), (F(1),)
        if isinstance(node, ast.BinOp):
            p1, q1 = self._rational_1d(node.left, var)
            p2, q2 = self._rational_1d(node.right, var)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                sign = 1 if isinstance(node.op, ast.Add) else -1
                return _poly_add(_poly_mul(p1, q2), _poly_mul(p2, q1), sign), _poly_mul(q1, q2)
            if isinstance(node.op, ast.Mult):
                return _poly_mul(p1, p2), _poly_mul(q1, q2)
            if isinstance(node.op, ast.Div):
                require(not (len(p2) == 1 and p2[0] == 0), "division by zero")
                return _poly_mul(p1, q2), _poly_mul(q1, p2)
            if isinstance(node.op, ast.Pow):
                require(len(p2) == 1 and len(q2) == 1, "variable exponent unsupported")
                k = bounded(p2[0] / q2[0])
                require(k.denominator == 1 and -2 <= k <= 2, "nonlinear power outside bounds")
                ki = int(k)
                if ki == 0:
                    return (F(1),), (F(1),)
                if ki < 0:
                    p1, q1 = q1, p1
                    ki = -ki
                rp, rq = p1, q1
                for _ in range(ki - 1):
                    rp, rq = _poly_mul(rp, p1), _poly_mul(rq, q1)
                return rp, rq
        raise ValueError("unsupported operation")

    def _free_vars(self, node):
        names = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Name):
                if n.id in self.env:
                    continue
                if n.id in self.linear_env:
                    names.update(self._substitute_linear(self.linear_env[n.id]).coeff)
                else:
                    names.add(n.id)
        return names

    def _try_solve_1d(self, a, b):
        """Solve a single-variable rational/quadratic equality when a unique rational root fits."""
        vars_ = self._free_vars(a) | self._free_vars(b)
        if len(vars_) != 1:
            return False
        var = next(iter(vars_))
        try:
            p1, q1 = self._rational_1d(a, var)
            p2, q2 = self._rational_1d(b, var)
            poly = _poly_add(_poly_mul(p1, q2), _poly_mul(p2, q1), -1)
        except (ValueError, ZeroDivisionError):
            return False
        if len(poly) == 1:
            require(poly[0] == 0, "inconsistent equality")
            return False
        roots = []
        if len(poly) == 2:
            c0, c1 = poly
            roots = [bounded(-c0 / c1)]
        elif len(poly) == 3:
            c0, c1, c2 = poly
            disc = bounded(c1 * c1 - 4 * c2 * c0)
            root_d = _exact_sqrt(disc)
            if root_d is None:
                return False
            r1 = bounded((-c1 + root_d) / (2 * c2))
            r2 = bounded((-c1 - root_d) / (2 * c2))
            roots = [r1] if r1 == r2 else [r1, r2]
        # Filter out roots that zero denominators or contradict inequality constraints.
        valid = []
        for r in roots:
            if _poly_eval(q1, r) == 0 or _poly_eval(q2, r) == 0:
                continue
            saved_env = self.env.copy()
            saved_lin = self.linear_env.copy()
            ok = True
            try:
                self.env[var] = r
                self._sync_env()
                for ca, cop, cb in self.constraints:
                    if cop in ("<=", ">=", "<", ">"):
                        if not (self._free_vars(ca) | self._free_vars(cb)):
                            gap = self.difference(ca, cb).number()
                            if not ((cop == "<=" and gap <= 0) or (cop == ">=" and gap >= 0)
                                    or (cop == "<" and gap < 0) or (cop == ">" and gap > 0)):
                                ok = False
                                break
            except (ValueError, ZeroDivisionError):
                ok = False
            finally:
                self.env = saved_env
                self.linear_env = saved_lin
            if ok:
                valid.append(r)
        if len(valid) == 1:
            self.env[var] = valid[0]
            self._sync_env()
            return True
        return False

    def difference(self, a, b):
        return self.expr(a).plus(self.expr(b).scale(-1))

    def solve(self):
        # Substitute resolved quantities first, including nonlinear arithmetic
        # on earlier definitions and 1D rational/quadratic equations.
        pending = [(a, b) for a, op, b in self.constraints if op in ("=", "==")]
        while pending:
            prev = len(pending)
            later = []
            progressed = False
            for a, b in pending:
                try:
                    eq = self.difference(a, b)
                except ValueError as e:
                    if not (str(e).startswith("nonlinear") or str(e).startswith("unresolved")):
                        raise
                    if self._try_solve_1d(a, b):
                        progressed = True
                        continue
                    later.append((a, b))
                    continue
                if not eq.coeff:
                    require(eq.value == 0, "inconsistent equality")
                    progressed = True
                elif len(eq.coeff) == 1:
                    name, k = next(iter(eq.coeff.items()))
                    val = bounded(-eq.value / k)
                    if name in self.env:
                        require(self.env[name] == val, "inconsistent equality")
                    self.env[name] = val
                    self._sync_env()
                    progressed = True
                else:
                    later.append((a, b))
            pending = later
            if not progressed and pending:
                linear_rows = []
                nonlinear_left = []
                for a, b in pending:
                    try:
                        linear_rows.append(self.difference(a, b))
                    except ValueError as e:
                        if not (str(e).startswith("nonlinear") or str(e).startswith("unresolved")):
                            raise
                        nonlinear_left.append((a, b))
                if linear_rows:
                    before = (len(self.env), len(self.linear_env))
                    self.eliminate(linear_rows)
                    self._sync_env()
                    if nonlinear_left and (len(self.env), len(self.linear_env)) != before:
                        pending = nonlinear_left
                        continue
                if nonlinear_left:
                    # Try 1D rational/quadratic pass after linear substitution.
                    if any(self._try_solve_1d(a, b) for a, b in nonlinear_left):
                        pending = nonlinear_left
                        continue
                    raise ValueError("nonlinear expression with unresolved variables")
                break
        if self.bound_query:
            self.optimize()
            self._sync_env()
        # Independent substitution check for all constraints when fully resolved,
        # or symbolic check when a free scaling variable cancels out in the query.
        result = self.expr(self.query).number()
        for a, op, b in self.constraints:
            diff = self.difference(a, b)
            if diff.coeff:
                # Allow unfixed scale variables only if equality is identically satisfied after RREF.
                raise ValueError("not enough independent equations")
            gap = diff.value
            ok = (gap <= 0 if op == "<=" else gap >= 0 if op == ">="
                  else gap < 0 if op == "<" else gap > 0 if op == ">" else gap == 0)
            require(ok, "solution contradicts a constraint")
        return result

    def eliminate(self, rows):
        """Reduced row echelon form over Q. Keeps optimization target free if needed."""
        names = sorted(set().union(*(r.coeff.keys() for r in rows)))
        if self.bound_query and self.target in names:
            names.remove(self.target)
            names.append(self.target)
        pivots = {}
        for name in names:
            i = next((j for j, r in enumerate(rows) if name in r.coeff), None)
            if i is None:
                continue
            pivot = rows.pop(i)
            pivot = pivot.scale(1 / pivot.coeff[name])

            def cancel(r):
                return r.plus(pivot.scale(-r.coeff[name])) if name in r.coeff else r

            rows = [cancel(r) for r in rows]
            pivots = {k: cancel(r) for k, r in pivots.items()}
            pivots[name] = pivot
        require(all(not r.coeff and r.value == 0 for r in rows), "inconsistent equations")
        for k, r in pivots.items():
            other = {u: -c for u, c in r.coeff.items() if u != k}
            if not other:
                if k in self.env:
                    require(self.env[k] == -r.value, "inconsistent equations")
                self.env[k] = -r.value
            else:
                self.linear_env[k] = Linear(-r.value, other)

    def optimize(self):
        """Project linear inequalities onto a single remaining integer variable."""
        target = self.target
        if target in self.env:
            require(self.env[target].denominator == 1, "target is not an integer")
            return
        lo, hi = [], []
        for a, op, b in self.constraints:
            if op not in ("<=", ">=", "<", ">"):
                continue
            r = self.difference(a, b)
            strict = op in ("<", ">")
            if op in (">=", ">"):
                r = r.scale(-1)
            if not r.coeff:
                require((r.value < 0 if strict else r.value <= 0), "infeasible bound")
                continue
            require(set(r.coeff) == {target}, "use one free variable for integer bounds")
            slope = r.coeff[target]
            bound = -r.value / slope
            if slope > 0:
                hi.append(math.ceil(bound) - 1 if strict else math.floor(bound))
            else:
                lo.append(math.floor(bound) + 1 if strict else math.ceil(bound))
        require(not lo or not hi or max(lo) <= min(hi), "empty integer interval")
        options = lo if self.bound_query == "minint" else hi
        require(options, "missing bound for integer objective")
        self.env[target] = bounded(F(max(lo) if options is lo else min(hi)))

    def dangling_vars(self):
        """Return variables defined in a single constraint and never referenced elsewhere."""
        counts = {}
        for a, _, b in self.constraints:
            seen = {n.id for n in ast.walk(a) if isinstance(n, ast.Name)} | {
                n.id for n in ast.walk(b) if isinstance(n, ast.Name)}
            for name in seen:
                counts[name] = counts.get(name, 0) + 1
        query_names = {n.id for n in ast.walk(self.query) if isinstance(n, ast.Name)}
        if self.bound_query:
            query_names.add(self.target)
        return sorted(name for name, c in counts.items() if c == 1 and name not in query_names)


def execute(source, question, override=None, bind=True):
    try:
        p = Program(source, question, override, bind)
        value = p.solve()
        return dict(answer=str(value), error="", used=sorted(map(str, p.literals)),
                    missing=sorted(map(str, set(p.inputs) - p.literals)),
                    variables={k: str(v) for k, v in sorted(p.env.items())},
                    dangling=p.dangling_vars(),
                    constraints=len(p.constraints), ops=p.operators)
    except (ValueError, ZeroDivisionError, SyntaxError, OverflowError, RecursionError) as exc:
        return dict(answer="", error=str(exc)[:100])
