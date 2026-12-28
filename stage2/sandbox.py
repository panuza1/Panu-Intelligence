"""AST-whitelisted, subprocess-isolated exact Python + SymPy CAS math executor and canonical answer parser.

Never executes arbitrary system code: only pure-math stdlib modules and SymPy are allowed;
dunder/private attribute access, file/OS builtins, and unsafe modules are strictly rejected,
with a hard subprocess wall-clock timeout.
"""
import ast
from fractions import Fraction as F
import json
import math
import re
import subprocess
import sys

ALLOWED_MODULES = ("math", "fractions", "itertools", "functools", "collections", "decimal", "cmath", "sympy")
ALLOWED_BUILTINS = {
    "abs", "all", "any", "bin", "bool", "chr", "complex", "dict", "divmod", "enumerate",
    "filter", "float", "frozenset", "hex", "int", "isinstance", "iter", "len", "list", "map",
    "max", "min", "next", "oct", "ord", "pow", "print", "range", "reversed", "round", "set",
    "slice", "sorted", "str", "sum", "tuple", "zip",
}
BANNED_NAMES = {
    "__import__", "eval", "exec", "compile", "open", "input", "globals", "locals",
    "vars", "dir", "getattr", "setattr", "delattr", "hasattr", "breakpoint", "help",
    "memoryview", "type", "object", "super", "classmethod", "staticmethod", "property",
}

RUNNER_CODE = r'''
import cmath, collections, decimal, fractions, functools, itertools, json, math, sys
from fractions import Fraction
import sympy as sp

code = sys.stdin.read()
safe_builtins = {k: getattr(__builtins__, k) if not isinstance(__builtins__, dict) else __builtins__[k]
                 for k in %r}
allowed_mods = {
    "math": math, "fractions": fractions, "itertools": itertools, "functools": functools,
    "collections": collections, "decimal": decimal, "cmath": cmath, "sympy": sp,
}
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in allowed_mods:
        raise ImportError(f"disallowed module: {name}")
    mod = allowed_mods[root]
    if "." in name:
        for part in name.split(".")[1:]:
            if part.startswith("_"):
                raise ImportError(f"disallowed submodule: {name}")
            mod = getattr(mod, part)
    return mod
safe_builtins["__import__"] = _safe_import

env = {
    "__builtins__": safe_builtins,
    "math": math, "cmath": cmath, "fractions": fractions, "Fraction": Fraction,
    "itertools": itertools, "functools": functools, "collections": collections,
    "decimal": decimal, "Decimal": decimal.Decimal,
    "sp": sp, "sympy": sp,
    "symbols": sp.symbols, "Symbol": sp.Symbol, "Eq": sp.Eq, "solve": sp.solve,
    "nsolve": sp.nsolve, "simplify": sp.simplify, "expand": sp.expand, "factor": sp.factor,
    "Rational": sp.Rational, "Integer": sp.Integer, "Matrix": sp.Matrix, "Poly": sp.Poly,
    "S": sp.S, "oo": sp.oo, "I": sp.I, "Abs": sp.Abs,
    "gcd": math.gcd, "lcm": math.lcm, "comb": math.comb, "perm": math.perm,
    "factorial": math.factorial, "isqrt": math.isqrt, "sqrt": math.sqrt,
    "floor": math.floor, "ceil": math.ceil, "pi": math.pi,
    "Counter": collections.Counter, "defaultdict": collections.defaultdict, "deque": collections.deque,
    "lru_cache": functools.lru_cache, "cache": functools.cache,
    "product": itertools.product, "permutations": itertools.permutations, "combinations": itertools.combinations,
}
captured = []
def _print(*args, **kwargs):
    if len(captured) < 64:
        captured.append(" ".join(str(a) for a in args))
env["print"] = _print

def _format_val(val):
    if isinstance(val, (list, tuple, set)) and len(val) == 1:
        val = next(iter(val))
    if isinstance(val, bool):
        return ""
    if isinstance(val, int):
        return str(val)
    if isinstance(val, Fraction):
        return str(val)
    if isinstance(val, sp.Basic):
        val = sp.simplify(val)
        if val.is_Integer:
            return str(int(val))
        if val.is_Rational:
            return str(Fraction(int(val.p), int(val.q)))
        if val.is_number and val.is_real is not False:
            try:
                fv = complex(val.evalf(20))
                if abs(fv.imag) < 1e-9 and math.isfinite(fv.real):
                    val = fv.real
                else:
                    return str(val)
            except Exception:
                return str(val)
        else:
            return str(val)
    if isinstance(val, float):
        if math.isfinite(val):
            if abs(val - round(val)) < 1e-8:
                return str(int(round(val)))
            frac = Fraction(val).limit_denominator(10000)
            return str(frac) if abs(float(frac) - val) < 1e-8 else f"{val:.12g}"
        return ""
    return str(val).strip() if val is not None else ""

try:
    exec(compile(code, "<math>", "exec"), env, env)
    ans = None
    for key in ("ANSWER", "answer", "result", "ans"):
        if key in env and env[key] is not None and not callable(env[key]):
            ans = env[key]
            break
    if ans is None and captured:
        ans = captured[-1].strip()
    ans_str = _format_val(ans)
    sys.stdout.write(json.dumps({"ok": True, "raw": ans_str, "lines": captured[-4:]}))
except Exception as exc:
    sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:160], "lines": captured[-2:]}))
''' % (sorted(ALLOWED_BUILTINS),)


def canonical_math_answer(raw):
    """Parse integer or exact rational answer (including LaTeX \\frac, \\dfrac, decimals, commas)."""
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s or len(s) > 120:
        return ""
    s = s.replace("\u2212", "-").replace("\u2013", "-").replace("$", "").strip()
    s = re.sub(r"\\left|\\right|\\,|\\!|\\ |\\text\{[^}]*\}|\\%", "", s).strip()
    for _ in range(3):
        m = re.fullmatch(r"\\boxed\{(.+)\}", s)
        if m:
            s = m.group(1).strip()
        else:
            break
    s = s.strip(" .;*`")
    m = re.fullmatch(r"([+-]?)\\(?:d|t)?frac\{\s*([+-]?\d+)\s*\}\{\s*(\d+)\s*\}", s)
    if m:
        sign = -1 if m.group(1) == "-" else 1
        num, den = int(m.group(2)), int(m.group(3))
        if den == 0:
            return ""
        return str(F(sign * num, den))
    m = re.fullmatch(r"([+-]?)\\(?:d|t)?frac\s*([0-9])\s*([1-9])", s)
    if m:
        sign = -1 if m.group(1) == "-" else 1
        return str(F(sign * int(m.group(2)), int(m.group(3))))
    s = s.replace(",", "")
    if re.fullmatch(r"[+-]?\d+/\d+", s):
        num, den = map(int, s.split("/"))
        if den == 0:
            return ""
        return str(F(num, den))
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", s):
        return str(F(s))
    return ""


def read_math_response(text):
    """Extract final numeric/rational answer from CoT output (FINAL:, \\boxed{}, or last Answer: line)."""
    if not text:
        return dict(answer="", route="missing")
    finals = re.findall(r"(?im)^[ \t*#>-]*FINAL\*{0,2}\s*:\*{0,2}\s*(.+)$", text)
    if finals:
        ans = canonical_math_answer(finals[-1])
        if ans:
            return dict(answer=ans, route="final")
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})+)\}", text)
    if boxed:
        ans = canonical_math_answer(boxed[-1])
        if ans:
            return dict(answer=ans, route="boxed")
    ans_lines = re.findall(r"(?im)^[ \t*#>-]*(?:final\s+answer|answer)\*{0,2}\s*[:=]\*{0,2}\s*(.+)$", text)
    if ans_lines:
        ans = canonical_math_answer(ans_lines[-1])
        if ans:
            return dict(answer=ans, route="answer_line")
    return dict(answer="", route="invalid")


def extract_python_code(text):
    """Extract Python code block from ```python ... ``` or raw script."""
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*)$", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    if re.search(r"(?m)^(?:ANSWER|answer|result|for |def |from |import |print\()", text):
        return text.strip()
    return ""


def _validate_ast(code):
    """Strict AST safety check: allow only pure-math stdlib & sympy imports; ban unsafe calls/dunders."""
    if not code or len(code) > 4000:
        raise ValueError("empty or oversized script")
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_MODULES:
                    raise ValueError(f"disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if not node.module or node.module.split(".")[0] not in ALLOWED_MODULES:
                raise ValueError(f"disallowed import from: {node.module}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"private attribute disallowed: {node.attr}")
        elif isinstance(node, ast.Name) and (node.id in BANNED_NAMES or node.id.startswith("__")):
            raise ValueError(f"disallowed identifier: {node.id}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(node.right.value) > 5000:
                    raise ValueError("exponent too large")
    return ast.unparse(tree)


def run_sandbox(code, timeout=4.0):
    """Execute AST-validated pure-math/SymPy Python script in an isolated subprocess."""
    try:
        safe_code = _validate_ast(code)
    except (SyntaxError, ValueError) as exc:
        return dict(answer="", raw="", error=f"AST: {exc}"[:140], ok=False)
    if not safe_code.strip():
        return dict(answer="", raw="", error="empty code body", ok=False)
    try:
        proc = subprocess.run(
            [sys.executable, "-E", "-c", RUNNER_CODE],
            input=safe_code,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return dict(answer="", raw="", error=f"TimeoutExpired: execution exceeded {timeout}s", ok=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        err = (proc.stderr or proc.stdout or f"returncode={proc.returncode}").strip()[:140]
        return dict(answer="", raw="", error=err, ok=False)
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return dict(answer="", raw="", error="invalid sandbox output", ok=False)
    if not data.get("ok"):
        return dict(answer="", raw="", error=data.get("error", "execution failed")[:140], ok=False)
    raw = data.get("raw", "")
    ans = canonical_math_answer(raw)
    if not ans:
        return dict(answer="", raw=raw[:80], error=f"non-numeric output: {raw[:60]!r}", ok=False)
    if max(F(ans).numerator.bit_length(), F(ans).denominator.bit_length()) > 256:
        return dict(answer="", raw="", error="numeric overflow (>256 bits)", ok=False)
    return dict(answer=ans, raw=raw[:80], error="", ok=True)
