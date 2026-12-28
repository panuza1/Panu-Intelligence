"""Dual-Paradigm Neuro-Symbolic Verification (DP-NSV):
Fast direct translation, symbolic verification, targeted diagnostic repair,
complementary Plan-then-Model cross-check, and exact-trace adjudication strictly within 256 tokens.
"""
from fractions import Fraction as F
import re
import time
from panu.transfer import select

from .solver import execute, mentions

HEADER = """Translate a word problem into a short mathematical model for an exact solver. Output ONE line only:
MODEL: var1=expr1; var2=expr2; ?target
Every statement before ? MUST contain =, <=, or >= (for a single formula with no variables, write ONLY MODEL: ?expr). Define short variables step by step; copy original numbers without thousands commas or mental arithmetic (write 20% as 20/100). Convert units explicitly (12 in=1 ft, 100 cents=1 dollar, 60 min=1 hr). Simultaneous linear equations and 1D rational/quadratic equations are solved automatically. Check that ?target matches the exact quantity and unit asked.
Examples:
18 maps per drawer, 7 drawers, discard 20 percent. How many remain?
MODEL: total=18*7; rem=total*(1-20/100); ?rem
Twice a number plus 9 is 43. What is the number?
MODEL: 2*x+9=43; ?x
30 seats at two prices 4 and 9, total receipts 175. How many at the lower price?
MODEL: x+y=30; 4*x+9*y=175; ?x
A shelf is 67 cm long. How many 8 cm books fit?
MODEL: 8*x<=67; ?maxint(x)
Use minint(x) or maxint(x) only with a bound on x. Also allowed: floor, ceil, abs, min, max, sqrt, choose, fact, gcd, lcm, ^.
"""

PLAN_HEADER = """Translate the word problem into a short mathematical model for an exact symbolic solver.
First write 2 to 3 ultra-short bullet lines (max 35 words total, NO arithmetic computation) mapping:
- Entities/counts and unit conversions (12 in=1 ft, 100 cents=1 dollar, 60 min=1 hr, 7 days=1 wk)
- Key relations (who has more, transfers, ratios, percentages as p/100)
- Exact target quantity and unit asked
Then end with ONE line:
MODEL: var1=expr1; var2=expr2; ?target
Strict rules: EVERY statement before ? MUST contain =, <=, or >= (for a single formula write ONLY MODEL: ?expr, never expr; ?expr). Copy original numbers without mental simplification (write 20% as 20/100). Simultaneous equations and 1D algebra are solved automatically. Use minint(x)/maxint(x) only with an inequality bound on x. Also allowed: floor, ceil, abs, min, max, sqrt, choose, fact, gcd, lcm, ^.
Examples:
18 maps per drawer, 7 drawers, discard 20 percent. How many remain?
- Total = 18*7 maps; keep 1 - 20/100
- Target: remaining maps
MODEL: total=18*7; rem=total*(1-20/100); ?rem
30 seats at two prices 4 and 9, total receipts 175. How many at the lower price?
- Unknowns x (price 4), y (price 9); x+y=30, 4*x+9*y=175
- Target: x
MODEL: x+y=30; 4*x+9*y=175; ?x
A shelf is 67 cm long. How many 8 cm books fit?
- Integer count x of 8 cm books: 8*x <= 67
- Target: maxint(x)
MODEL: 8*x<=67; ?maxint(x)
"""

DISCRETE_NOUNS = (
    r"people|persons?|children|kids|students|pupils|teachers|workers|employees|players|members|guests|"
    r"friends|boys|girls|men|women|families|teams|groups|classes|passengers|visitors|customers|"
    r"cars|buses|trucks|trains|planes|boats|bikes|bicycles|seats|tickets|passes|rides|"
    r"packs|boxes|bags|crates|cartons|jars|bottles|cans|sacks|baskets|containers|bins|drawers|shelves|"
    r"books|pages|chapters|pencils|pens|cards|coins|bills|notes|stamps|stickers|marbles|bolts|badges|coupons|"
    r"apples|oranges|bananas|eggs|cookies|cupcakes|brownies|candies|pizzas|cakes|pies|sandwiches|snacks|treats|fries|"
    r"items|objects|toys|dolls|balls|games|phones|computers|shirts|shoes|socks|hats|glasses|plates|bowls|chairs|tables|rooms|houses|"
    r"dogs|cats|birds|fish|cows|chickens|pigs|sheep|horses|animals|trees|flowers|roses|problems|questions|tests|exams"
)

NONNEG_CUES = r"\b(how many|how much|number of|distance|age|cost|price|weight|height|length|speed|area|volume|liters|dollars|cents|total|left|remain|remaining|change)\b"
SIGNED_CUES = r"\b(temperature|below zero|debt|deficit|loss|decrease|coordinate|roots?|polynomial|negative|integer values?|value of x|value of n)\b"


def guidance(question):
    """Public lexical cues only. No use of dataset identity or reference answers."""
    q = question.lower()
    rules = [
        (r"\b(minimum|maximum|at least|at most|fewest|fit|whole|enough)\b",
         "For indivisible objects use an integer bound. Round minimum purchases up and capacity down."),
        (r"\b(moved|transferred|gives|gave|sent|shared|split|left over|before|after)\b",
         "Distinguish initial and final states. A transfer leaves one source and enters the destination."),
        (r"%|percent|discount|stronger|concentration",
         "Write percentages as p/100 against their own base. When blending, conserve both total amount and active component."),
        (r"speed|per hour|km/h|miles|distance|mph",
         "Keep rate and time units consistent. Total distance sums all legs even when directions change."),
        (r"\btimes\b|more than|less than|fewer than|as many|difference|twice|half",
         "Identify which quantity is larger and the exact reference of each ratio or difference."),
        (r"each|altogether|combined|together|total",
         "Keep unit prices distinct from counts. If two groups are unknown, model their total and weighted total."),
        (r"\b(weeks?|minutes?|months?|days?|years?|cents?|dollars?|inches?|inch|feet|foot|yards?|cm|meters?|ounces?|pounds?|grams?|kilograms?)\b",
         "Check every unit and convert explicitly (12 in=1 ft, 100 cents=1 dollar, 60 min=1 hr, 7 days=1 wk) to match the requested final unit."),
    ]
    return " ".join(t for pattern, t in rules if re.search(pattern, q))


def _format_trace(ev):
    res = ev["result"]
    if not res["answer"]:
        return f"Solver error: {res['error']}"
    vs = ", ".join(f"{k}={v}" for k, v in list(res["variables"].items())[:8])
    return f"variables: {vs}; result={res['answer']}" if vs else f"result={res['answer']}"


def prompt(q, diagnosis=None, plan=False, candidates=None):
    base = PLAN_HEADER if plan else HEADER
    msg = base + "\nProblem:\n" + q + "\n" + guidance(q)
    if diagnosis is not None:
        notes = " ".join(diagnosis["issues"])
        msg += (f"\nPrevious model: {diagnosis['source'][:360]} ({_format_trace(diagnosis)})"
                f"\nPublic checker: {notes}\n"
                "In 1-2 short lines identify the exact mistake (do NOT copy the previous model unchanged if an issue is real), "
                "then output ONE corrected line: MODEL: ... ?target")
        return msg
    if candidates is not None:
        a, b = candidates
        msg += (f"\nTwo symbolic models disagree:\n"
                f"Model A: {a['source'][:240]}  ({_format_trace(a)})\n"
                f"Model B: {b['source'][:240]}  ({_format_trace(b)})\n"
                "Check entity counts, unit conversions, direction of comparisons, and exact target quantity in 1-2 short lines. "
                "Copy original problem numbers symbolically (do not precompute). "
                "Then output ONE line: MODEL: ... ?target")
        return msg
    if plan:
        return msg + "\nKeep bullets <=35 words and end with ONE line: MODEL: ... ?target"
    return msg + "\nEnd the line with ? followed by the expression to evaluate. No explanation or computed answer."


def _clean_model_line(line):
    line = line.strip().rstrip(";. ").replace("？", "?")
    if line.count("?") == 1:
        head, tail = line.split("?")
        tail = tail.strip()
        m = re.fullmatch(r"(.+?)\s*=\s*-?\d+(?:\.\d+)?(?:/\d+)?", tail)
        if m and any(ch in m.group(1) for ch in "+-*/^()abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"):
            tail = m.group(1).strip()
        if head.strip():
            head = head.strip().rstrip(";")
            line = head + "; ?" + tail
        else:
            line = "?" + tail
    return line[:601]


def extract(text):
    """Save a symbolic model only; never search free-form prose for an answer."""
    text = text.replace("\x60", "").replace("？", "?").strip()
    if not text:
        return ""
    lines = text.splitlines()
    marker_idx = None
    marker_tail = ""
    for i, raw in enumerate(lines):
        m = re.match(r"^[ \t*#>-]*(?:MODEL|FINAL)\*{0,2}\s*:\*{0,2}\s*(.*)$", raw, re.I)
        if m:
            marker_idx = i
            marker_tail = m.group(1).strip()
    if marker_idx is not None:
        collected = []
        if marker_tail:
            collected.append(marker_tail)
        if "?" not in marker_tail:
            for nxt in lines[marker_idx + 1:marker_idx + 13]:
                s = nxt.strip().strip("*").strip()
                if not s:
                    if collected:
                        break
                    continue
                if re.match(r"^[a-zA-Z0-9_ ?(+*./^-]", s) and any(ch in s for ch in "=?<>"):
                    collected.append(s)
                    if "?" in s:
                        break
                else:
                    break
        if not collected:
            return ""
        joined = "; ".join(c.rstrip("; ") for c in collected if c.strip())
        return _clean_model_line(joined)
    nonempty = [ln.strip() for ln in lines if ln.strip()]
    if len(nonempty) == 1 and "?" in nonempty[0]:
        return _clean_model_line(nonempty[0])
    if 1 < len(nonempty) <= 10 and nonempty[-1].startswith("?") and all(
            any(ch in ln for ch in "=?<>") for ln in nonempty):
        return _clean_model_line("; ".join(ln.rstrip("; ") for ln in nonempty))
    return ""


def objective(q):
    q = q.lower()
    if re.search(r"(minimum|fewest|smallest|least) (?:whole )?number of", q):
        return "ceil"
    if re.search(r"(maximum|most|largest|greatest) (?:whole )?number of", q):
        return "floor"
    return ""


def project(source, q):
    """Round a relaxed objective only for explicit discrete extrema."""
    op = objective(q)
    if op and source.count("?") == 1:
        prefix, target = source.split("?")
        if "int(" not in target and not re.search(r"\b(?:ceil|floor)\(", target):
            result = execute(source, q)
            if result["answer"] and F(result["answer"]).denominator != 1:
                return f"{prefix}?{op}({target})"
    return source


def _relevant_missing(q, result):
    """Filter out benign missing literals (1, ordinals like 6th, percentages written as decimals)."""
    used = {F(x) for x in result["used"]}
    missing = []
    for s in result["missing"]:
        val = F(s)
        if val == 1:
            continue
        if val.denominator == 1 and re.search(rf"(?<!\d){int(val)}(?:st|nd|rd|th)\b", q, re.I):
            plain = re.findall(rf"(?<![a-zA-Z0-9.]){int(val)}(?!(?:st|nd|rd|th)\b|\d)", q, re.I)
            if not plain:
                continue
        if re.search(rf"(?<!\d){re.escape(s)}\s*%", q):
            if (val / 100) in used or ((100 - val) / 100) in used or (1 + val / 100) in used:
                continue
        missing.append(s)
    return missing


def assess(source, q):
    result = execute(source, q)
    issues = []
    if result["error"]:
        return dict(source=source, result=result, penalty=[1, 0, 0], issues=["Solver: " + result["error"] + "."])
    v = F(result["answer"])
    if not result["ops"] and not result["constraints"]:
        issues.append("Show the calculation with the original quantities.")
    if result.get("dangling"):
        issues.append("Defined variable(s) unused in the target: " + ", ".join(result["dangling"][:4])
                      + ". Check that ?target asks for the requested final quantity.")
    expects_nonneg = bool(re.search(NONNEG_CUES, q, re.I)) and not bool(re.search(SIGNED_CUES, q, re.I))
    if v < 0 and expects_nonneg:
        issues.append("The requested quantity appears to require a nonnegative result.")
    if expects_nonneg and result.get("variables"):
        neg_vars = [f"{k}={val}" for k, val in result["variables"].items() if F(val) < 0]
        if neg_vars:
            issues.append("Negative intermediate quantity (" + ", ".join(neg_vars[:3])
                          + "). Check signs and direction of subtraction or transfer.")
    if v.denominator != 1 and re.search(rf"(?:how many|number of) (?:\w+ ){{0,2}}(?:{DISCRETE_NOUNS})\b", q, re.I):
        issues.append("Check whether this count must be an integer.")
    strong = len(issues)
    missing = _relevant_missing(q, result)
    if missing:
        issues.append("Unreferenced numeric inputs: " + ", ".join(missing[:8]) + ". Check relevance, do not precompute.")
    dead = []
    inputs = mentions(q)
    if len(inputs) <= 10 and not re.search(r"\b(?:ceil|floor|choose|minint|maxint)\(", source):
        for i, x in enumerate(inputs):
            if x == 0 or x == 1 or inputs.count(x) != 1 or str(x) not in result["used"]:
                continue
            if all(execute(source, q, inputs[:i] + (x * k,) + inputs[i + 1:])["answer"] == result["answer"]
                   for k in (F(9, 10), F(11, 10))):
                dead.append(str(x))
    if dead:
        issues.append("Changing these quantities did not affect the result: " + ", ".join(dead)
                      + ". Check the target and dependencies.")
    return dict(source=source, result=result, penalty=[0, strong, len(missing) + len(dead)], issues=issues)


def translate(task, rep, ledger, budget=256):
    """Fast-First Dual-Paradigm Neuro-Symbolic Verification (DP-NSV), strictly <= budget tokens."""
    q = task.question
    start = time.perf_counter
    t = start()
    message = prompt(q)
    prep = start() - t
    first = ledger.draw(task, rep, "program", message, min(96, budget), 0)
    used_tokens = first.get("generated", 0)
    t = start()
    src = first["candidate"]
    raw = execute(src, q)
    initial_cost = prep + start() - t
    initial = assess(project(src, q), q)
    elapsed = prep + start() - t

    def stage(chosen, draws, cpu):
        return dict(answer=chosen["result"]["answer"], source=chosen["source"],
                    error=chosen["result"]["error"], draws=[d["id"] for d in draws],
                    seconds_cpu=cpu, issues=chosen["issues"], penalty=chosen["penalty"])

    base = stage(dict(result=raw, source=src, issues=[], penalty=[]), [first], initial_cost)
    checked = stage(initial, [first], elapsed)

    # Ablation: 1-step diagnostic revision (only when Pass 1 has symbolic/public checker issues).
    diag_final = unconditional = checked
    diag_draws = [first]
    diag_cpu = elapsed
    best_diag = initial
    if initial["issues"] and budget - used_tokens >= 40:
        t = start()
        msg = prompt(q, diagnosis=initial)
        diag_cpu += start() - t
        rev_cap = min(112, budget - used_tokens)
        next_draw = ledger.draw(task, rep, "revision", msg, rev_cap, 1)
        used_tokens += next_draw.get("generated", 0)
        t = start()
        revision = assess(project(next_draw["candidate"], q), q)
        best_diag = min((initial, revision), key=lambda c: c["penalty"])
        diag_cpu += start() - t
        diag_draws = [first, next_draw]
        unconditional = stage(revision, diag_draws, diag_cpu)
        diag_final = stage(best_diag, diag_draws, diag_cpu)

    # Full DP-NSV controller:
    # Run complementary Plan-then-Model paradigm within remaining budget.
    # - Exact agreement -> stop early (verified consensus).
    # - One paradigm strictly wins strong/syntax tier -> adopt the valid/stronger model.
    # - Both solve cleanly at the same strong tier but disagree -> exact-trace adjudication.
    full_draws = list(diag_draws)
    full_cpu = diag_cpu
    full_best = best_diag

    if budget - used_tokens >= 64:
        t = start()
        plan_msg = prompt(q, plan=True)
        full_cpu += start() - t
        plan_cap = min(128, budget - used_tokens)
        plan_draw = ledger.draw(task, rep, "plan", plan_msg, plan_cap, 2)
        used_tokens += plan_draw.get("generated", 0)
        t = start()
        plan_eval = assess(project(plan_draw["candidate"], q), q)
        full_cpu += start() - t
        full_draws.append(plan_draw)

        a_ans = best_diag["result"]["answer"]
        b_ans = plan_eval["result"]["answer"]
        a_tier = best_diag["penalty"][:2]
        b_tier = plan_eval["penalty"][:2]

        if b_ans and a_ans and a_ans == b_ans:
            # Exact rational consensus between Direct and Plan-then-Model!
            if plan_eval["penalty"] < best_diag["penalty"]:
                full_best = plan_eval
        elif b_tier < a_tier and b_ans:
            # Plan-then-Model solved cleanly where Direct+Repair failed or violated strong domain checks.
            full_best = plan_eval
        elif a_tier < b_tier and a_ans:
            # Direct+Repair is strictly stronger on syntax/domain checks; keep best_diag.
            full_best = best_diag
        elif a_ans and b_ans and a_ans != b_ans:
            # Genuine semantic disagreement between two valid paradigms!
            rem = budget - used_tokens
            if rem >= 48:
                t = start()
                judge_msg = prompt(q, candidates=(best_diag, plan_eval))
                full_cpu += start() - t
                judge_cap = min(96, rem)
                judge_draw = ledger.draw(task, rep, "judge", judge_msg, judge_cap, 3)
                used_tokens += judge_draw.get("generated", 0)
                t = start()
                judge_eval = assess(project(judge_draw["candidate"], q), q)
                if judge_eval["result"]["answer"] and judge_eval["penalty"][:2] <= min(a_tier, b_tier):
                    full_best = judge_eval
                else:
                    full_best = min((best_diag, plan_eval), key=lambda c: c["penalty"])
                full_cpu += start() - t
                full_draws.append(judge_draw)
            else:
                full_best = min((best_diag, plan_eval), key=lambda c: c["penalty"])

    final = stage(full_best, full_draws, full_cpu)
    arms = [
        ("program", base),
        ("projected", checked),
        ("take_revision", unconditional),
        ("diag_adaptive", diag_final),
        ("adaptive", final),
    ]
    # Historical answer-only diagnostic is a separate draw, never fed into correction.
    if task.uid.startswith("gsm-") and rep == 73:
        message = (q + "\nGive only the numeric answer. Format: FINAL: <number>\n"
                   "Respond in one line starting with FINAL: and no units, markdown or explanation.")
        arms.append(("compact96", ledger.draw(task, rep, "direct", message, 96)))
    return arms


def cascade(q, equation, projected):
    """Route using only public checks. Counterfactual cost uses the draws actually required."""
    start = time.perf_counter()
    eq = equation["candidate"]
    answer = select(eq, "calculator")
    src = "?" + eq.split("=")[0].strip() if answer else ""
    original = assess(src, q)
    if not answer or original["result"]["answer"] != answer:
        original = dict(issues=["invalid equation"], penalty=[1, 0, 0])
    flagged = bool(original["issues"])
    use_program = flagged and projected["penalty"] < original["penalty"]
    elapsed = time.perf_counter() - start
    return dict(answer=projected["answer"] if use_program else answer,
                source=projected["source"] if use_program else src,
                draws=[equation["id"]] + (projected["draws"] if flagged else []),
                seconds_cpu=elapsed + (projected["seconds_cpu"] if flagged else 0),
                selected="projected" if use_program else "equation", issues=original["issues"])
