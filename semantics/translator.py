"""Quantity-grounded translation, feasibility checks and a single targeted revision."""
from fractions import Fraction as F
import re
import time
from panu.transfer import select

from .solver import execute,mentions

HEADER="""Translate a word problem into a short mathematical model for an exact solver. Output ONE line only:
MODEL: equation; equation; ?target_expression
Use meaningful short variable names. Write all arithmetic, not its computed value. Copy the actual numbers, without thousands separators. Use explicit * for multiplication, / for division and parentheses. Each named quantity is defined once. Unknowns can be solved from simultaneous linear equations. For a simple calculation just give MODEL: ?expression
Examples:
18 maps per drawer, 7 drawers, discard 20 percent. How many remain?
MODEL: total=18*7; ?total*(1-20/100)
Twice a number plus 9 is 43. What is the number?
MODEL: 2*x+9=43; ?x
30 seats at two prices 4 and 9, total receipts 175. How many at the lower price?
MODEL: x+y=30; 4*x+9*y=175; ?x
A shelf is 67 cm long. How many 8 cm books fit?
MODEL: 8*x<=67; ?maxint(x)
Use minint(x) or maxint(x) only with a bound on x. Also allowed: floor, ceil, abs, min, max, sqrt, choose, ^.
"""


def guidance(question):
    """Public lexical cues only. No use of dataset identity or reference answers."""
    q=question.lower()
    rules=[
        (r"\b(minimum|maximum|at least|at most|fewest|fit|whole|enough)\b",
         "For indivisible objects use an integer bound. Round minimum purchases up and capacity down."),
        (r"\b(moved|transferred|gives|gave|sent|shared|split|left over|before|after)\b",
         "Distinguish initial and final states. A transfer leaves one source and enters the destination."),
        (r"%|percent|discount|stronger|concentration",
         "Use each percentage once against its own base. When blending, conserve both total amount and active component."),
        (r"speed|per hour|km/h|miles|distance|mph",
         "Keep rate and time units consistent. Total distance sums all legs even when directions change."),
        (r"\btimes\b|more than|less than|fewer than|as many|difference",
         "Identify which quantity is larger, and the reference of each ratio or difference."),
        (r"each|altogether|combined|together|total",
         "Keep unit prices distinct from counts. If two groups are unknown, model their total and weighted total."),
        (r"\bweeks?|minutes?|months?|days?|years?\b",
         "Check the time horizon and convert units before combining rates."),
    ]
    return " ".join(t for pattern,t in rules if re.search(pattern,q))


def prompt(q,diagnosis=None):
    msg=HEADER+"\nProblem:\n"+q+"\n"+guidance(q)
    if diagnosis is not None:
        notes=" ".join(diagnosis["issues"])
        msg+=("\nPrevious model: "+diagnosis["source"][:420]+"\nPublic checker: "+notes+
              "\nFix the specific issue. Preserve correct relations. Return a complete revised model.")
    return msg+"\nEnd the line with ? followed by the expression to evaluate. No explanation or computed answer."


def extract(text):
    """Save a model, never search the body of a free-form solution for an answer."""
    text=text.replace("\x60","").strip()
    found=re.findall(r"(?im)^[ \t*]*(?:MODEL|FINAL)\s*:\s*([^\n]+)",text)
    if found:
        line=found[-1]
    elif "\n" not in text and "?" in text:
        line=text
    else:
        return ""
    line=line.strip().rstrip(";. ").replace("？","?")
    if line.count("?")==1:
        head,tail=line.split("?")
        if head.strip() and not head.strip().endswith(";"):
            line=head.strip()+"; ?"+tail
    return line[:601]


def objective(q):
    q=q.lower()
    if re.search(r"(minimum|fewest|smallest) (?:whole )?number of",q):
        return "ceil"
    if re.search(r"(maximum|most|largest) (?:whole )?number of",q):
        return "floor"
    return ""


def project(source,q):
    """Round a relaxed objective only for explicit discrete extrema."""
    op=objective(q)
    if op and source.count("?")==1:
        prefix,target=source.split("?")
        if "int(" not in target and not re.search(r"\b(?:ceil|floor)\(",target):
            result=execute(source,q)
            if result["answer"] and F(result["answer"]).denominator!=1:
                return f"{prefix}?{op}({target})"
    return source


def assess(source,q):
    result=execute(source,q)
    issues=[]
    if result["error"]:
        return dict(source=source,result=result,penalty=[1,0,0],issues=["Solver: "+result["error"]+"."])
    v=F(result["answer"])
    if not result["ops"] and not result["constraints"]:
        issues.append("Show the calculation with the original quantities.")
    if v<0 and re.search(r"\b(how many|how much|number of|distance)\b",q,re.I):
        issues.append("The requested quantity appears to require a nonnegative result.")
    if v.denominator!=1 and re.search(r"(?:how many|number of) (?:\w+ )?(people|children|students|cars|tickets|packs|boxes|books|days|coins|apples|eggs|items|seats|workers|shirts|bags)\b",q,re.I):
        issues.append("Check whether this count must be an integer.")
    strong=len(issues)
    missing=result["missing"]
    if missing:
        issues.append("Unreferenced numeric inputs: "+", ".join(missing[:8])+". Check relevance, do not precompute.")
    # Local sensitivity tests are independent of the hidden held-out variants.
    # Only flag quantities that appear in the expression but cancel in both directions.
    dead=[]
    inputs=mentions(q)
    if len(inputs)<=10 and not re.search(r"\b(?:ceil|floor|choose|minint|maxint)\(",source):
        for i,x in enumerate(inputs):
            if x==0 or inputs.count(x)!=1 or str(x) not in result["used"]:
                continue
            if all(execute(source,q,inputs[:i]+(x*k,)+inputs[i+1:])["answer"]==result["answer"]
                   for k in (F(9,10),F(11,10))):
                dead.append(str(x))
    if dead:
        issues.append("Changing these quantities did not affect the result: "+", ".join(dead)+". Check the target and dependencies.")
    return dict(source=source,result=result,penalty=[0,strong,len(missing)+len(dead)],issues=issues)


def translate(task,rep,ledger):
    q=task.question
    start=time.perf_counter
    t=start()
    message=prompt(q)
    prep=start()-t
    first=ledger.draw(task,rep,"program",message,128)
    t=start()
    src=first["candidate"]
    raw=execute(src,q)
    initial_cost=prep+start()-t
    initial=assess(project(src,q),q)
    elapsed=prep+start()-t
    def stage(chosen,draws,cpu):
        return dict(answer=chosen["result"]["answer"],source=chosen["source"],
                    error=chosen["result"]["error"],draws=[d["id"] for d in draws],
                    seconds_cpu=cpu,issues=chosen["issues"],penalty=chosen["penalty"])
    base=stage(dict(result=raw,source=src,issues=[],penalty=[]),[first],initial_cost)
    checked=stage(initial,[first],elapsed)
    final=unconditional=checked
    if initial["issues"]:
        t=start()
        msg=prompt(q,initial)
        elapsed+=start()-t
        next_draw=ledger.draw(task,rep,"revision",msg,128,1)
        t=start()
        revision=assess(project(next_draw["candidate"],q),q)
        best=min((initial,revision),key=lambda c:c["penalty"])
        elapsed+=start()-t
        unconditional=stage(revision,[first,next_draw],elapsed)
        final=stage(best,[first,next_draw],elapsed)
    arms=[("program",base),("projected",checked),("take_revision",unconditional),("adaptive",final)]
    # Historical answer-only diagnostic is a separate draw, never fed into correction.
    if task.uid.startswith("gsm-") and rep==73:
        message=q+"\nGive only the numeric answer. Format: FINAL: <number>\nRespond in one line starting with FINAL: and no units, markdown or explanation."
        arms.append(("compact96",ledger.draw(task,rep,"direct",message,96)))
    return arms


def cascade(q,equation,projected):
    """Route using only public checks. Counterfactual cost uses the draws actually required."""
    start=time.perf_counter()
    eq=equation["candidate"]
    answer=select(eq,"calculator")
    src="?"+eq.split("=")[0].strip() if answer else ""
    original=assess(src,q)
    if not answer or original["result"]["answer"]!=answer:
        original=dict(issues=["invalid equation"],penalty=[1,0,0])
    flagged=bool(original["issues"])
    use_program=flagged and projected["penalty"]<original["penalty"]
    elapsed=time.perf_counter()-start
    return dict(answer=projected["answer"] if use_program else answer,
                source=projected["source"] if use_program else src,
                draws=[equation["id"]]+(projected["draws"] if flagged else []),
                seconds_cpu=elapsed+(projected["seconds_cpu"] if flagged else 0),
                selected="projected" if use_program else "equation",issues=original["issues"])
