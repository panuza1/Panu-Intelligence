"""A bounded graph of numerical subgoals, with executable joins and backtracking."""
from dataclasses import dataclass, field
from hashlib import sha256
import ast
import re

from semantics.solver import execute
from stage2.sandbox import read_math_response
from stage3.client import ask

TOKEN_CAP=2048
SEARCH_CAP=1456
PLANNER_CAP=224
LEAF_CAP=288
MAX_DEPTH=2
MAX_CALLS=10

CARDS={
    "generic":"",
    "invariants":("First identify a constraint, invariant, parametrization, or disjoint case split that simplifies the mathematics. "
                  "For counting, consider counting the complement. For simultaneous equations eliminate one variable before expanding. "
                  "For extrema, check the boundary and the equality condition. Choose one useful approach."),
    "dependencies":("Begin with the exact requested quantity and identify two specific numerical prerequisites. "
                    "Keep the domain and case restrictions in those subquestions. Reuse a prerequisite when the next one depends on it."),
}


@dataclass(frozen=True)
class Plan:
    first:str
    second:str
    join:str
    dependent:bool


def parse_plan(text):
    lines=[s.strip().strip("\x60") for s in text.splitlines() if s.strip().strip("\x60")]
    if len(lines)!=3 or not lines[0].startswith("A:"):
        return None
    b=re.fullmatch(r"B(\[a\])?:\s*(.+)",lines[1])
    join=lines[2].removeprefix("JOIN:").strip()
    if not b or not lines[2].startswith("JOIN:") or not re.fullmatch(r"[a-z0-9 +*/^().,-]{1,100}",join):
        return None
    first=lines[0][2:].strip()
    if not 8<=len(first)<=350 or not 8<=len(b[2])<=350 or normalize(first)==normalize(b[2]):
        return None
    try:
        expr=ast.parse(join.replace("^","**"),mode="eval")
    except SyntaxError:
        return None
    names={n.id for n in ast.walk(expr) if isinstance(n,ast.Name)}
    if not {"a","b"}<=names:
        return None
    return Plan(first,b[2],join,bool(b[1]))


def normalize(q):
    return " ".join(q.casefold().strip(" ?.").split())


def joined(plan,a,b):
    if not a or not b:
        return ""
    return execute(f"a={a};b={b};?{plan.join}","",bind=False)["answer"]


def output(text):
    parsed=read_math_response(text)
    expr=re.findall(r"(?im)^CALC:\s*(.+)$",text)
    if expr:
        model=expr[-1].strip().strip("\x60")
        value=execute(model if "?" in model else "?"+model,"",bind=False)
        if value["answer"] and (value["ops"] or value["constraints"]):
            return value["answer"],"arithmetic"
    return parsed["answer"],"answer" if parsed["answer"] else "missing"


def root_prompt(q,target,card):
    narrowed="" if normalize(q)==normalize(target) else "\nThe current subgoal is "+target
    return (
        f"Contest problem:\n{q}{narrowed}\n{CARDS[card]}\n"
        "Choose two numerical subquestions whose answers determine the current target. "
        "A and B must ask for specific numeric values smaller in scope than the target. Use B[a] if B requires A's value. "
        "The final expression must use both a and b, the values of A and B, with explicit math operators. "
        "Use exact fractions and preserve restrictions from the problem. Do not solve the subquestions. "
        "Emit only three lines or the word SOLVE if decomposition is unsuitable.\n"
        "A: <first numerical subquestion>\nB: <second numerical subquestion>\nJOIN: <expression involving a and b>\n/no_think")


def leaf_prompt(q,target,evidence=""):
    return (
        f"Full contest problem:\n{q}\n\nSolve this numerical subquestion: {target}\n"
        f"{evidence}\nUse concise mathematical reasoning. End with FINAL: followed by the exact number or fraction. "
        "If a safe arithmetic calculation gives the target, you can instead end with CALC: followed by the exact expression "
        "using numbers and arithmetic, or linear equations joined by semicolons and then ?target. "
        "End with SPLIT if this subproblem itself requires decomposition. /no_think")


@dataclass
class Value:
    answer:str=""
    proof:str="missing"
    visible:str=""


@dataclass
class Graph:
    client:object
    uid:str
    question:str
    card:str
    recursive:bool=True
    compressed:bool=True
    limit:int=SEARCH_CAP
    draws:list=field(default_factory=list)
    trace:list=field(default_factory=list)
    cache:dict=field(default_factory=dict)

    @property
    def spent(self):
        return sum(r["generated"] for r in self.draws)

    def draw(self,target,operation,message,desired,ceiling=None):
        max_total=self.limit if ceiling is None else ceiling
        available=min(desired,max_total-self.spent)
        steps=MAX_CALLS-1 if ceiling is None else MAX_CALLS
        if available<48 or len(self.draws)>=steps:
            return None
        signed=sha256(f"{self.uid}|{operation}|{message}".encode()).digest()
        row=self.client.draw(self.uid,"step-"+operation,[dict(role="user",content=message)],available,
                             seed=int.from_bytes(signed[:4],"big")%(2**31))
        if row["generated"]>available:
            raise ValueError("Graph budget overrun")
        self.draws.append(row)
        self.trace.append(dict(op=operation,target=target,draw=row["id"],cap=available))
        return row

    def evidence(self,plan,left):
        if not plan.dependent:
            return ""
        current=f"The prerequisite '{plan.first}' has exact value {left.answer}."
        if not self.compressed and left.visible:
            current+=f"\nEarlier visible work for the prerequisite:\n{left.visible[:2200]}"
        return current

    def leaf(self,target,known="",retry=False):
        key=normalize(target),known
        if key in self.cache and not retry:
            self.trace.append(dict(op="reuse",target=target))
            return self.cache[key]
        operation="backtrack" if retry else "leaf"
        note=known+("\nUse a different mathematical derivation and check the conditions." if retry else "")
        draw=self.draw(target,operation,leaf_prompt(self.question,target,note),LEAF_CAP)
        if draw is None:
            return Value()
        answer,proof=output(draw["visible"])
        value=Value(answer,proof,draw["visible"])
        if answer:
            self.cache[key]=value
        return value

    def node(self,target,depth=0,known="",stack=()):
        key=normalize(target),known
        if key[0] in stack:
            self.trace.append(dict(op="reject_cycle",target=target))
            return Value()
        if key in self.cache:
            self.trace.append(dict(op="reuse",target=target))
            return self.cache[key]
        if depth:
            guess=self.leaf(target,known)
            if guess.answer or not self.recursive or depth>=MAX_DEPTH:
                return guess
        msg=root_prompt(self.question,target,self.card)
        if known:
            msg+="\n"+known
        row=self.draw(target,"split",msg,PLANNER_CAP if not depth else 144)
        plan=parse_plan(row["visible"]) if row else None
        if plan is None:
            self.trace.append(dict(op="reject_plan",target=target))
            return Value()
        path=stack+(key[0],)
        left=self.node(plan.first,depth+1,known,path)
        if not left.answer and self.recursive and self.limit-self.spent>=160:
            left=self.leaf(plan.first,known,retry=True)
        if plan.dependent and not left.answer:
            self.trace.append(dict(op="blocked_dependency",target=plan.second))
            return Value()
        right_evidence="\n".join(x for x in (known,self.evidence(plan,left)) if x)
        right=self.node(plan.second,depth+1,right_evidence,path)
        value=joined(plan,left.answer,right.answer)
        if not value and self.recursive and left.answer and self.limit-self.spent>=144:
            right=self.leaf(plan.second,right_evidence,retry=True)
            value=joined(plan,left.answer,right.answer)
        if not value and self.recursive and not plan.dependent and right.answer and self.limit-self.spent>=144:
            left=self.leaf(plan.first,known,retry=True)
            value=joined(plan,left.answer,right.answer)
        self.trace.append(dict(op="join",target=target,formula=plan.join,left=left.answer,right=right.answer,
                               success=bool(value),depth=depth))
        if value:
            proof="arithmetic" if left.proof==right.proof=="arithmetic" else "joined"
            answer=Value(value,proof)
            self.cache[key]=answer
            return answer
        return Value()

    def solve(self):
        value=self.node(self.question)
        if value.answer:
            return self.result(value.answer,"joined")
        draw=self.draw(self.question,"fallback",ask(self.question)[0]["content"],TOKEN_CAP,ceiling=TOKEN_CAP)
        return self.result(draw["answer"] if draw else "","fallback")

    def result(self,answer,route):
        if self.spent>TOKEN_CAP:
            raise ValueError("Invalid total budget")
        return dict(answer=answer,route=route,draws=self.draws,trace=self.trace)
