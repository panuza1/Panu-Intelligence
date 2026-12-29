"""Closed operations for two gaps observed in the interactive pilot."""
import ast
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt
import re

from stage3.math_tool import calculate


@dataclass(frozen=True)
class Quadratic:
    rational: Fraction
    radical: Fraction = Fraction(0)
    radicand: int = 0

    def __post_init__(self):
        if not self.radical:
            object.__setattr__(self,"radicand",0)
        for x in (self.rational,self.radical):
            if max(x.numerator.bit_length(),x.denominator.bit_length())>256:
                raise ValueError("coefficient too large")

    def shared(self,other):
        if self.radicand and other.radicand and self.radicand!=other.radicand:
            raise ValueError("multiple independent radicals")
        return self.radicand or other.radicand

    def add(self,other):
        return Quadratic(self.rational+other.rational,self.radical+other.radical,self.shared(other))

    def multiply(self,other):
        d=self.shared(other)
        return Quadratic(self.rational*other.rational+d*self.radical*other.radical,
                         self.rational*other.radical+self.radical*other.rational,d)

    def reciprocal(self):
        denominator=self.rational**2-self.radicand*self.radical**2
        return Quadratic(self.rational/denominator,-self.radical/denominator,self.radicand)

    def render(self):
        if not self.radical:
            return str(self.rational)
        return f"{self.rational} + ({self.radical})*sqrt({self.radicand})"


def square_root(value):
    if value.radical or value.rational.denominator!=1 or not 0<=value.rational<=10000:
        raise ValueError("sqrt requires a nonnegative integer at most 10000")
    n=int(value.rational)
    if not n:
        return Quadratic(Fraction(0))
    for root in range(isqrt(n),0,-1):
        if n%(root*root)==0:
            rest=n//(root*root)
            return Quadratic(Fraction(root)) if rest==1 else Quadratic(Fraction(0),Fraction(root),rest)


def quadratic_expression(source):
    if len(source)>400 or not re.fullmatch(r"[0-9a-z.+*/^() \t-]+",source):
        raise ValueError("unsupported characters")
    source=source.strip().removeprefix("?").replace("^","**")
    tree=ast.parse(source,mode="eval")
    if sum(1 for _ in ast.walk(tree))>80:
        raise ValueError("expression too large")

    def visit(node):
        if isinstance(node,ast.Constant):
            tok=ast.get_source_segment(source,node)
            if len(tok)<=18 and re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)",tok):
                return Quadratic(Fraction(tok))
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            return Quadratic(Fraction(-1 if isinstance(node.op,ast.USub) else 1)).multiply(visit(node.operand))
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=="sqrt" and len(node.args)==1 and not node.keywords:
            return square_root(visit(node.args[0]))
        if isinstance(node,ast.BinOp):
            a,b=visit(node.left),visit(node.right)
            if isinstance(node.op,ast.Add):
                return a.add(b)
            if isinstance(node.op,ast.Sub):
                return a.add(Quadratic(Fraction(-1)).multiply(b))
            if isinstance(node.op,ast.Mult):
                return a.multiply(b)
            if isinstance(node.op,ast.Div):
                return a.multiply(b.reciprocal())
            if isinstance(node.op,ast.Pow) and not b.radical and b.rational.denominator==1 and abs(b.rational)<=12:
                out=Quadratic(Fraction(1))
                factor=a.reciprocal() if b.rational<0 else a
                for _ in range(abs(int(b.rational))):
                    out=out.multiply(factor)
                return out
        raise ValueError("unsupported operation")
    return visit(tree.body).render()


def fib_mod(n,modulus):
    """Fast doubling modulo a small positive integer."""
    a,b=0,1
    for bit in bin(n)[2:]:
        two=a*(2*b-a)%modulus
        odd=(a*a+b*b)%modulus
        a,b=(two,odd) if bit=="0" else (odd,(two+odd)%modulus)
    return a


def extended_calculate(command):
    original=calculate(command)
    if not original.startswith("error:"):
        return original
    m=re.fullmatch(r"\s*fib\(\s*(\d{1,12})\s*\)\s*(?:mod|%)\s*([1-9]\d{0,7})\s*",command)
    if m:
        return str(fib_mod(*map(int,m.groups())))
    if "sqrt" in command:
        try:
            return quadratic_expression(command)
        except (ValueError,SyntaxError,ZeroDivisionError,RecursionError,OverflowError):
            pass
    return original
