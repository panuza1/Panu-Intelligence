"""A bounded interpreter for mathematical requests, with no generated Python execution."""
from fractions import Fraction
import math
import re

from semantics.solver import execute

DECIMAL = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:/[1-9]\d*)?"


def calculate(command):
    if not command or len(command)>400 or "\n" in command:
        return "error: send one mathematical command of at most 400 characters"
    match=re.fullmatch(r"roots\(([^()]*)\)", command.strip())
    if match:
        args=[a.strip() for a in match[1].split(",")]
        if len(args)!=3 or any(len(a)>24 or not re.fullmatch(DECIMAL,a) for a in args):
            return "error: roots(a,b,c) requires three rational coefficients"
        coefficients=[]
        for token in args:
            numerator, separator, denominator = token.partition("/")
            value = Fraction(numerator)
            coefficients.append(value / int(denominator) if separator else value)
        a,b,c=coefficients
        if not a:
            if not b:
                return "all real numbers" if not c else "no roots"
            return str(-c/b)
        d=b*b-4*a*c
        if d<0:
            return "no real roots"
        root=Fraction(math.isqrt(d.numerator),math.isqrt(d.denominator))
        if root*root!=d:
            return f"(-({b}) +/- sqrt({d}))/({2*a})"
        roots=sorted({(-b-root)/(2*a),(-b+root)/(2*a)})
        return ", ".join(map(str,roots))
    source=command.strip()
    if not source.startswith("?") and "?" not in source:
        source="?"+source
    result=execute(source,"",bind=False)
    return result["answer"] or "error: "+result["error"]
