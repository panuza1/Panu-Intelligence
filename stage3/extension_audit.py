"""Verify the new operations on archived commands and independent exact controls."""
from fractions import Fraction

from panu.benchmark import atomic_json,read_json
from stage3.data import ROOT
from stage3.extended_math import extended_calculate,fib_mod


def run():
    old=read_json(ROOT/"contest-pilot-analysis.json")["rows"]
    commands=[tool for row in old.values() for tool in row["interactive"]["tools"]]
    rechecked=[dict(command=t["command"],before=t["result"],after=extended_calculate(t["command"])) for t in commands]
    n=0
    for mod in range(1,18):
        x,y=0,1
        for k in range(80):
            assert fib_mod(k,mod)==x%mod
            x,y=y,x+y
            n+=1
    for d in (2,3,5,7,8,15):
        for a in (-2,1,5,8):
            for b in (1,2,4):
                src=f"({a}+{b}*sqrt({d}))*({a}-{b}*sqrt({d}))"
                assert extended_calculate(src)==str(Fraction(a*a-b*b*d))
                n+=1
    assert extended_calculate("(1+sqrt(2))*(1+sqrt(3))").startswith("error:")
    assert extended_calculate("sqrt(2)^200").startswith("error:")
    assert extended_calculate("127/100")=="127/100"
    result=dict(independent_checks=n,pilot_commands=rechecked,
                recovered=sum(t["before"].startswith("error:") and not t["after"].startswith("error:") for t in rechecked))
    atomic_json(ROOT/"extension-audit.json",result)
    print(result)


if __name__=="__main__":
    run()
