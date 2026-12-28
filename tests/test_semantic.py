"""Unit tests of the new semantic study. No device or external data required."""
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from semantics.data import Task, fresh, quantities
from semantics.field import read_answer
from semantics.run import Ledger
from semantics.solver import execute, mentions
from semantics.translator import assess, cascade, extract, project, translate


class Arithmetic(unittest.TestCase):
    def answer(self,model):
        return execute(model,"")["answer"]

    def test_exact_arithmetic_and_names(self):
        self.assertEqual(self.answer("gross=2.5*9;fees=gross*10%;?gross-fees"),"81/4")
        self.assertEqual(self.answer("?choose(7,3)+sqrt(81)+ceil(7/5)"),"46")
        self.assertEqual(self.answer("a=3;b=a^2;?b*a"),"27")
        self.assertEqual(self.answer("?abs(-2)+floor(2.1)"),"4")
        self.assertEqual(self.answer("?25%*80"),"20")

    def test_rational_gaussian_elimination_and_checks(self):
        self.assertEqual(self.answer("2*x+y=15; 4*x-y=12; ?y"),"6")
        self.assertEqual(self.answer("a+b=10;a+2*b=17;z=a*3; ?z+b"),"16")
        self.assertEqual(self.answer("2*x+y=15; 4*x-y=12; y>=10;?x"),"")
        for p in ("x+y=10;?y", "x+x=4;x=4;?x","x=1;x=2;?x","x*y=12;x+y=7;?x"):
            self.assertEqual(self.answer(p),"")

    def test_integer_optimization(self):
        self.assertEqual(self.answer("7*x+9<=48;x>=1;?maxint(x)"),"5")
        self.assertEqual(self.answer("5*x+2>=23;?minint(x)"),"5")
        self.assertEqual(self.answer("7-3*x>=0;?maxint(x)"),"2")
        self.assertEqual(self.answer("3*x>=1;3*x<=2;?minint(x)"),"")
        self.assertEqual(self.answer("x>=1;?maxint(x)"),"")
        # Intermediate named variables depending on the integer optimization variable (RREF)
        self.assertEqual(self.answer("cost=20+7*rides;cost<=200;?maxint(rides)"),"25")
        self.assertEqual(self.answer("badges=45+12*Packs;badges>=6*25;?minint(Packs)"),"9")
        # Strict inequalities
        self.assertEqual(self.answer("5*x<25;?maxint(x)"),"4")
        self.assertEqual(self.answer("5*x>25;?minint(x)"),"6")
        self.assertEqual(self.answer("5*x<26;?maxint(x)"),"5")

    def test_algebraic_extensions_and_normalization(self):
        # Implicit multiplication, currency, thousands commas, chained equalities
        self.assertEqual(self.answer("2x+9=43;?x"),"17")
        self.assertEqual(self.answer("2(x+3)=20;?x"),"7")
        self.assertEqual(self.answer("a=$1,200;b=min(1,200);?a+b"),"1201")
        self.assertEqual(self.answer("a=b=7;?a+b"),"14")
        # Ratio cancellation with free scale variable
        self.assertEqual(self.answer("f=p*(1+20%)*(1-20%);?f/p"),"24/25")
        # 1D rational / denominator variable and exact rational-root quadratic with sign bound
        self.assertEqual(self.answer("100/x=5;?x"),"20")
        self.assertEqual(self.answer("(x+2)/(x-1)=4;?x"),"2")
        self.assertEqual(self.answer("x^2=36;x>=0;?x"),"6")
        self.assertEqual(self.answer("x*(x+5)=84;x>0;?x"),"7")
        # Ambiguous quadratic without sign bound must still be rejected
        self.assertEqual(self.answer("x^2=36;?x"),"")
        # Dangling variable detection
        self.assertEqual(execute("cost=10*6;change=100-cost;?cost","")["dangling"],["change"])
        self.assertEqual(execute("x+y=30;4*x+9*y=175;?x","")["dangling"],[])
        # Sequential SSA augmented assignment
        self.assertEqual(self.answer("ali=21; leila=100; ali += leila/2; ?ali"),"71")
        self.assertEqual(self.answer("bal=1000; bal -= 200; bal /= 2; bal *= 3; ?bal"),"1200")
        self.assertEqual(self.answer("x += 5; ?x"),"")

    def test_safety_and_invalid_arithmetic(self):
        for p in ("?__import__('os')", "?1e300", "?a.b()", "?open(1)", "?[2][0]",
                  "?sum(i for i in b)", "?1<<100","?3**200","?sqrt(-1)","?sqrt(2)",
                  "?8/0", "?choose(999,10)", "?3//1", "x="+"9"*601, "x=?5"):
            self.assertEqual(self.answer(p),"",p)

    def test_private_variations(self):
        q="Buy 3 parcels of 20,000 cards and add 2.5."
        self.assertEqual(list(map(str,mentions(q))),["3","20000","5/2"])
        self.assertEqual(execute("?3*20000+2.5",q,[4,10,8])["answer"],"48")
        self.assertEqual(execute("?60002.5",q,[4,10,8])["answer"],"120005/2")
        self.assertEqual(execute("?3*20000+2.5",q,[4])["answer"],"")

    def test_fresh_generators_against_independent_formulas(self):
        rng=random.Random(8820)
        for _ in range(12):
            for kind in range(6):
                q,y=fresh(kind,rng)
                values=quantities(q)
                if kind==0:
                    total,lo,hi,money=values
                    self.assertEqual((total-y)*lo+y*hi,money)
                elif kind==1:
                    n,m,k=values
                    self.assertEqual(y-m,k*(n-y+m))
                elif kind==2:
                    cash,fee,unit,left=values
                    self.assertEqual((cash-left-fee)//unit,y)
                elif kind==3:
                    per,count,stock,size=values
                    self.assertLess(stock+(y-1)*size,per*count)
                    self.assertGreaterEqual(stock+y*size,per*count)
                elif kind==4:
                    lo,hi,n,k=values
                    self.assertEqual(lo*(n-y)+hi*y,n*k)
                else:
                    a,b,d,n=values
                    self.assertEqual(a*y+b*(y-d),n)


class Checks(unittest.TestCase):
    def test_explicit_markers(self):
        self.assertEqual(read_answer("FINAL: 2.5")["strict"],"5/2")
        self.assertEqual(read_answer(r"Thus \boxed{\frac{2}{3}}")["answer"],"2/3")
        self.assertEqual(read_answer("**Final answer:** $3,002.")["answer"],"3002")
        self.assertEqual(read_answer("2+3=5")["answer"],"")
        self.assertEqual(read_answer("")["route"],"missing")
        self.assertEqual(extract("MODEL: x=3 ?x"),"x=3; ?x")
        self.assertEqual(extract("**MODEL:** x=3; y=4; ?x+y = 7"),"x=3; y=4; ?x+y")
        self.assertEqual(extract("MODEL:\nx=3\ny=4\n?x+y"),"x=3; y=4; ?x+y")
        self.assertEqual(extract("long prose here."),"")

    def test_checks_and_domain_rounding(self):
        self.assertTrue(assess("?13+1","13 items and 4")["issues"])
        self.assertTrue(assess("?13-13+4","13 items and 4")["issues"])
        self.assertFalse(assess("?13+4","13 items and 4")["issues"])
        # Benign missing-input filters: 1 in 1/3, ordinals like 6th, percentages as decimals
        self.assertFalse(assess("?66+66/3","Deliver 66 messages and 1/3 as many on 6th floor.")["issues"])
        self.assertFalse(assess("?500*0.2","Take 20% of 500 dollars.")["issues"])
        # Dangling variable and negative intermediate checks
        self.assertTrue(assess("cost=10*6;change=100-cost;?cost","How much change from 100 for 10 packs of 6?")["issues"])
        self.assertTrue(assess("x=5-12;y=20;?y","How many items are left if 5, 12, 20?")["issues"])
        self.assertEqual(project("?21/4","Minimum number of packs"),"?ceil(21/4)")
        self.assertEqual(project("?21/4","What is the speed?"),"?21/4")

    def test_correction_is_conditional_and_coupled(self):
        class Draws:
            def __init__(self,answers,tokens=None):
                self.answers=iter(answers)
                self.tokens=iter(tokens or [20]*10)
                self.messages=[]
                self.caps=[]
            def draw(self,t,rep,tag,prompt,cap,*a):
                self.messages.append(prompt)
                self.caps.append(cap)
                return dict(candidate=next(self.answers),id=tag,generated=next(self.tokens))
        t=Task("x","How many apples in 5 bags of 7?")
        # Clean agreement: diag_adaptive stops at 1 draw; adaptive confirms with plan in 2 draws
        draws=Draws(["?5*7","a=5*7; ?a"])
        rows=dict(translate(t,73,draws))
        self.assertEqual(rows["diag_adaptive"]["draws"],["program"])
        self.assertEqual(rows["adaptive"]["draws"],["program","plan"])
        self.assertEqual(rows["adaptive"]["answer"],"35")
        self.assertEqual(len(draws.messages),2)
        # Clean disagreement triggers exact-trace adjudication (3 draws total, strictly within 256 cap)
        draws=Draws(["?5+7","?5*7","?5*7"],[30,50,40])
        rows=dict(translate(t,73,draws))
        self.assertEqual(rows["adaptive"]["draws"],["program","plan","judge"])
        self.assertIn("Model A:",draws.messages[2])
        self.assertIn("Model B:",draws.messages[2])
        self.assertEqual(rows["adaptive"]["answer"],"35")
        # Flagged initial triggers diagnostic revision, then plan confirms
        draws=Draws(["?5","?5*7","?5*7"])
        rows=dict(translate(t,73,draws))
        self.assertIn("Unreferenced",draws.messages[1])
        self.assertEqual(rows["diag_adaptive"]["answer"],"35")
        self.assertEqual(rows["adaptive"]["answer"],"35")
        self.assertEqual(rows["diag_adaptive"]["draws"],["program","revision"])
        self.assertEqual(rows["adaptive"]["draws"],["program","revision","plan"])
        # Broken revision falls back to initial, and plan rescues if clean
        draws=Draws(["?5","?1/0","?5*7","?5*7"])
        rows=dict(translate(t,73,draws))
        self.assertEqual(rows["diag_adaptive"]["answer"],"5")
        self.assertEqual(rows["take_revision"]["answer"],"")
        self.assertEqual(rows["adaptive"]["answer"],"35")
        # Budget ceiling enforcement: never exceed 256
        draws=Draws(["?5+7","?5*7"],[96,128])
        rows=dict(translate(t,73,draws))
        self.assertEqual(rows["adaptive"]["draws"],["program","plan"])
        self.assertLessEqual(sum(draws.caps),256)
        clean=cascade(t.question,{"id":"old","candidate":"5*7 = 55"},rows["projected"])
        self.assertEqual(clean["draws"],["old"])
        self.assertEqual(clean["answer"],"35")

    def test_offline_ledger_reuses_only_recorded_prompt(self):
        t=Task("mock","Example")
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"draws.jsonl"
            ledger=Ledger(path)
            with patch("semantics.run.query",return_value=("FINAL: 13",dict(prompt=50,generated=9))) as backend:
                ledger.draw(t,1,"direct","first",32)
                ledger.draw(t,1,"direct","first",32)
                self.assertEqual(backend.call_count,1)
            old=Ledger(path,True)
            self.assertEqual(old.draw(t,1,"direct","first",32)["answer"],"13")
            with self.assertRaises(ValueError):
                old.draw(t,1,"direct","different",32)
            with self.assertRaises(ValueError):
                old.draw(t,1,"direct","first",16)


if __name__=="__main__":
    unittest.main()
