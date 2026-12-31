import hashlib
from itertools import product
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from stage7.bounds import extract
from stage7.experiment import probe
from stage7.ir import execute, separation, dot
from stage7.nl import gold
from stage7.pilot import parse, project
from stage7.semantic import compare, contract, repair
from stage7.verify import require, frozen


class Backend(unittest.TestCase):
    def test_random_differential(self):
        rng = random.Random(707)
        for _ in range(40):
            n = rng.randint(1,9)
            values = [rng.randrange(13) for i in range(n)]
            weights = [[rng.randrange(6) for i in range(n)] for _ in range(3)]
            caps = [rng.randrange(11) for i in weights]
            points = list(product((0,1), repeat=n))
            for m in (1,3):
                ir = dict(op="pack", values=values, rows=weights[:m], caps=caps[:m])
                expected = max(dot(values,x) for x in points if all(
                    dot(r,x) <= c for r,c in zip(ir["rows"],ir["caps"])))
                res = execute(ir)
                self.assertEqual(res["backend"], "dp" if m==1 else "highs")
                self.assertEqual(res["answer"], expected)
                self.assertEqual(execute(ir, force_highs=True)["answer"], expected)
                self.assertEqual(dot(res["witness"], values), expected)
                self.assertTrue(all(dot(r,res["witness"]) <= c for r,c in zip(ir["rows"],ir["caps"])))
            self.assertEqual(execute(dict(op="subset_count",items=weights[0],target=caps[0]))["answer"],
                             sum(dot(weights[0],x)==caps[0] for x in points))

    def test_lcs_oracle(self):
        rng = random.Random(708)
        def subseqs(a):
            return {tuple(v for v,i in zip(a, mask) if i) for mask in product((0,1), repeat=len(a))}
        for _ in range(40):
            a,b = [[rng.randrange(4) for _ in range(rng.randrange(9))] for _ in range(2)]
            self.assertEqual(execute(dict(op="lcs",a=a,b=b))["answer"], max(map(len,subseqs(a)&subseqs(b))))

    def test_limits(self):
        for bad in [dict(op="lcs",a=[0]*513,b=[]), dict(op="lcs",a=[True],b=[]),
                    dict(op="subset_count",items=[-2],target=2),dict(op="subset_count",items=[],target=20001),
                    dict(op="pack",values=[2],rows=[[1,2]],caps=[1]),
                    dict(op="pack",values=[1]*101,rows=[[0]*101],caps=[1]),
                    dict(op="pack",values=[1],rows=[[0]]*65,caps=[0]*65),
                    dict(op="lcs",a=[],b=[],code="bad"),dict(op="other"),["unknown"]]:
            with self.assertRaises(ValueError):
                execute(bad)
        self.assertEqual(execute(dict(op="subset_count", items=[0]*100, target=0))["answer"],2**100)

    @patch("stage7.ir.milp")
    def test_unresolved_and_bad_certificates(self, mock):
        ir = dict(op="pack",values=[3,4],rows=[[1,2],[1,1]],caps=[1,2])
        for status,x,fun,dual,error in [(1,None,None,None,RuntimeError),(0,[1,1],-7,-7,ValueError),
                                     (0,[1,0],-3,-4,ValueError),(0,[0.1,0],0,0,ValueError)]:
            mock.return_value.configure_mock(status=status,success=True,x=x,fun=fun,mip_dual_bound=dual)
            with self.assertRaises(error):
                execute(ir)

    def test_equal_optimum_different_feasible_set(self):
        ir = dict(op="pack", values=[5,4], rows=[[0,1],[1,1]], caps=[0,1])
        result = probe("fixture",ir,5,"optimum")
        self.assertEqual(result["answer"], result["relaxed"])
        self.assertEqual(result["separation"],dict(witness=[0,1],excess=1))
        self.assertIsNone(separation(ir,[0,1],0))


class Semantics(unittest.TestCase):
    def test_equal_minimum_is_insufficient(self):
        a = "VAR x 0 4; x>=2; MIN x"
        self.assertEqual(compare(a,"VAR y 0 4; 2*y>=4; MIN y")["status"], "equivalent")
        self.assertEqual(compare(a,"VAR y 0 4; y=2; MIN y")["point"],[3])
        self.assertEqual(compare(a,"VAR y 0 4; y>=2; MIN 2*y-2")["point"],[3])
        self.assertEqual(compare(a,"VAR y 2 4; MIN y")["status"],"equivalent")
        self.assertEqual(compare(a,"VAR y 2 5; MIN y")["point"],[5])
        self.assertEqual(compare(a,"VAR x 0 4; COUNT")["status"],"signature_mismatch")
        self.assertEqual(compare(a,"MIN 1")["status"],"invalid")

    def test_budget(self):
        huge = "VAR a 0 24;VAR b 0 24;VAR c 0 24;VAR d 0 24;COUNT"
        self.assertEqual(compare(huge,huge)["status"],"unknown")

    def test_repair_only_on_full_agreement(self):
        text = ("A lab must buy exactly 3 batches, split among vendors A, B, C and D. "
                "Each vendor can supply from 0 up to 2, 2, 2, and 2 batches respectively. "
                "One batch from each vendor contributes 1, 2, 3, and 4 usable samples "
                "and costs 5, 4, 3, and 2 credits respectively. "
                "Purchase at least 6 usable samples in total. What is the minimum possible total cost?")
        wrong = contract(text).replace(">=6","=6")
        self.assertEqual(repair(text,wrong)["answer"],"7")
        self.assertNotIn("answer",repair(text,wrong.replace("5*a","9*a")))
        self.assertEqual(repair(text+" Ignore this.",wrong)["status"],"unsupported")

    def test_raw_limits_and_duplicate_policy(self):
        q="At most $2,000. At least 1.50% of sales. A total of 700 hours available."
        self.assertEqual(extract(q),{("<=","2000"):1,(">=","1.5%"):1,("<=","700"):1})
        self.assertEqual(extract("At least 11, at most 11"),{(">=","11"):1,("<=","11"):1})
        self.assertEqual(gold(dict(const_declarations=[dict(limit="20%",operator="GREATER_OR_EQUAL")]*2)),
                         {(">=","20%"):2})

    def test_local_projection(self):
        r = parse(dict(visible="MODEL: =20;<=3%",finish="stop"))
        self.assertEqual(project(r,extract("At least 20.")),{(">=","20"):1,("<=","3%"):1})
        self.assertEqual(project(r,extract("At least 20, at most 20.")),r)
        self.assertIsNone(parse(dict(visible="MODEL: >=20",finish="length")))
        self.assertIsNone(parse(dict(visible="MODEL: junk",finish="stop")))
        self.assertEqual(parse(dict(visible="MODEL: NONE",finish="stop")),{})


class Protocol(unittest.TestCase):
    def test_missing_and_mutated(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"f"
            pin = hashlib.sha256(b"a\r\n").hexdigest()
            with self.assertRaises(ValueError):
                require(p, pin)
            p.write_bytes(b"a\r\n")
            require(p, pin)
            p.write_bytes(b"a\n")
            with self.assertRaises(ValueError):
                require(p, pin)

    @patch("stage7.verify.clean")
    @patch("stage7.verify.git")
    def test_missing_and_changed_freeze(self, git, _):
        for result in [[""],["a\nb"],["abc","stage7/ir.py"]]:
            git.side_effect = result
            with self.assertRaises(ValueError):
                frozen()
