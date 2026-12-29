"""Regression tests of step execution and Stage 3 policy choices."""
import unittest
from stage3.contest import interleave,request
from stage3.math_tool import calculate
from stage3.router import feature,probability,relation,stratum


class MathToolTests(unittest.TestCase):
    def test_arithmetic_and_exact_roots(self):
        self.assertEqual(calculate("choose(10,2)/9"),"5")
        self.assertEqual(calculate("x+y=12;2*x+3*y=26;?x"),"10")
        self.assertEqual(calculate("roots(2,-3,-2)"),"-1/2, 2")
        self.assertEqual(calculate("roots(0,2,1)"),"-1/2")
        self.assertEqual(calculate("roots(1,0,1)"),"no real roots")
        self.assertEqual(calculate("roots(1.25/2,0,-5/8)"),"-1, 1")
        self.assertTrue(calculate("9"*401).startswith("error:"))
        self.assertTrue(calculate("2^800").startswith("error:"))

    def test_incomplete_step_does_not_execute(self):
        draw=dict(finish="length",answer="",visible="<calc>4+5")
        self.assertEqual(request(draw),"")
        draw["finish"]="stop"
        self.assertEqual(request(draw),"4+5")

    def test_interleaving_charges_shared_draws_and_delivers_tool_result(self):
        class Mock:
            def __init__(self):
                self.calls=[]
            def draw(self,uid,tag,messages,cap,seed,stop=None):
                self.calls.append((tag,messages,cap))
                if tag=="tool-start":
                    return dict(finish="stop",answer="",visible="Compute it. <calc>4+5",generated=137)
                return dict(finish="stop",answer="9",visible="FINAL: 9",generated=7)
        for sham in (False,True):
            mock=Mock()
            result=interleave(mock,"mock","What is the sum?",sham)
            self.assertEqual(mock.calls[1][2],1024-137)
            expected="Unavailable." if sham else "9"
            self.assertIn(expected,mock.calls[1][1][-1]["content"])
            self.assertEqual(result["answer"],"9")


class RouterTests(unittest.TestCase):
    def test_text_and_output_features(self):
        self.assertEqual(stratum("What is the minimum number of boxes?"),"constraint")
        self.assertEqual(stratum("Jane has 4 oranges."),"general")
        self.assertEqual(relation("0","0"),"agree")
        self.assertEqual(relation("0",""),"one_or_none")
        self.assertEqual(feature("symbol",dict(answer="4",source="x+y=5; x-y=3; ?x")),"constraints")

    def test_rare_group_shrinks_toward_global_rate(self):
        m={("cot","all","any"):[8,10],("cot","general","any"):[0,1]}
        self.assertAlmostEqual(probability(m,"cot","general"),9/13)
        self.assertAlmostEqual(probability(m,"cot","new"),.75)


if __name__=="__main__":
    unittest.main()
