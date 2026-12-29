"""Regressions for graph composition, cycle bounds, and optimality certificates."""
import unittest

from stage4.graph import Graph,Plan,joined,output,parse_plan
from stage4.resources import dense,generated,search,witness
from stage4.finite import solve
from stage4.refined import normalize_plan


class Scripted:
    def __init__(self,answers):
        self.answers=iter(answers)
        self.calls=[]

    def draw(self,uid,tag,messages,cap,seed):
        self.calls.append((tag,messages[0]["content"],cap))
        text=next(self.answers)
        return dict(visible=text,answer=text.removeprefix("FINAL: ") if text.startswith("FINAL: ") else "",
                    generated=min(cap,35),id=f"draw-{len(self.calls)}")


class Decomposition(unittest.TestCase):
    def test_parse_and_compose(self):
        p=parse_plan("A: What is the numerator?\nB[a]: What is the denominator?\nJOIN: a/b")
        self.assertTrue(p.dependent)
        self.assertEqual(joined(p,"8","6"),"4/3")
        self.assertFalse(joined(p,"8","0"))
        self.assertFalse(parse_plan("A: What is the numerator?\nB: What is the denominator?\nJOIN: a/a"))
        self.assertFalse(parse_plan("A: What is the numerator?\nB: What is the other number?\nJOIN: a+b; x=10"))

    def test_refined_plan_normalizes_only_display_math(self):
        text=r"JOIN: $\frac{a}{b}$"
        p=parse_plan(normalize_plan("A: What is the numerator?\nB [a]: What is the divisor?\n"+text))
        self.assertTrue(p.dependent)
        self.assertEqual(joined(p,"9","6"),"3/2")

    def test_safe_calc_and_exact_result(self):
        self.assertEqual(output("CALC: 9*8/3"),("24","arithmetic"))
        self.assertEqual(output("CALC: 6**9000"),("","missing"))
        self.assertEqual(output("FINAL: 0"),("0","answer"))

    def test_one_recursive_split_and_numeric_evidence(self):
        mock=Scripted([
            "A: What is the sum?\nB[a]: What is the divisor?\nJOIN: a/b",
            "SPLIT",
            "A: What is the first addend?\nB: What is the last addend?\nJOIN: a+b",
            "FINAL: 3","FINAL: 9","CALC: 10-6",
        ])
        graph=Graph(mock,"test","Example numerical task.","generic")
        record=graph.solve()
        self.assertEqual(record["answer"],"3")
        self.assertEqual(record["route"],"joined")
        self.assertIn("exact value 12",mock.calls[-1][1])
        self.assertEqual(sum(t["op"]=="join" for t in record["trace"]),2)

    def test_backtrack_after_invalid_join(self):
        mock=Scripted([
            "A: What is the numerator?\nB: What is the denominator?\nJOIN: a/b",
            "FINAL: 6","FINAL: 0","FINAL: 3",
        ])
        record=Graph(mock,"test","A different task.","generic").solve()
        self.assertEqual(record["answer"],"2")
        self.assertEqual(mock.calls[-1][0],"step-backtrack")

    def test_cycle_stops(self):
        mock=Scripted([])
        graph=Graph(mock,"x","A contest problem.","generic")
        self.assertFalse(graph.node("A contest problem.",stack=("a contest problem",)).answer)
        self.assertEqual(graph.trace[0]["op"],"reject_cycle")


class ResourceBounds(unittest.TestCase):
    def test_certificates_match_dense_reference(self):
        for seed in range(15):
            job=generated(seed,width=4,depth=7,degree=3)
            actual=search(job,10000,4,dual=True)
            self.assertTrue(actual["exhaustive"])
            self.assertEqual(actual["cost"],dense(job))
            self.assertEqual(witness(job,actual["path"]),actual["cost"])
            limited=search(job,16,4,dual=True)
            self.assertLessEqual(limited["visited"],16)
            if limited["cost"] is not None:
                self.assertGreaterEqual(limited["cost"],actual["cost"])


class FiniteModel(unittest.TestCase):
    def test_counts_and_pruning_agree(self):
        text="VAR a 0 8; VAR b 0 8; a+b=9; a*b>=14; a!=b; COUNT"
        fast,slow=solve(text),solve(text,prune=False)
        self.assertEqual(fast["answer"],"6")
        self.assertEqual(fast["answer"],slow["answer"])
        self.assertLess(fast["visits"],slow["visits"])

    def test_bounded_aggregate_and_invalid_operator(self):
        self.assertEqual(solve("VAR a 1 6; a%3=1; SUM a")["answer"],"5")
        self.assertEqual(solve("VAR a -3 3; a!=0; MAX a*a")["answer"],"9")
        self.assertTrue(solve("VAR a 0 5; a**4=16; COUNT")["error"])
        self.assertTrue(solve("VAR a 0 5; COUNT",cap=3)["error"])


if __name__=="__main__":
    unittest.main()
