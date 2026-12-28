"""No network or weights required."""
import tempfile
import unittest
from pathlib import Path

from panu.backend import Reply
from panu.engine import prompt_for
from panu.repair import grouping, learn_order, search, TREES, values
from panu.results import paired
from panu.study import SharedDraws
from panu.tasks import Problem, verify
from panu.transfer import prompt, select


class Recorder:
    kind = "fixture"

    def __init__(self):
        self.requests = []

    def ask(self, prompt, cap, seed, temperature):
        self.requests.append((prompt, cap, seed, temperature))
        return Reply("<think>private</think>\nFINAL: 10", 20, min(7,cap), .1,
                     "length" if cap<=7 else "stop")


class Sharing(unittest.TestCase):
    def test_reuse_is_strict_and_resumable(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"requests.jsonl"
            base = Recorder()
            client = SharedDraws(base,path,{"model":"a"})
            self.assertEqual(client.ask("a",9,1,.7).text,"FINAL: 10")
            client.ask("a",9,1,.7)
            client.ask("a",8,1,.7)
            client.ask("a",7,1,.7)
            client.ask("a",6,1,.7)
            self.assertEqual(len(base.requests),3)
            client = SharedDraws(base,path,{"model":"a"})
            client.ask("a",7,1,.7)
            client.ask("a",100,1,.7)
            self.assertEqual(len(base.requests),3)
            client.ask("a",10,2,.7)
            client.ask("a",10,1,.5)
            client.ask("b",10,1,.7)
            self.assertEqual(len(base.requests),6)
            self.assertNotIn("private",path.read_text())
            with self.assertRaises(ValueError):
                SharedDraws(base,path,{"model":"b"})

    def test_no_oversized_context_or_truncation_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            base = Recorder()
            client = SharedDraws(base,Path(td)/"ledger",{})
            client.ask("p",5,1,.5)
            client.ask("p",8,1,.5)
            self.assertEqual(len(base.requests),2)
            with self.assertRaises(RuntimeError):
                client.ask("new",1261,1,.5)


class GroupSearch(unittest.TestCase):
    @staticmethod
    def puzzle(numbers):
        return Problem(str(numbers), "countdown", 3, "Make 24.", {"numbers": numbers,"target":24})

    def test_every_shape_round_trips(self):
        nums = [2,3,5,7]
        self.assertEqual(len(set(TREES)),15)
        for index,t in enumerate(TREES):
            vs = list(values(t, nums))
            self.assertLessEqual(len(vs),216)
            self.assertEqual(grouping(nums,vs[-1][1]),index)
        for expr in ["2+2+3+7", "2**3+5*7", "foo", "1/0", "2+"*200]:
            self.assertIsNone(grouping(nums,expr))

    def test_duplicate_leaves_fractional_witness_and_unsat(self):
        p = self.puzzle([3,3,8,8])
        order = list(range(15))
        good = search(p,order,1,candidate="8/(3-8/3)")
        self.assertIsNotNone(good["predicted"])
        self.assertTrue(verify(p,good["answer"]).valid)
        self.assertLessEqual(good["nodes"],216)
        bad = search(self.puzzle([1,1,1,1]),order,15,seed=42)
        self.assertFalse(bad["answer"])
        self.assertEqual(len(set(bad["groupings"])),15)
        self.assertRaises(ValueError,search,p,order,16)
        self.assertRaises(ValueError,search,p,[0]*15,3)

    def test_recursive_coverage_and_fallback(self):
        ps=[self.puzzle([3,3,8,8]), self.puzzle([1,2,3,4])]
        order=learn_order(ps)
        self.assertEqual(sum(x["newly_covered"] for x in order["rounds"]),2)
        self.assertEqual(sorted(order["order"]),list(range(15)))
        for p in ps:
            r=search(p,order["order"],3,candidate="no answer")
            self.assertIsNone(r["predicted"])
            self.assertEqual(r["groupings"][0],order["order"][0])
            self.assertTrue(verify(p,r["answer"]).valid)


class Statistics(unittest.TestCase):
    def test_bootstrap_clusters_seeds(self):
        a = {("x",1):1, ("x",2):0, ("y",1):0, ("y",2):1}
        b = {k:0 for k in a}
        paired_stats=paired(a,b)
        self.assertEqual(paired_stats["bootstrap95"],[.5,.5])
        self.assertEqual(paired_stats["puzzles"],2)
        del a["x",1]
        with self.assertRaises(ValueError):
            paired(a,b)
        del b["x",1]
        with self.assertRaises(ValueError):
            paired(a,b)


class Transfer(unittest.TestCase):
    def test_whitelisted_calculator_and_independent_sides(self):
        self.assertEqual(select("(.2+0.1)*10 = 4","calculator"),"3")
        self.assertEqual(select("(.2+0.1)*10 = 4","rhs"),"4")
        self.assertEqual(select("-(3+2)/7=?","calculator"),"-5/7")
        self.assertEqual(select("2+2 = 4 = 5","rhs"),"")
        self.assertEqual(select("1/0 = 5","rhs"),"5")
        for expr in ("1/0","2**3","1_000","__import__('os')","[3]","1e2","9//3","(lambda:3)()","3,4","3"*30):
            self.assertEqual(select(expr+"=5","calculator"),"")

    def test_compact_prompts_use_public_text(self):
        p=Problem("number","wordmath",3,"A story.\nReturn a single number.",{})
        self.assertNotIn("Return a single number.",prompt(p,"equation"))
        self.assertIn("FINAL:",prompt(p,"equation"))
        self.assertIn("FINAL:",prompt_for(p,compact=True))
        self.assertNotIn("Checker feedback",prompt(p,"number"))


if __name__=="__main__":
    unittest.main()
