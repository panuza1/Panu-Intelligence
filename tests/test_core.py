import json
import random
import tempfile
import unittest
from pathlib import Path
from dataclasses import asdict

from panu.backend import Reply, FixtureChat
from panu.benchmark import run_benchmark, compare, export_frontier, import_frontier, read_json
from panu.classical import solve
from panu.engine import Policy, Settings, run_method, METHODS
from panu.evolve import evolve, mutate
from panu.tasks import Problem, Item, correct, verify, generate, load, final_answer, import_gsm, read_jsonl


class Scripted:
    kind = "fixture"
    def __init__(self, answers, cost=4):
        self.answers = iter(answers)
        self.requests = []
        self.cost = cost

    def ask(self, prompt, cap, seed, temperature):
        self.requests.append((prompt, cap, seed, temperature))
        return Reply(next(self.answers), 20, min(cap, self.cost), 0.1, "stop")


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.p = Problem("a", "subset", 1, "Choose indices of [2, 3, 7] to get 5.", {"numbers":[2,3,7],"target":5})
        self.math = Problem("m", "wordmath", 1, "What is 4+4?", {})

    def test_verification(self):
        self.assertTrue(verify(self.p, "[0,1]").valid)
        for bad in ("[0,0]", "[true,1]", "[-1]", "[3]", "not json"):
            self.assertFalse(verify(self.p, bad).valid)
        self.assertGreater(verify(self.p, "[0]").score, 0)
        c = Problem("c","countdown",1,"",{"numbers":[2,3,4],"target":14})
        self.assertTrue(verify(c, "2+3*4").valid)
        for bad in ("14", "2+3*4+0", "2**3+4", "2/0", "__import__('os')"):
            self.assertFalse(verify(c,bad).valid)
        g = Problem("g","coloring",1,"",{"n":3,"k":2,"edges":[[0,1],[1,2]]})
        self.assertTrue(verify(g,"[0,1,0]").valid)
        self.assertFalse(verify(g,"[0,0,1]").valid)
        self.assertIsNone(verify(self.math,"8"))
        self.assertTrue(correct(Item(self.math,"8"),"8.0"))
        self.assertFalse(correct(Item(self.math,"8"),"4+4"))

    def test_final_format(self):
        self.assertEqual(final_answer("<think>\nFINAL: 99\n</think>\nFINAL: 2"),"2")
        self.assertEqual(final_answer("<think>\nFINAL: 2"),"")
        self.assertEqual(final_answer("Maybe 2"),"")
        self.assertEqual(final_answer("FINAL:\n42"),"")
        self.assertEqual(final_answer("FINAL: 42\r\n"),"42")
        self.assertFalse(correct(Item(self.math,"12"),"1,2"))
        self.assertTrue(correct(Item(self.math,"1234"),"1,234"))

    def test_adaptive_feedback_and_early_stop(self):
        backend = Scripted(["FINAL: [0]", "FINAL: [0,1]"])
        r = run_method(self.p,backend,"adaptive",Settings(budget=64,calls=4))
        self.assertEqual(r["calls"],2)
        self.assertEqual(r["stop"],"verified")
        self.assertIn("Selected sum is 2",backend.requests[1][0])
        self.assertEqual(r["answer"],"[0,1]")
        self.assertLessEqual(r["completion_tokens"],64)

    def test_no_gold_or_verifier_in_ablation(self):
        b=Scripted(["FINAL: 7","FINAL: 8","FINAL: 8"])
        r=run_method(self.math,b,"adaptive",Settings(64,4))
        self.assertEqual(r["stop"],"agreement")
        self.assertEqual(r["answer"],"8")
        self.assertTrue(all(a["score"] is None for a in r["attempts"]))
        self.assertFalse(any("Checker feedback" in a[0] for a in b.requests))
        b=Scripted(["FINAL: [0,1]", "FINAL: [0,1]"])
        r=run_method(self.p,b,"no_verify",Settings(64,4))
        self.assertEqual(r["stop"],"agreement")
        self.assertTrue(all(a["accepted"] is None for a in r["attempts"]))

    def test_all_caps(self):
        for method in METHODS:
            b=Scripted(["FINAL: [0]"]*8,cost=1000)
            r=run_method(self.p,b,method,Settings(64,4))
            self.assertLessEqual(r["completion_tokens"],64)
            self.assertLessEqual(r["calls"],4)
            for attempt in r["attempts"]:
                self.assertLessEqual(attempt["completion_tokens"],attempt["cap"])
            if method=="long": self.assertEqual(r["attempts"][0]["cap"],64)
            if method=="direct": self.assertEqual(r["attempts"][0]["cap"],16)
            if method=="no_repair": self.assertTrue(all(a["action"]=="sample" for a in r["attempts"]))

    def test_fixed_strategies(self):
        b=Scripted(["FINAL: [0,1]", "FINAL: [1]", "FINAL: [1]"])
        r=run_method(self.p,b,"verified",Settings(60,3))
        self.assertEqual(r["calls"],3)
        self.assertEqual(r["answer"],"[0,1]")
        b=Scripted(["FINAL: 7","FINAL: 8.0","FINAL: 8"])
        r=run_method(self.math,b,"majority",Settings(60,3))
        self.assertTrue(correct(Item(self.math,"8"),r["answer"]))
        b=Scripted(["FINAL: 8","FINAL: 7"])
        self.assertEqual(run_method(self.math,b,"refine",Settings(64,2))["answer"],"7")

    def test_generation_and_classical(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            m=generate(root/"a",1,12)
            self.assertEqual(m,generate(root/"b",1,12))
            questions=set()
            for split in ("dev","validation","test"):
                items=load(root/"a"/f"{split}.jsonl")
                self.assertEqual(len(items),12)
                for it in items:
                    self.assertNotIn(it.problem.question,questions)
                    questions.add(it.problem.question)
                    if it.problem.family!="wordmath":
                        a,status=solve(it.problem,4)
                        self.assertEqual(status,"solved",it.problem)
                        self.assertTrue(correct(it,a))

    def test_resume_and_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            generate(root/"data",1,12)
            data=root/"data/dev.jsonl"
            args=(data,root/"run",FixtureChat(),"fixture",["direct","adaptive"],Settings(64,3),Policy(),{})
            run_benchmark(*args,limit=3)
            path=root/"run/rows.jsonl"
            first=path.read_bytes()
            with path.open("ab") as f: f.write(b'{"incomplete":')
            run_benchmark(*args,limit=3)
            self.assertEqual(path.read_bytes(),first)
            with self.assertRaises(ValueError): run_benchmark(*args,limit=4)
            result=compare(root/"run","direct",root/"run","direct",root/"comparison.json")
            self.assertEqual(result["left_minus_right_accuracy"],0)
            self.assertEqual(result["paired_bootstrap_95ci"],[0,0])

    def test_interrupted_run_reuses_completed_rows(self):
        class Interrupted(FixtureChat):
            def __init__(self):
                self.n=0
            def ask(self,*args):
                self.n+=1
                if self.n==2: raise RuntimeError("simulated backend failure")
                return super().ask(*args)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            generate(root/"data",1,12)
            data=root/"data/dev.jsonl"
            args=("fixture",["direct"],Settings(64,4),Policy(),{})
            with self.assertRaises(RuntimeError):
                run_benchmark(data,root/"run",Interrupted(),*args,limit=3)
            path=root/"run/rows.jsonl"
            before=path.read_bytes()
            self.assertEqual(len(read_jsonl(path)),1)
            run_benchmark(data,root/"run",FixtureChat(),*args,limit=3)
            self.assertTrue(path.read_bytes().startswith(before))
            self.assertEqual(len(read_jsonl(path)),3)

    def test_frontier_import_no_gold_and_refuse_fixture_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            generate(root/"data",1,12)
            data=root/"data/dev.jsonl"
            export_frontier(data,root/"prompts.jsonl")
            prompts=read_jsonl(root/"prompts.jsonl")
            self.assertTrue(all(set(r)=={"id","prompt"} for r in prompts))
            answers=root/"answers.jsonl"
            answers.write_text("".join(json.dumps({"id":r["id"],"response":"FINAL: 0"})+"\n" for r in prompts))
            report=import_frontier(data,answers,root/"external","test-fixture","Synthetic unit test only",None)
            self.assertEqual(report["frontier"]["overall"]["n"],len(prompts))
            self.assertIsNone(report["frontier"]["overall"]["mean_completion_tokens"])
            run_benchmark(data,root/"fixture",FixtureChat(),"fixture",["direct"],Settings(64,3),Policy(),{})
            with self.assertRaises(ValueError):
                compare(root/"fixture","direct",root/"external","frontier",root/"bad.json")

    def test_evolution_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            generate(root/"data",1,12)
            # Evolution must succeed even with no test file available.
            (root/"data/test.jsonl").unlink()
            args=(root/"data",root/"evo",FixtureChat(),"fixture",{},Settings(64,3))
            state=evolve(*args,1,.05,"model",2)
            self.assertEqual(len(state["history"]),1)
            state=evolve(*args,2,.05,"model",2)
            self.assertEqual(len(state["history"]),2)
            self.assertEqual(read_json(root/"evo/policy.json"),state["incumbent"])
            self.assertIn("evaluation_completion_tokens",read_json(root/"evo/tuning_cost.json"))
            self.assertNotEqual(mutate(Policy(),random.Random(0)),Policy())
            with self.assertRaises(ValueError): Policy(exploration=float("nan"))

    def test_import_gsm8k(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/"gsm.jsonl"
            source.write_text('{"question":"2+3?","answer":"2+3=5\\n#### 5"}\n')
            import_gsm(source,root/"out.jsonl")
            it=load(root/"out.jsonl")[0]
            self.assertTrue(correct(it,"5"))


if __name__=="__main__":
    unittest.main()
