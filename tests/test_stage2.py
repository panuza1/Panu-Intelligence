"""Unit tests for Stage 2 sandboxed math execution, canonicalization, disjoint splits, and CM-NSV logic."""
import unittest

from stage2.sandbox import canonical_math_answer, read_math_response, extract_python_code, run_sandbox
from stage2.cm_nsv import evaluate_item as eval_2a, majority_vote
from stage2.pot_cm_nsv import evaluate_item as eval_2b
from stage2.data import Item


class SandboxTests(unittest.TestCase):
    def test_canonical_math_answers(self):
        self.assertEqual(canonical_math_answer("42"), "42")
        self.assertEqual(canonical_math_answer("-1,234"), "-1234")
        self.assertEqual(canonical_math_answer(r"\frac{6}{8}"), "3/4")
        self.assertEqual(canonical_math_answer(r"-\dfrac{15}{5}"), "-3")
        self.assertEqual(canonical_math_answer(r"\boxed{\frac{2}{9}}"), "2/9")
        self.assertEqual(canonical_math_answer("0.25"), "1/4")
        self.assertEqual(canonical_math_answer("2/0"), "")

    def test_read_math_response(self):
        self.assertEqual(read_math_response("Steps...\nFINAL: -7/3")["answer"], "-7/3")
        self.assertEqual(read_math_response(r"Thus the answer is $\boxed{\frac{4}{6}}$.")["answer"], "2/3")
        self.assertEqual(read_math_response("Final answer: 108")["answer"], "108")
        self.assertEqual(read_math_response("Truncated prose without final")["answer"], "")

    def test_sandbox_exact_math_and_security(self):
        res = run_sandbox("from fractions import Fraction\nANSWER = Fraction(1, 3) + Fraction(1, 6)")
        self.assertTrue(res["ok"])
        self.assertEqual(res["answer"], "1/2")
        res2 = run_sandbox("total = sum(n for n in range(1, 100) if n % 7 == 0 and n % 5 == 2)\nprint(total)")
        self.assertTrue(res2["ok"])
        self.assertEqual(res2["answer"], "126")
        # SymPy CAS symbolic algebra inside sandbox
        res3 = run_sandbox("from sympy import symbols, solve\nx = symbols('x')\nr = solve(x**2 - x - 1, x)[0]\nANSWER = r**3 - 2*r + 1")
        self.assertTrue(res3["ok"])
        self.assertEqual(res3["answer"], "2")
        # Security rejections
        for bad in (
            "import os\nANSWER = 1",
            "from subprocess import run\nANSWER = 1",
            "ANSWER = open('x').read()",
            "ANSWER = __import__('os')",
            "ANSWER = ().__class__.__bases__",
            "ANSWER = 2 ** 999999",
            "while True:\n  pass",
        ):
            r = run_sandbox(bad, timeout=0.4)
            self.assertFalse(r["ok"], bad)
            self.assertEqual(r["answer"], "")

    def test_extract_python_code(self):
        txt = "Here:\n```python\nANSWER = 5 * 7\n```\nDone."
        self.assertEqual(extract_python_code(txt), "ANSWER = 5 * 7")


class ControllerTests(unittest.TestCase):
    def test_cm_nsv_early_stop_and_escalation(self):
        class MockLedger:
            def __init__(self, responses):
                self.responses = responses
                self.rows = {}
                self.calls = []

            def draw(self, task, rep, tag, msg, cap, offset=0):
                key = f"{tag}_{offset}"
                self.calls.append(key)
                r = dict(id=key, prompt=50, generated=30, seconds=0.5, finish="stop", **self.responses[key])
                self.rows[key] = r
                return r

        # Consensus on Pass 1 stops in 2 draws (cot_100 + program_0)!
        item = Item("t1", "How many apples in 5 bags of 7?", "gsm")
        led = MockLedger({
            "cot_100": dict(answer="35", route="strict"),
            "cot_101": dict(answer="35", route="strict"),
            "cot_102": dict(answer="35", route="strict"),
            "program_0": dict(candidate="?5*7"),
            "plan_2": dict(candidate="?5*7"),
        })
        rows = {r["method"]: r for r in eval_2a(item, 73, led)}
        self.assertEqual(rows["cm_nsv"]["answer"], "35")
        self.assertEqual(rows["cm_nsv"]["route"], "consensus_1")
        self.assertEqual(rows["cm_nsv"]["calls"], 2)

        # Disagreement where symbolic is right and judge confirms it!
        led2 = MockLedger({
            "cot_100": dict(answer="12", route="strict"),
            "cot_101": dict(answer="12", route="strict"),
            "cot_102": dict(answer="12", route="strict"),
            "program_0": dict(candidate="?5*7"),
            "plan_2": dict(candidate="?5*7"),
            "cm_judge_103": dict(candidate="?5*7", fallback_answer=""),
        })
        rows2 = {r["method"]: r for r in eval_2a(item, 73, led2)}
        self.assertEqual(rows2["sc3"]["answer"], "12")
        self.assertEqual(rows2["cm_nsv"]["answer"], "35")
        self.assertEqual(rows2["cm_nsv"]["route"], "cm_judge_sym")

    def test_pot_cm_nsv_consensus_and_repair(self):
        class MockLedger:
            def __init__(self, responses):
                self.responses = responses
                self.rows = {}

            def draw(self, uid, rep, tag, msg, cap, offset=0, native=False):
                key = f"{tag}_{offset}"
                r = dict(id=key, prompt=100, generated=80, seconds=1.0, finish="stop", **self.responses[key])
                self.rows[key] = r
                return r

        item = Item("m1", "Find 3 + 4.", "math")
        led = MockLedger({
            "cot_0": dict(answer="7", route="final"),
            "cot_1": dict(answer="7", route="final"),
            "cot_2": dict(answer="7", route="final"),
            "pot_10": dict(code="ANSWER = 1 / 0"),
            "pot_fix_11": dict(code="ANSWER = 3 + 4"),
        })
        rows = {r["method"]: r for r in eval_2b(item, 73, led)}
        self.assertEqual(rows["pot1"]["answer"], "")
        self.assertEqual(rows["pot_repair"]["answer"], "7")
        self.assertEqual(rows["pot_cm_nsv"]["answer"], "7")
        self.assertEqual(rows["pot_cm_nsv"]["route"], "consensus_1")


if __name__ == "__main__":
    unittest.main()
