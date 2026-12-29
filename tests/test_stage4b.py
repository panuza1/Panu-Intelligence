"""Unit tests for Stage 4B closed exact math/combinatorial engine, experience memory, and FDS-Repair."""
import unittest

from stage4b.exact_engine import solve_finite, execute_safe
from stage4b.fds_repair import assess_finite, extract_model
from stage4b.memory import retrieve_strategy


class ExactEngineTests(unittest.TestCase):
    def test_finite_domain_extensions_and_pruning(self):
        # Parenthesized MIN(expr), implicit multiplication, chained bounds, quadratic term
        prog = "VAR a 0 5; VAR b 0 5; 3 <= a+b <= 6; a*b >= 4; MIN(2a^2 + 3b^2 - a*b)"
        pr = solve_finite(prog, prune=True)
        ex = solve_finite(prog, prune=False)
        self.assertEqual(pr["error"], "")
        self.assertEqual(pr["answer"], ex["answer"])
        self.assertEqual(pr["answer"], "16")  # a=2,b=2 -> 8+12-4=16
        self.assertLess(pr["visits"], ex["visits"])

    def test_closed_loops_and_number_theory(self):
        self.assertEqual(execute_safe("?sum_i(n, 1, 10, n^2)")["answer"], "385")
        self.assertEqual(execute_safe("?count_i(n, 1, 30, isprime(n) and n%4==1)")["answer"], "4")
        self.assertEqual(execute_safe("?modpow(3, 100, 1000)")["answer"], "1")
        self.assertEqual(execute_safe("?modinv(7, 26)")["answer"], "15")
        self.assertEqual(execute_safe("?fibmod(100, 1000)")["answer"], "75")
        self.assertEqual(execute_safe("?numdiv(72) + sumdiv(12) + totient(36)")["answer"], str(12 + 28 + 12))
        # Reject unsafe constructs
        for bad in ("?__import__('os')", "?open('x')", "?sum_i(i, 1, 999999, i)", "?2^1000"):
            self.assertEqual(execute_safe(bad)["answer"], "", bad)

    def test_degenerate_domain_guard_and_extraction(self):
        q = "Four switches from 0 up to 6, 4, 5, 5. Sum at least 7. Count."
        bad = "VAR a 0 6; VAR b 4 4; VAR c 5 5; VAR d 5 5; a+b+c+d>=7; COUNT"
        ev = assess_finite(bad, q)
        self.assertTrue(ev["issues"])
        self.assertTrue(any("Degenerate" in s for s in ev["issues"]))
        self.assertEqual(extract_model("**MODEL:** VAR x 0 5; x>=2; COUNT"), "VAR x 0 5; x>=2; COUNT")

    def test_experience_memory_tags(self):
        tags, advice = retrieve_strategy("Find the remainder when 7^2025 is divided by 1000.")
        self.assertIn("modular_nt", tags)
        self.assertIn("CRT", advice)


if __name__ == "__main__":
    unittest.main()
