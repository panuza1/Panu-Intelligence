"""Unit tests for Stage 5 PARC: IR backends, ALLDIFF, UNSAT Core CEGAR, CRT/recurrence cycle detection."""
import unittest

from stage5.ir import execute_parc, solve_finite
from stage5.parc import assess_parc, select_grammar


class PARCTests(unittest.TestCase):
    def test_alldiff_and_pruning(self):
        prog = "VAR a 1 5; VAR b 1 5; VAR c 1 5; ALLDIFF(a,b,c); a!=2; b<c; MIN 3*a+2*b+c"
        pr = solve_finite(prog, prune=True)
        ex = solve_finite(prog, prune=False)
        self.assertEqual(pr["error"], "")
        self.assertEqual(pr["answer"], ex["answer"])
        self.assertEqual(pr["answer"], "10")  # a=1, b=2, c=3 -> 3+4+3=10
        self.assertLess(pr["visits"], ex["visits"])

    def test_unsat_core_extracts_exact_conflict(self):
        # Exact failure from Study 4B-2 s4bfin-2-2!
        bad = "VAR a 0 7; VAR b 0 7; VAR c 0 8; VAR d 0 5; 10*a+9*b+8*c+11*d=22; 10*a+9*b+8*c+11*d>=201; MIN 9*a+6*b+2*c+10*d"
        ev = assess_parc(bad, "Buy 22 batches, at least 201 samples.")
        self.assertTrue(ev["issues"])
        self.assertTrue(any("UNSAT CORE" in s for s in ev["issues"]))
        self.assertIn("10*a+9*b+8*c+11*d=22", " ".join(ev["issues"]))
        self.assertIn("10*a+9*b+8*c+11*d>=201", " ".join(ev["issues"]))

    def test_nt_crt_and_recurrence_cycle_detection(self):
        # CRT: x = 2 (mod 5), x = 3 (mod 7) -> 17
        self.assertEqual(execute_parc("?crt(2, 5, 3, 7)")["answer"], "17")
        # Recurrence a_0=1, a_1=1, a_k=(a_{k-1}+a_{k-2}) mod 1000 for n=100 -> F_100 mod 1000 = 75?
        # Note a_0=1, a_1=1 is shifted Fibonacci (F_{101} mod 1000); test a_0=0, a_1=1 -> F_100 mod 1000 = 75!
        self.assertEqual(execute_parc("?recmod2(0, 1, 1, 1, 0, 100, 1000)")["answer"], "75")
        # Huge index N=10^7 with cycle detection
        r_huge = execute_parc("?recmod2(1, 3, 2, 5, 1, 1000000, 37)")
        self.assertEqual(r_huge["error"], "")
        self.assertTrue(0 <= int(r_huge["answer"]) < 37)
        # Sum with boolean condition
        self.assertEqual(execute_parc("?sum_i(n, 1, 20, (n%5==2 and gcd(n,2)==1)*n)")["answer"], "24")  # 7 + 17 = 24

    def test_automatic_grammar_selection(self):
        self.assertEqual(select_grammar("Four switches from 0 up to 5.")[0], "finite_csp")
        self.assertEqual(select_grammar("A sequence a_0 = 1, a_1 = 2, a_k = ...")[0], "nt_loop")

    def test_gbnf_rules_use_hyphens_not_underscores(self):
        import re
        from stage5.grammar import FINITE_CSP_GBNF, NT_LOOP_GBNF, UNIFIED_PARC_GBNF
        for g in (FINITE_CSP_GBNF, NT_LOOP_GBNF, UNIFIED_PARC_GBNF):
            for ln in g.splitlines():
                if "::=" in ln:
                    lhs = ln.split("::=", 1)[0].strip()
                    self.assertRegex(lhs, r"^[a-z0-9-]+$", f"Invalid GBNF rule name: {lhs}")

    def test_pow_alias_and_intent_cegar(self):
        self.assertEqual(execute_parc("?(pow(15, 7824, 101) + modinv(23, 101)) % 101")["answer"], "90")
        ev = assess_parc("?sum_i(p, 10, 50, (isprime(p) and p%4==1)*p)", "How many prime numbers p between 10 and 50 satisfy p = 1 (mod 4)?")
        self.assertTrue(any("COUNT" in s for s in ev["issues"]))

    def test_hybrid_gbnf_rules(self):
        from stage5.hybrid import HYBRID_PARC_GBNF, UNIFIED_ONLY_GBNF
        for g in (HYBRID_PARC_GBNF, UNIFIED_ONLY_GBNF):
            for ln in g.splitlines():
                if "::=" in ln:
                    lhs = ln.split("::=", 1)[0].strip()
                    self.assertRegex(lhs, r"^[a-z0-9-]+$", f"Invalid GBNF rule name: {lhs}")


if __name__ == "__main__":
    unittest.main()
