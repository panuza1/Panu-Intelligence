"""Label-free Cross-Task Mathematical Strategy Memory distilled strictly from Stages 1-3 failure analyses.

Zero answer labels, zero held-out problem text, zero retrieval of prior solutions.
Maps public mathematical structure cues to concise, actionable problem-solving principles.
"""
import re

EXPERIENCE_CARDS = [
    (
        "modular_nt",
        r"\b(remainder|modulo|mod\b|divisible|divisor|prime|gcd|lcm|digit|last\s+\w+\s+digits|base\s+\d+|congruent)\b",
        "Number Theory Strategy: Compute small cases explicitly to spot periodicity or patterns; factor composite moduli via CRT (e.g., mod 8 and mod 125 for mod 1000); check edge cases (0, 1, prime vs composite) before concluding."
    ),
    (
        "poly_alg",
        r"\b(polynomial|roots?|coefficients?|factor|symmetric|recurrence|sequence|a_\{?\d|f\(|functional|real\s+numbers|complex\s+numbers|log_|\\log)\b",
        "Algebra / Polynomial Strategy: Avoid brute-force expansion — use Vieta's formulas, elementary symmetric polynomials, substitutions, or invariant reductions; verify roots satisfy original domain/denominators."
    ),
    (
        "counting_prob",
        r"\b(how\s+many\s+ways|probability|randomly|expected\s+value|subsets?|permutations?|arrangements?|grid|paths?|coloring|coins?|dice|cards?)\b",
        "Counting & Probability Strategy: Decide cleanly whether order matters; check complementary counting or recursion; ALWAYS verify your counting formula on a tiny concrete case (n=2 or n=3) to prevent overcounting/off-by-one errors."
    ),
    (
        "geom_trig",
        r"\b(triangle|circle|tangent|inscribed|circumscribed|area|perimeter|angle|polygon|tetrahedron|sphere|chord|sin|cos|tan|arccos|arcsin|altitude|median)\b",
        "Geometry & Trig Strategy: Choose the cleanest representation (coordinates, similar triangles, power of a point, Stewart's theorem, or area ratios); check triangle inequality and acute/obtuse sign ambiguities."
    ),
    (
        "opt_bound",
        r"\b(minimum|maximum|least|greatest|largest|smallest|at\s+least|at\s+most|inequality|possible\s+value)\b",
        "Extrema & Bounds Strategy: Establish both an algebraic bound (AM-GM, Cauchy-Schwarz, completing the square, or integer floor/ceil) AND explicitly verify an achievable equality/witness point in the allowed domain."
    ),
]

ORTHOGONAL_FRAMINGS = {
    "primary": (
        "Solve systematically using algebraic structure, invariants, or clean reductions. "
        "Keep intermediate steps compact and check your final value against all problem conditions."
    ),
    "orthogonal": (
        "Use a DIFFERENT, constructive problem-solving approach: test concrete small cases or specific values first, "
        "try backward substitution, complementary counting, or a change of variables, and independently verify the final answer."
    ),
}


def retrieve_strategy(question):
    """Return concise label-free strategy principles matched purely by public mathematical keywords."""
    matched = []
    tags = []
    for tag, pattern, advice in EXPERIENCE_CARDS:
        if re.search(pattern, question, re.I):
            tags.append(tag)
            matched.append(advice)
        if len(matched) == 2:
            break
    if not matched:
        tags.append("general")
        matched.append("General Strategy: Simplify the problem with a clean substitution or small-case check before heavy calculation, then verify the final number directly.")
    return tags, " ".join(matched)
