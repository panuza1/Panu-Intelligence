# Translation, verification and Dual-Paradigm Neuro-Symbolic Verification (DP-NSV) plan

Extension of [the direct-baseline protocol](SEMANTIC_PROTOCOL.md), locked in `evidence/semantic/translate-freeze.json` before running Qwen3-4B on the held-out translation evaluation. All solver, diagnostic and controller development used exclusively prior GSM8K items (`data/gsm-sample.jsonl`) and synthetic unit tests; all new baseline responses (`native.jsonl`, `base.jsonl`) and held-out labels (`data/semantic/key.json`) remained completely withheld during design and selection. Primary outcome and GSM8K contrast remain unchanged.

## Language and exact symbolic solver (`semantics/solver.py`)

Use a semicolon-separated set of named mathematical relations and one requested expression introduced by a question mark, e.g. `x+y=20; 3*x+7*y=92; ?y`. Only numeric literals, named references, exact arithmetic, a closed set of pure mathematical functions (`min`, `max`, `choose`, `gcd`, `lcm`, `fact`, `sqrt`, `ceil`, `floor`, `abs`), bounds (`<`, `<=`, `>`, `>=`, `minint`, `maxint`) and safe sequential SSA updates (`+=`, `-=`, `*=`, `/=` on previously declared variables) are supported. There is no general-purpose code execution. Safe syntax normalization strips currency `$`, outside-call thousands commas, unicode operators, and implicit multiplication (`2x`, `2(x+1)`). No reference answer, historical response, problem ID or private variation enters any prompt.

The compiler performs exact rational substitution, reduced row echelon form (RREF) Gaussian elimination over $\mathbb{Q}$ (retaining the optimization variable free when intermediate variables depend on it, and supporting exact homogeneous ratio cancellation), exact 1D rational/quadratic solving with constraint filtering (accepting only a unique rational root that satisfies all inequalities and non-zero denominators), integer-bound projection via `floor`/`ceil` (including strict `<`/`>` bounds), and an independent final substitution check over all constraints. It rejects infeasibility, underdetermined targets, ambiguous roots, irrational square roots, unsupported functions and overflow beyond 512-bit rational bounds.

## Controller and ablation ladder (`semantics/translator.py`)

All semantic arms operate in non-thinking mode and share a hard ceiling of 256 generated tokens across all calls per item (matching `direct256`):

1. **`program` (Pass 1, cap 96)**: Fast one-line direct symbolic translation (`MODEL: var1=expr1; ...; ?target`) with public lexical guidance cues (transfers, percentages, time/length/currency unit conversions, ratios, totals, discrete limits).
2. **`projected`**: Applies exact discrete extremum projection (`ceil`/`floor`) to `program` when an explicit minimum or maximum whole-number count yields a non-integer relaxation.
3. **`take_revision` & `diag_adaptive` (Pass 2, conditional, cap `min(112, 256 - g1)`)**: Triggered only when public symbolic diagnostics (`assess`) flag Pass 1 for a solver error, bare uncomputed literal, dangling defined variable unused in `?target`, negative target or intermediate count on nonnegative word problems, fractional discrete count, relevant unreferenced numeric input (filtering benign `1`, ordinals like `6th`, and percentages already written as decimals), or local $\pm 10\%$ quantity cancellation. The revision prompt supplies the exact executed variable trace and public checker notes with an anti-echo instruction. `take_revision` accepts the revision unconditionally; `diag_adaptive` accepts only if the lexicographic penalty `[solver_error, strong_domain_issues, soft_grounding_issues]` strictly decreases (retaining Pass 1 on ties).
4. **`adaptive` (DP-NSV — Dual-Paradigm Neuro-Symbolic Verification)**: Within the remaining budget (`>= 64` tokens), runs a complementary **Plan-then-Model** paradigm (`plan`, cap `min(128, 256 - used)`) that writes 2–3 ultra-short semantic mapping bullets ($\le 35$ words, no arithmetic) before emitting `MODEL: ...` (only the extracted `MODEL:` string is stored; no reasoning prose is retained).
   - If `best_diag` and `plan` agree on the exact rational answer, stop early (verified consensus).
   - If one paradigm strictly improves the syntax/strong-domain penalty tier, adopt it.
   - If both paradigms solve validly at the same strong tier and disagree on the exact rational answer (and `>= 48` tokens remain), run **Exact-Trace Adjudication** (`judge`, cap `min(96, 256 - used)`), presenting both candidate models alongside their exact solver-computed variable values and final answers, accepting the adjudicated model if it executes cleanly without worsening the strong penalty tier.
5. **`cascade`**: Offline routing simulation charging the 96-token single-equation baseline first, escalating to `projected` only if the equation is invalid or flagged by `assess`, and accepting `projected` if its public penalty is strictly lower.
6. **`compact96`**: Separate 96-token number-only direct control on the 120 new GSM8K items at seed 73.

### Statistical analysis

- Primary confirmatory contrast: paired exact accuracy for `adaptive` minus `equation` on the 120 held-out GSM8K items at seed 73, using an exact two-sided McNemar test ($\alpha = 0.05$) and 10,000-resample paired percentile bootstrap (RNG 813).
- Full ablation contrasts (`program` vs `equation`, `projected` vs `program`, `diag_adaptive` vs `take_revision`, `diag_adaptive` vs `program`, `adaptive` vs `diag_adaptive`, `adaptive` vs `direct256`, `adaptive` vs `native1536`, `cascade` vs `equation`, `equation` vs `rhs`, `direct256` vs `compact96`) and descriptive suites (MATH-500, fresh 6-family suite, 24-item audit and seed-151 repeat).

## Representation robustness test

In the 48-item fresh suite each explicit numeric literal is unique within a question, with three held-out parameter vectors producing distinct exact answers. Rebind every literal matching a public quantity by numerical value to the new vector while leaving other literals fixed. Require the original answer and all three parameter variants to match exactly. Store only public candidates, visible answer fields, character/token counts, request hashes, caps, server usage and latency; never store reasoning traces.
