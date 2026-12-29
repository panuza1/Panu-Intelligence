# Stage 5 Research Report: Panu Adaptive Reasoning Compiler (PARC)

## 1. Executive Summary

Building directly on the failure taxonomy of Stage 4B-2 (`FDS-Repair`, 17/24 = 70.8% on 4 finite-domain families), we designed, implemented, and evaluated the **Panu Adaptive Reasoning Compiler (PARC)** on frozen **Qwen3-4B Q4_K_M** (RTX 3050 Laptop 4 GB VRAM, 32 GB RAM, `llama.cpp b13758` / `df263f8d2`, `37/37` CUDA layers, `8,192` context with `q8_0` KV cache).

PARC combines four isolated, zero-weight-update inference-time mechanisms:
1. **Unified Closed-AST Multi-Backend IR (`stage5/ir.py`)**: Automatic backend dispatch across an interval-pruned finite-domain CSP solver (`ALLDIFF`, witness extraction, minimal UNSAT core extraction), an exact rational linear/algebraic solver (`linear_rref`), and a bounded exact number-theory/recurrence engine (`nt_loop` with `crt`, `modpow`/`pow`, `modinv`, `isprime`, `sum_i`, `count_i`, and cycle-detected `recmod2`) — zero `exec()`/`eval()`.
2. **Real GPU GBNF Grammar-Constrained Decoding (`stage5/grammar.py`)**: Per-request llama.cpp GBNF grammar enforcement (`FINITE_CSP_GBNF`, `NT_LOOP_GBNF`, `UNIFIED_PARC_GBNF`) eliminating syntax violations (`mod` vs `%`, `between`, prose leakage) at the token-sampling level.
3. **Counterexample- & Witness-Guided Semantic Repair (`CEGAR`, `stage5/parc.py`)**: Deterministic public verification flagging compiler/scope errors, degenerate single-value domains, UNSAT cores, count-vs-sum intent mismatches, and unreferenced problem integers with concrete solver witnesses.
4. **Label-Free Cross-Task Experience Memory**: Concise, non-leaking syntactic/semantic compilation principles distilled strictly from prior Stage 4B-2 and `s5_dev` error modes.

On **60 completely unseen held-out problems** (`data/stage5/test_public.json`, 6 families × 10 items, cryptographically frozen in `evidence/stage5/parc/test-freeze.json` prior to evaluation), every single component of PARC delivered a **monotonic gain** under common random numbers:

| Arm (Frozen Qwen3-4B, 8192 ctx `q8_0`) | Held-Out Accuracy (`n=60`) | Syntax Valid | Executed OK | CEGAR Repaired (`+Rec/-Reg`) | Mean Out Tokens | Mean GPU Latency | Mean CPU Solver |
|---|---:|---:|---:|---:|---:|---:|---:|
| `reserve_think_2048` (`--think-budget 1536`, cap 2048) | **3 / 60 (5.0%)** | 28 / 60 | 28 / 60 | — | 1,971.0 | 39.38 s | 0.0 ms |
| `direct1024` (`/no_think`, cap 1024) | **5 / 60 (8.3%)** | 21 / 60 | 21 / 60 | — | 957.8 | 18.25 s | 0.0 ms |
| `fds_repair` (Stage 4B-2 Incumbent, cap 512) | **27 / 60 (45.0%)** | 40 / 60 | 40 / 60 | 1 (`+0 / -0`) | 98.8 | 1.98 s | 7.7 ms |
| `parc_raw` (Unified Multi-Backend IR only, cap 512) | **41 / 60 (68.3%)** | 50 / 60 | 50 / 60 | — | 62.2 | 1.30 s | 14.8 ms |
| `parc_gbnf` (+ Real GPU GBNF Decoding) | **47 / 60 (78.3%)** | 56 / 60 | 56 / 60 | — | 62.9 | **1.24 s** | 16.0 ms |
| `parc_gbnf_cegar` (+ Witness & Domain CEGAR Repair) | **52 / 60 (86.7%)** | 56 / 60 | 56 / 60 | **7 (`+5 / -0`)** | 75.6 | 1.51 s | 18.5 ms |
| **`parc_full` (+ Label-Free Experience Memory)** | **59 / 60 (98.3%)** | **60 / 60** | **60 / 60** | **5 (`+3 / -0`)** | **68.6** | **1.45 s** | **17.7 ms** |

---

## 2. Paired Statistical Contrasts (`s5_test`, n=60)

All paired comparisons use exact two-sided McNemar tests and 10,000-resample paired bootstrap 95% confidence intervals (`evidence/stage5/parc/test-analysis.json`):

| Paired Contrast | Accuracy Delta | Wins / Losses | 95% Bootstrap CI | Exact McNemar $p$ | Token Delta | Latency Delta |
|---|---:|---:|---:|---:|---:|---:|
| `parc_full` vs `reserve_think_2048` | **+93.33 pp** | 57W / 1L | `[+85.0, +100.0]` | **$4.09 \times 10^{-16}$** | **−1,902.4** (28.7× less) | **−37.93 s** (27.2× faster) |
| `parc_full` vs `direct1024` | **+90.00 pp** | 55W / 1L | `[+80.0, +98.3]` | **$1.58 \times 10^{-15}$** | **−889.2** (14.0× less) | **−16.80 s** (12.6× faster) |
| `parc_full` vs `fds_repair` (incumbent) | **+53.33 pp** | 32W / 0L | `[+40.0, +65.0]` | **$4.66 \times 10^{-10}$** | **−30.2** | **−0.54 s** |
| `parc_full` vs `parc_raw` | **+30.00 pp** | 18W / 0L | `[+18.3, +41.7]` | **$7.63 \times 10^{-6}$** | +6.4 | +0.15 s |
| `parc_full` vs `parc_gbnf` | **+20.00 pp** | 12W / 0L | `[+10.0, +30.0]` | **$0.000488$** | +5.7 | +0.21 s |
| `parc_full` vs `parc_gbnf_cegar` | **+11.67 pp** | 8W / 1L | `[+3.3, +21.7]` | **$0.0391$** | **−7.0** | **−0.07 s** |
| `parc_gbnf_cegar` vs `parc_gbnf` | **+8.33 pp** | 5W / 0L | `[+1.7, +16.7]` | $0.0625$ | +12.7 | +0.27 s |
| `parc_gbnf` vs `parc_raw` | **+10.00 pp** | 8W / 2L | `[+0.0, +20.0]` | $0.109$ | +0.7 | **−0.06 s** |

---

## 3. Per-Family Breakdown (`s5_test`, 6 Diverse Families × 10)

| Family | `reserve_think_2048` | `direct1024` | `fds_repair` | `parc_raw` | `parc_gbnf` | `parc_gbnf_cegar` | **`parc_full`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `weighted_count` (linear finite-domain counting) | 0/10 | 0/10 | 8/10 | 4/10 | **10/10** | **10/10** | **10/10** |
| `modular_count` (modular + sum + inequality CSP) | 0/10 | 0/10 | 0/10 | 6/10 | 5/10 | 6/10 | **10/10** |
| `vendor_mincost` (multi-constraint integer min-cost) | 1/10 | 2/10 | 9/10 | 5/10 | 6/10 | **10/10** | **9/10** |
| `quad_opt` (nonlinear quadratic integer optimization) | 1/10 | 1/10 | **10/10** | **10/10** | **10/10** | **10/10** | **10/10** |
| `alldiff_assign` (global `ALLDIFF` permutation CSP) | 1/10 | 0/10 | 0/10 | 6/10 | 6/10 | 6/10 | **10/10** |
| `nt_modular` (CRT sums, prime counts, `modpow`/`modinv`, cycle-detected recurrences) | 0/10 | 2/10 | 0/10 | **10/10** | **10/10** | **10/10** | **10/10** |
| **Total (`n=60`)** | **3/60** | **5/60** | **27/60** | **41/60** | **47/60** | **52/60** | **59/60** |

---

## 4. Scientific Findings from Dev Piloting & Forensic Audit

### 4.1 Real GPU GBNF Discovery: "Syntax-Forced Semantic Drift" (`s5_dev` v1 vs v2)
Two critical real-GPU findings emerged exclusively during the 12-item `s5_dev` pilot (before `s5_test` was ever touched):
1. **GBNF Rule Identifier Constraint**: `llama-server.exe b13758` strictly enforces `[a-z0-9-]` (hyphens only, rejecting underscores in rule names such as `or_expr`). Fixing all rule names to hyphens immediately unlocked 52 tok/s GPU grammar-constrained decoding across all three grammars.
2. **Over-Strict Grammar Causes Semantic Drift**: In `runs/stage5_dev` (v1), `FINITE_CSP_GBNF` forbade two parser-valid idioms that Qwen3-4B naturally prefers: chained comparisons (`11<=a+b+c+d<=18`) and `==` equality. Blocking those benign tokens derailed generation into semantic omissions (`parc_gbnf` scored 6/12 vs `parc_raw` 7/12). Widening the GBNF to accept all parser-valid idioms (`==`, chained comparisons, optional comma whitespace, and 3-arg `pow`) eliminated derailment completely: `s5_dev_v2` jumped to **12/12 (100%)** for `parc_raw`, `parc_gbnf`, and `parc_gbnf_cegar`, and on held-out `s5_test`, `parc_gbnf` improved over `parc_raw` by **+10.0 pp** (47/60 vs 41/60, `weighted_count` 4/10 → 10/10) while actually reducing latency (1.30 s → 1.24 s).

### 4.2 Syntax Validity vs Semantic Correctness
GBNF guarantees **grammatical** conformance, not **semantic** or **scope** correctness:
- On `s5_test`, `parc_gbnf` produced 60/60 GBNF-conformant strings, yet 4/60 (`s5test-4-00/03/06/09`) started an aggregate early (`SUM a+b+c+dge17`) where GBNF blocked `>=` inside `SUM expr`, causing Qwen to concatenate `dge17` as a valid identifier token — caught immediately by our static scope checker (`undefined variable: dge17`, `syn=56/60`).
- Adding label-free Experience Memory (`parc_full`) eliminated all 4 scope errors (`alldiff_assign` 6/10 → 10/10) and all 4 `modular_count` semantic omissions (6/10 → 10/10), achieving **60/60 (100%) syntax & execution validity** and **59/60 (98.3%) semantic accuracy** while reducing mean output tokens from 75.6 to 68.6 (−7.0 tok).

### 4.3 CEGAR & UNSAT-Core Audit
- Across `s5_test`, CEGAR achieved **zero regressions (`-0`)** in every arm: **+5 / −0** recoveries in `parc_gbnf_cegar` (raising `vendor_mincost` from 6/10 → 10/10 and fixing a degenerate domain `VAR b 7 7` on `s5test-1-09`) and **+3 / −0** recoveries in `parc_full` (all missing batch-count constraints `a+b+c+d=N` flagged via unreferenced problem integers + concrete solver witnesses).
- **UNSAT-Core Honesty Note**: Minimal UNSAT-core extraction is verified in unit tests (`tests/test_stage5.py::test_unsat_core_extracts_exact_conflict`, reproducing the exact Study 4B-2 failure `s4bfin-2-2`). On `s5_test`, `parc_raw` triggered 1 UNSAT core, whereas `parc_gbnf_cegar` and `parc_full` triggered `0` UNSAT cores because GBNF + Experience Memory prevented contradictory constraints on pass 1. Thus, held-out CEGAR gains on `s5_test` came from **Degenerate-Domain Guards** and **Missing-Constraint / Witness Verification**.
- The sole `parc_full` failure across all 60 unseen items (`s5test-2-05`) wrote `=` instead of `>=` on the sample-threshold constraint (`2*a+4*b+6*c+8*d = 56`); CEGAR successfully added the missing `a+b+c+d=14`, leaving only the subtle equality-vs-inequality slip.

### 4.4 Conventional Solver Equivalence & Hardware Verification
- **Exhaustive vs Pruned Exactness**: All 50 finite-domain CSP models generated by `parc_full` on `s5_test` were cross-checked offline against exhaustive enumeration (`prune=False`): **50/50 exact answer agreement (0 mismatches)**, with interval-pruned branch-and-bound reducing node visits by **2.08× on average** (1,603.8 vs 2,372.3 visits; up to 9.7×) in **17.7 ms** mean CPU time.
- **Hardware Telemetry (`evidence/stage5/parc/test-analysis.json`)**:
  - `test-nt-gpu`: 398 calls, 79,550 output tokens, 52.12 tok/s median, peak VRAM **3,517 MiB**, peak temp 86 °C, log SHA-256 `5b8a59a4...`, token-by-token server log verified.
  - `test-th-gpu`: 60 calls, 118,261 output tokens, 50.28 tok/s median, peak VRAM **3,605 MiB**, peak temp 84 °C, log SHA-256 `1f08da21...`, token-by-token server log verified.

---

## 5. Limitations & Next Research Direction

PARC's 98.3% accuracy applies specifically to problems faithfully expressible in its closed finite-domain CSP, linear-RREF, or bounded number-theory IR. It is **not** a universal replacement for free-form competition math (geometry, continuous algebra, inequalities, AIME-style multi-step proofs), which we evaluate independently in Stage 4B-1 and combine in Stage 5B (**Unified PARC-Hybrid**).
