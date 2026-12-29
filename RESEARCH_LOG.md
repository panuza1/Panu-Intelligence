# Panu Intelligence Research Log

Chronological scientific record of hypotheses, experiments, ablations, negative results, and validated breakthroughs on local Qwen3-4B Q4_K_M (RTX 3050 Laptop 4 GB, 37/37 CUDA offload, llama.cpp b13758).

---

## Entry 0 — Baseline Audit (Codex Campaigns, 2026-12-29)
- **Verified**: All 31 unit tests pass; `panu.audit`, `panu.transfer replay`, and `panu.telemetry` match 2,699 physical calls (46,325 output tokens, peak 2,956 MiB).
- **Key prior evidence**:
  - Game of 24: Direct 3.0%, Adaptive 4.0% (+1.0 pp, null), Fixed Verification 5.3% (+2.67 pp over voting at equal compute), CPU exact 100%.
  - AIME 2026 (`/no_think`, 640 tok): 0/30.
  - GSM8K 200-item transfer: Number-only 13.5%, Equation RHS 30.0%, Equation exact calculator 55.5% (+25.5 pp, $p = 1.2 \times 10^{-14}$).
- **Research gaps identified in Codex's unfrozen `semantics/` draft**:
  1. `solver.py` RREF bug: integer-bound optimization (`minint`/`maxint`) crashed whenever intermediate variables depended on the free variable; no implicit multiplication (`2x`), strict inequalities (`<`, `>`), ratio cancellation, 1D rational/quadratic equations, or dangling-variable detection.
  2. `translator.py` diagnostics had 28.8% false-positive rate (32/111 correct old GSM8K items flagged due to literal `1`, ordinals `6th`, and percentages as decimals `0.2`), while missing 44% of semantic errors.
  3. `extract()` failed on multi-line/markdown `MODEL:` formatting.

---

## Entry 1 — Prior-GSM8K Development Experiments (Dev-A, Dev-B, Dev-C; strictly disjoint from held-out `data/semantic/`)

### 1A. Dev-A Initial Pilot (n = 24, `evidence/semantic/development.json`)
- **Hypothesis**: Upgraded exact solver + cleaned public diagnostics + dual-formulation same-paradigm check (`program` + `alt` + `judge`) improves over `old_calculator` (13/24 = 54.2%).
- **Result**:
  - `program` (1-call symbolic, 34.6 tok): **16/24 (66.7%)** (+12.5 pp)
  - `diag_adaptive` (1-step repair, 42.3 tok): **18/24 (75.0%)** (+20.8 pp)
  - Same-paradigm `alt` (80.5 tok): **18/24 (75.0%)** — **0 net gain** for 2× tokens because two draws of the same 1-line prompt made correlated semantic blind-spot errors. **Same-paradigm `alt` rejected.**

### 1B. Dev-A Hypothesis Comparison: H1 (Plan-then-Model) vs H2 (Execution-Trace Audit) (`runs/dev_experiments/h1_h2_deva.json`)
- **H2 (Fast 1-line `MODEL:` → Exact Symbolic Execution Trace Audit)**: Pass 1 reached **18/24 (75.0%)**, but Trace Audit yielded **0 net recoveries** (18/24 at 115.0 tok) due to 4B self-verification sycophancy ("confirmed" wrong traces). **H2 rejected.**
- **H1 (Structured Plan-then-Model, <=50-word semantic plan → `MODEL:` + anti-echo repair)**: Reached **19/24 (79.2%, +25.0 pp over `old_calc`)** at 112.0 tok, solving hard entity/comparison problems (`gsm-000969`, `gsm-000249`, `gsm-001252`) missed by every 1-line method. Two additional Pass-1-correct solutions failed only due to `+=` syntax and bare `expr; ?expr`.
- **Action**: Added safe sequential SSA desugaring for `+=`/`-=`/`*=`/`/=` in `semantics/solver.py` + `fact`/`gcd`/`lcm`.

### 1C. Blind Dev-B Validation (n = 40 unseen prior GSM8K, `runs/dev_experiments/h1_h3_devb.json`)
- **Hypothesis H3 (Dual-Paradigm Cross-Check + Exact-Trace Adjudication)**: Combining two *distinct cognitive paradigms* (Fast 1-line Direct vs Plan-then-Model) breaks correlated errors; exact-trace adjudication resolves disagreements.
- **Result**:
  - `old_calc`: 16/40 (40.0%)
  - `Direct1`: 24/40 (60.0%, 44.6 tok)
  - `H1+` (Plan-then-Model): 24/40 (60.0%, 99.2 tok)
  - **H3 (Dual-Paradigm + Adjudication)**: **27/40 (67.5%, +27.5 pp over `old_calc`, +7.5 pp over both single paradigms)** at 123.3 tok!
  - Agreement precision: **15/17 (88.2%)**; adjudication accuracy on recoverable disagreements: **4/4 (100%)** (`27/28 = 96.4%` of oracle union).

### 1D. Blind Dev-C Validation of Production Fast-First DP-NSV (n = 40 unseen prior GSM8K, `runs/dev_experiments/devc/development.json`)
- **Design**: Flipped order to **Fast-First DP-NSV** (`program` 96 cap → conditional `revision` → complementary `plan` → exact-trace `judge` on disagreements, hard cap 256 tok).
- **Result (monotonic ablation ladder)**:
  - `old_calc`: 22/40 (55.0%)
  - `program`: 26/40 (65.0%, 39.8 tok)
  - `take_revision` (unconditional): 25/40 (62.5%, 63.8 tok)
  - `diag_adaptive` (penalty-gated): 28/40 (70.0%, 63.8 tok)
  - **`adaptive` (DP-NSV)**: **30/40 (75.0%, +20.0 pp over `old_calc`, +5.0 pp over `diag_adaptive`)** at 152.0 tok.
- **Decision**: Validated across 80 blind prior-GSM8K items (47.5% → 65.0% → 71.25%). Frozen in `evidence/semantic/translate-freeze.json`.

---

## Entry 2 — Stage 1 Confirmatory Held-Out Study (`evidence/semantic/`, 204 items + 24 repeats)
- **Integrity**: Zero held-out items inspected prior to `translate-freeze.json`. All 2,244 decisions verified offline (`semantics.measure`) and all 1,268 physical calls / 108,264 output tokens matched server logs (`semantics.account`, peak 3,054 MiB, 84 °C).
- **Results**:
  - **GSM8K (n=120)**: `compact96` 15.8% | `rhs` 35.0% | `equation` 56.7% | `program` 61.7% | `diag_adaptive` 64.2% | `cascade` 65.0% | **`adaptive` (DP-NSV) 74.2%** | **`direct256` (concise CoT) 88.3%**.
    - Primary `adaptive − equation`: **+17.50 pp** (29W/8L, 95% CI `[+8.33, +26.67]`, $p = 0.000753$).
    - `adaptive − diag_adaptive`: **+10.00 pp** (13W/1L, $p = 0.00183$).
    - `adaptive − direct256`: **−14.17 pp** (5W/22L, $p = 0.00151$).
  - **Fresh 6-Family Constraint Suite (n=48, 144 private probes)**: `equation` 20.8% (12.5% robust) | `direct256` 68.8% | `program` 70.8% (62.5% robust) | `diag_adaptive` 72.9% (64.6% robust) | **`adaptive` (DP-NSV) 91.7% (44/48, 0 invalid, 70.8% robust)**.
    - `adaptive − direct256`: **+22.92 pp** (12W/1L, 95% CI `[+10.42, +35.42]`, $p = 0.00342$, 29 fewer output tokens!).
    - `fresh2` (`maxint` integer rides): `adaptive` **8/8 (100%)** vs `direct256` **1/8 (12.5%)**.
  - **MATH-500 L4–5 (n=36)**: `adaptive` 5.6% (29/36 invalid) vs `direct256` **27.8% (10/36)** — with **25/36 truncated at 256 tokens** and **10/10 (100%) accuracy on untruncated outputs!**
  - **Audit (n=24)**: `native256` 4.2% | `native1536` 62.5% (949.2 tok, 17.4s) | `adaptive` 54.2% (152.0 tok, 3.0s) | `direct256` **70.8%** (155.0 tok, 2.8s).
- **Scientific Takeaways → Stage 2 Research Agenda**:
  1. Pure DSL translation dominates multi-constraint/integer-bound algebra (`Fresh` 91.7% vs 68.8%), while natural-language CoT dominates linguistic parsing (`GSM8K` 88.3% vs 74.2%) and general contest math (`MATH-500` 27.8% vs 5.6%).
  2. Cross-modal consensus precision (`direct256 == adaptive`) is **96.6% (84/87)** on GSM8K and **100.0% (32/32)** on Fresh, with oracle unions of **92.5%** (GSM8K) and **93.8%** (Fresh).
  3. **Next Hypothesis (Stage 2A — Cross-Modal Neuro-Symbolic Verification, CM-NSV)**: Pair concise `/no_think` CoT with fast symbolic solver verification + targeted cross-modal adjudication ONLY on disagreements, tested against **compute-matched CoT Self-Consistency (`SC@3`)** on a brand-new unseen split (150 new GSM8K + 60 new Fresh items).
  4. **Next Hypothesis (Stage 2B — Contest-Math Neuro-Symbolic Execution & Budget Scaling)**: On brand-new unseen MATH-500 Level 4–5 items (n=60, disjoint from Stage 1's 36), break the 256-token truncation wall and test **Concise `/no_think` CoT (640 tok)** vs **Compute-Matched `SC@3`** vs **Native `/think` (1536 tok)** vs **Sandboxed Exact Python Program-of-Thought + Cross-Modal Verification (PoT-CM-NSV)**!

---

## Entry 3 — Stage 2 Pilots & Held-Out Studies (`evidence/stage2a/`, `evidence/stage2b/`)

### 3A. Pilot 2B v1 & v2 on Disjoint MATH-500 L4–5 Dev Split (`s2b_dev`, n = 20)
- **Pilot 2B v1** (`runs/stage2b_dev/`, 768-tok CoT + stdlib Python + `pot_verify`): `cot_direct` jumped to **70.0% (14/20)** (14/15 = 93.3% on untruncated outputs; 5/20 truncated at 768 tok); `pot1` solved **55.0% (11/20)** in 4.04 s; cross-modal consensus precision = **10/10 (100.0%)**. Diagnosed two bottlenecks: (1) Qwen naturally wrote `from sympy import ...` (blocked even though `sympy` is installed locally), and (2) `pot_verify` echoed buggy Python code and overrode 2/2 agreeing CoTs (`15/20 → 14/20`). **Rejected `pot_verify` override.**
- **Pilot 2B v2** (`runs/stage2b_dev_v2/`, 1,024-tok CoT + AST-whitelisted SymPy CAS + zero-judge cross-modal voting): `pot1` 45.0% → `pot_repair` 50.0% → `cot_direct` 70.0% → `cot_sc3` 80.0% (1,840 tok) → **`pot_cm_nsv` 85.0% (17/20; 10/10 = 100.0% MATH-4, 7/10 MATH-5)**, 0 losses against every arm, −461 tokens vs `cot_sc3`. Added `next`/`iter` to sandbox builtins; froze `evidence/stage2a/freeze.json` and `evidence/stage2b/freeze.json`.

### 3B. Held-Out Study 2A — CM-NSV vs Compute-Matched `SC@3` (`evidence/stage2a/`, n = 168: 120 unseen GSM8K + 48 unseen Fresh)
- **Hardware verified**: 1,070 calls, 91,351 output tokens, 1,719.5 s, peak 3,044 MiB, 82 °C.
- **Fresh (n=48, 144 private probes)**: `direct256` 72.9% | `sc3` 75.0% (485.5 tok) | **`dp_nsv` 93.8% (45/48, 141.7 tok, +18.75 pp vs `sc3`, $p = 0.0225$, 3.4× fewer tokens!)** | `cm_nsv_no_judge` 85.4% | **`cm_nsv` 93.8% (45/48, 79.2% 4-vector robust)**.
- **GSM8K (n=120)**: `direct256` 87.5% | `sc3` 88.3% (349.4 tok) | **`cm_nsv_no_judge` 87.5% (261.4 tok)** | `cm_nsv` 75.8% (**−11.67 pp vs `cm_nsv_no_judge`, 1W/15L, $p = 0.000519$** — `cm_judge` forced DSL regeneration and overrode 2/2 agreeing CoTs).
- **Combined (n=168)**: **`cm_nsv_no_judge` 86.9% (146/168)** — highest overall accuracy, beating `direct256` (83.3%) and `sc3` (84.5%) with **−28.2% fewer tokens than `sc3`**. Cross-modal consensus precision replicated at **95.8% (68/71)** GSM8K and **100.0% (28/28)** Fresh; `cross_modal_vote` precision **100.0% (18/18)**.

### 3C. Held-Out Study 2B — Contest-Math SymPy-PoT + CoT-1024 (`evidence/stage2b/`, n = 80 unseen MATH-500 L4–5 + 20-item `native1536` audit)
- **Hardware verified**: 372 calls (352 main + 20 native), 199,930 output tokens, 3,734.9 s, peak 3,044 MiB, 82 °C.
- **ALL L4–5 (n=80)**: `pot1` 30.0% (132 tok, 2.51 s) | **`pot_repair` 38.8% (+8.75 pp, 7W/0L, $p = 0.0156$; +15.0 pp on L4, 6W/0L, $p = 0.0312$)** | `cot_direct` 63.7% (85.0% L4, 42.5% L5) | `cot_sc3` 66.2% (92.5% L4, 40.0% L5, 1,943 tok) | **`pot_cm_nsv` 68.8% (55/80; 87.5% L4, 50.0% L5 [+10.0 pp vs `cot_sc3`], only 5 invalid, 1,669 tok [−14.1% vs `cot_sc3`])**.
- **Consensus precision**: `consensus_1` (`cot1 == pot_repair`) = **21/21 (100.0%)**; across all 4 held-out suites in Stage 1 & 2, aggregate cross-modal consensus precision = **224/230 (97.4%)** (86/86 = **100.0%** on Fresh + MATH-500 L4–5).
- **20-item Native `/think` Audit (`s2b_audit`)**: `native1536` collapsed to **10.0% (2/20, 18/20 truncated, 1,500 tok, 27.8 s)** vs **`pot_cm_nsv` 70.0% (14/20, +60.0 pp, 12W/0L, $p = 0.000488$)**, `cot_direct` **65.0% (+55.0 pp, $p = 0.000977$, 2.3× faster)**, and `pot_repair` **45.0% (+35.0 pp, $p = 0.0391$, 9.7× faster)**.
- Full synthesis written in `docs/STAGE2_REPORT.md`. All 38 unit tests and all 4 frozen campaign audits verified with 0 discrepancies.

## Stage 3 audit and cache experiment

- Replayed Stage 1 and Stage 2A/B. Stage 1 yielded 2,244 decisions and 1,268 calls. Stage 2A reproduced 68/71 GSM and 28/28 fresh first-pass agreements. Stage 2B reproduced 21/21 first-pass agreements, 63/80 oracle union and the 2/20 native audit result. All 38 inherited tests passed.
- Corrected the continuation planning arithmetic. Excluding 440 prior GSM8K IDs from 1,319 leaves 879 before duplicate checks. The earlier 559 count was incorrect. The Stage 2 max caps differ by arm. Historical agreement precision is conditional on selection and the reports describe different samples. Stage 3 reuses the historical decisions as development data.
- Static sandbox review found that a module allowlist and subprocess timeout leave host permissions and resource access in place. Stage 3 executes only a small arithmetic language through bounded operations. The historical executor was used for replay of its existing archived scripts. No historical source changed.
- Ran the same long-prompt cache preflight with 4,096 context and 37/37 offload. Device peaks were 3,471 MiB f16, 3,223 MiB q8_0 and 3,079 MiB q4_0. Retained q8_0 for Stage 3. Began a paired native audit at 1,024 and 3,072 tokens on six locked hard items.

- Completed the 4,096-context q8_0 native audit with 12 calls on six hard items. At 1,024 output tokens Qwen solved 0/6, all truncated. At 3,072 it solved 2/6, four truncated and mean latency reached 51.7 seconds. Paired exact p = .50. Peak VRAM was 3,224 MiB. The next hypothesis forces the reasoning close after 768 tokens within the same 1,024 total cap.
- Leave-group-out confidence diagnosis on 168 archived development items showed 151 correct and four escalations at 0.85, 144 correct and 99 escalations at 0.88, and 144 correct and 168 escalations at 0.94. Retained the frozen comparison thresholds for new tasks.

- Completed the four-item interactive pilot on the archived Stage 2 development split. Direct, real tools and withheld tools each solved 3/4. Mean completion was 463.8, 384.0 and 417.8 tokens respectively. Replayed the five interactive steps. Two were unsupported. Froze the 32-item contest study before held-out runs.
- Added a separate bounded extension for arithmetic in one quadratic field and Fibonacci modulo an integer. It rescored both unsupported pilot commands successfully and passed 1,432 checks against independent recurrence or algebraic identities. It has no model-accuracy claim and is outside the frozen contest arm.
- Clean-checkout replay regenerated all dataset digests, verified the native decisions against compressed logs, and reproduced cache telemetry. Started the held-out router benchmark on 72 problems.

- Completed Stage 3 routing and correction on 48 unseen GSM8K questions and 24 fresh constraint instances. All 411 physical draws reconciled with the server logs. Direct256 reached 55/72, long direct 57/72, SC@3 56/72, static 60/72 and adaptive 60/72. The primary gain was 6.94 pp (95% CI 0.0–13.89, paired exact p=.125). Static used 123.4 generated tokens per item versus 182.7 for the 0.88 gate. Focused retranslation gained three and lost three. The online router replay matched 288 decisions and the exact charged calls.
- Plateau follow-up restored already-computed symbolic representations on agreed answers. Fresh reusable expressions rose from 15 to 17 of 24 for the adaptive path with the same answers and model calls. The always-both result rose from 4 to 17. The arithmetic extension is queued for an end-to-end two-item development check after contest evaluation.

- Before contest inference, fixed a roots parser edge case for a decimal numerator followed by division. A closed test now checks `roots(1.25/2,0,-5/8)`. Kept the initial source digest in contest-freeze-before-validation.json and recalculated the contest freeze. The original five pilot results and command fingerprints are unchanged.

- Thinking-reserve comparison completed at a matched 1,024-token maximum. With forced end after 768 internal tokens, two of six answers parsed, four truncated, one was correct, and mean latency was 18.8 seconds. Unrestricted native at the same cap returned zero valid finals. Exact paired p = 1.0. The server log confirms the reasoning budget activation and forced end. The 32-item contest test is now running.

- Retrieved all four published MathArena GPT-5.2 (high) traces for each of the twelve selected AIME 2025 problems. Independently extracted the last boxed numeric answer and matched all 48 labels and all 48 publisher parses. Preserved URLs and raw-file hashes without republishing solution text. Published frontier effort and local token caps differ.

- Completed the frozen 32-item contest study. Direct 13/32, interactive 11/32, unavailable-tool 12/32. At equal 1,024-token ceilings, interactive averaged 649.5 output tokens and 12.74 s versus direct at 737.2 and 14.12 s. Paired accuracy delta −6.25 pp, 95% CI [−18.75,+6.25], exact p=.625. Both tool-prompt arms scored 2/12 on AIME against 1/12 direct. Ten of 25 interactive commands failed. The final replay confirmed 900 primary decisions across all study phases.
- Re-ran only the changed branches on two old calculator pilot items. Exact radical arithmetic and modular Fibonacci moved the result from 1/2 to 2/2 with three reused requests and two new ones (135 generated tokens). Native versus direct at a shared 3,072-token limit is the final follow-up. Four naturally ended direct draws are eligible for reuse.

- Finished the matched 3,072-token audit with two new direct requests and four replayed natural stops. Direct solved 3/6 at 18.9 s/item, native 2/6 at 51.7 s/item, exact p=1.0. Both longer direct AIME attempts parsed and remained wrong.
- Ran 8,192-context preflights with the same 7,609-token prompt. All 37 layers on CUDA. q8_0 held at 3,540 MiB and q4_0 at 3,252 MiB, both returned 893. Verified all 568 physical draws, 122,567 generated tokens and 12 sessions across Stage 3. Ran a clean-checkout replay and 43 tests. The GPU and sampler have exited.

## Stage 4 long context, decomposition and exact search

- Started from cd33c36 and replayed 900 Stage 3 decisions and all 568 physical calls. Built separate Stage 4 data: four MATH development problems, 20 unseen contest test problems (12 MATH L4/5 and eight AIME), six preselected audit items and two large public scheduling instances.
- The first stress input tokenized to 8,265 before generation and was rejected. Kept its config and initial freeze. Reduced the number of scheduling shifts, rebuilt the stress inputs and froze their digests. The revised 6,972- and 6,957-token prompts completed at 8,192 context with 37/37 CUDA offload and 3,543 MiB peak. Both direct Qwen answers were wrong and untruncated. Independent CPU paths certified the correct fees 321 and 273.
- Built recursive executable decomposition with numerical prerequisites, a typed arithmetic join, memoization, depth and token limits, backtracking, and a direct fallback. Froze the development tournament and matched-budget contrasts. Native audit is underway.
- Resource-constrained CPU search on 72 new planning graphs at 128 node visits reached 30/72 with fee order, 56/72 with an order selected on 24 development graphs (29W/3L, McNemar p=2.56e-6), and 65/72 with dual lower bounds (9W/0L, p=.003906). At 512 visits the dual version certified all 72. Median elapsed time at 128 visits was 228 us learned, 380 us dual and 509 us exact dense reference. This is a classical control and a strategy transfer result, independent of Qwen accuracy.

- Re-scored all four MathArena GPT-5.2 trials on each current AIME item, 32/32 correct across eight questions. Frozen model comparisons exclude all frontier trace material from prompts.
- Added a finite-domain compiler and separate held-out constrained-search study. The DSL exposes domains, integer constraints and aggregates. Prefix interval pruning preserves exact solutions. Compare with single-pass Qwen at the same 512-token cap.

- Replayed the original resource search after converting it to a resumable state. On 72 additional fresh planning graphs, the fixed and round-robin policies both solved 58/72 and certified 49/72 using exactly 6,761 total visits. Prioritizing small unresolved frontiers solved and certified 61/72 at the same actual node count (exact p=.549 for the accuracy change). The method shifted work toward certification and left some harder items with less compute.

- Reconciled ten native draws at 8,192 context. At 2,048 output tokens, one of six answers was correct and five truncated. Four preselected items got 6,144 tokens, recovering one correct answer with three continued truncations. The larger cap averaged 129 seconds on those four and peak sampled VRAM was 3,533 MiB. The paired difference has exact p=1.0.


---

## Entry 4 — Stage 4B: Budgeted Native Thinking & `FDS-Repair` (`evidence/stage4b/`)

- **Study 4B-2 (`evidence/stage4b/finite/`, n=24 unseen across 4 combinatorial families, 8,192 ctx `q8_0`)**:
  - `direct2048` 1/24 (4.2%, 1,410 tok, 27.4 s) | `reserve_think_2048` 2/24 (8.3%, 1,957 tok, 38.6 s) | `finite_1shot` 16/24 (66.7%, 73.5 tok, 1.48 s) | **`fds_repair` 17/24 (70.8%, 98.8 tok, 1.99 s)** — +66.67 pp vs `direct2048` ($p = 3.05 \times 10^{-5}$, 13.8× faster), +62.50 pp vs `reserve_think_2048` ($p = 0.000275$, 19.4× faster). All 7 failures diagnosed (5/7 `mod` vs `%`, 1/7 `expr; MIN`, 1/7 contradictory constraints) → direct catalyst for Stage 5 PARC.
- **Study 4B-1 (`evidence/stage4b/contest/`, n=29 brand-new contest items: 9 AIME 2025 + 6 MATH-5 + 2 MATH-4 + 12 MATH-3)**:
  - **Runtime discovery**: `llama-server.exe b13758` ignores JSON `reasoning_budget` and enforces budgets exclusively via startup CLI flags `--reasoning-budget` and `--reasoning-budget-message`.
  - **Dev rejection (`runs/stage4b_pilot2/`, n=12)**: Rejected `cct4096` (5/12, 3,874 tok), `sd_sc3` (5/12, 5,993 tok), `reserve4096` (3/12, 3,914 tok), and `4096` checkpoint arms (6/12, 3,663–3,790 tok, 6/12 len stops) early; promoted clean 2×2 matched-seed factorial at `--think-budget 1536` (cap 2,048).
  - **Held-out results**: `native2048` **9/29 (31.0%)** | `sc3_2048` **14/29 (48.3%)** | `mem_reserve2048` **15/29 (51.7%)** | `mem_only_2048` **17/29 (58.6%)** | `ckpt_only_2048` **17/29 (58.6%, len stops 7/29)** | `reserve2048` **18/29 (62.1%, 1,870 tok)** | `direct2048` **18/29 (62.1%, 856 tok, 16.7 s)**.
  - **Key findings**: (1) Server-enforced `--reasoning-budget 1536` is statistically validated (**+31.03 pp**, 9W/0L, $p = 0.00391$); (2) budgeted thinking only ties `/no_think` `direct2048` at 2.2× token cost; (3) generic prose Experience Memory degrades open-ended competition thinking (−3.45 to −10.34 pp); (4) all 7 pure-neural arms scored **0/9** on untouched AIME 2025 vs verified **GPT-5.2 (high) 36/36 (100%)**. Report: `docs/STAGE4B_REPORT.md`.

---

## Entry 5 — Stage 5A: Panu Adaptive Reasoning Compiler (`PARC`, `evidence/stage5/parc/`)

- **Dev Pilot Discovery (`runs/stage5_dev` vs `runs/stage5_dev_v2`, n=12)**:
  - `llama-server.exe b13758` requires hyphenated GBNF rule identifiers (`[a-z0-9-]`, rejecting underscores).
  - Over-strict GBNF blocking parser-valid idioms (`==`, chained `a<=x<=b`, 3-arg `pow`) caused **syntax-forced semantic drift** (6/12 vs 7/12 raw). Widening GBNF to accept all parser-valid idioms jumped `s5_dev_v2` to **12/12 (100%)**.
- **Held-Out Confirmatory Campaign (`s5_test`, n=60 unseen across 6 families × 10, 420 decisions, frozen in `test-freeze.json`)**:
  - `reserve_think_2048` **3/60 (5.0%, 1,971 tok, 39.38 s)** | `direct1024` **5/60 (8.3%, 958 tok, 18.25 s)** | `fds_repair` **27/60 (45.0%, 98.8 tok, 1.98 s)** | `parc_raw` **41/60 (68.3%, 62.2 tok, 1.30 s)** | `parc_gbnf` **47/60 (78.3%, 62.9 tok, 1.24 s)** | `parc_gbnf_cegar` **52/60 (86.7%, +5/−0, 75.6 tok, 1.51 s)** | **`parc_full` 59/60 (98.3%, +3/−0, 68.6 tok, 1.45 s, 17.7 ms CPU)**.
  - Paired contrasts: `parc_full - reserve_think_2048` **+93.33 pp** ($p = 4.09 \times 10^{-16}$, 28.7× fewer tokens, 27.2× faster); `parc_full - direct1024` **+90.00 pp** ($p = 1.58 \times 10^{-15}$); `parc_full - fds_repair` **+53.33 pp** ($p = 4.66 \times 10^{-10}$); `parc_full - parc_gbnf_cegar` (formal Experience Memory) **+11.67 pp** ($p = 0.0391$, −7.0 tok). 50/50 exhaustive vs interval-pruned equivalence (2.08× mean node reduction). Report: `docs/STAGE5_PARC_REPORT.md`.

---

## Entry 6 — Stage 5B–5D: `PARC-Hybrid`, Zero-Shot OOD + HiGHS MILP, and AIME `BT-CAS`

- **Stage 5B `PARC-Hybrid` (`evidence/stage5b/`, zero-regex `Compile-or-Defer GBNF` + CEGAR Semantic Gate)**:
  - Dev pilot `s5b_dev_v2` (n=8): `parc_hybrid_fast` **8/8 (100%)** vs 4/8 each for `direct2048`, `parc_only`, `ckpt_think_2048`.
  - Frozen `s5b_test` (n=32: 16 untouched MATH-500 L3–L5 + 16 paraphrased exact): **`parc_hybrid_fast` 24/32 (75.0%, 386.4 tok, 7.76 s)** vs `direct2048` 14/32 (**+31.25 pp**, $p = 0.0213$, 2.6× faster), `ckpt_think_2048` 13/32 (**+34.38 pp**, $p = 0.0266$, 4.7× faster), `parc_only` 18/32 (+18.75 pp); **16/16 (100%)** zero-regex paraphrased exact accuracy.
  - Semantic-gate guards (`stage5/hybrid_gates.py`: `literal_fidelity` + `zero_output_count`): 8/8 on `s5b_dev_v2`; **27/32 (84.4%)** clearly labeled post-hoc ablation on frozen `s5b_test` (3/3 false-accepts caught, 0 routing losses); **13/16 (81.2%)** prospective fresh held-out check (`s5b_fresh`, 8/8 exact + 5/8 freeform, 308.6 tok / 6.64 s, 0 regressions).
- **Stage 5C Zero-Shot OOD & HiGHS MILP (`evidence/stage5c/ood/`, n=30 unseen across 3 unseen families)**:
  - Strictly frozen PARC (zero OOD examples/memory cards, `UNIFIED_PARC_GBNF` only): `direct1024` **3/30 (10.0%)** → `parc_raw_ood` **22/30 (73.3%)** → `parc_gbnf_ood` **25/30 (83.3%, 3W/0L)** → **`parc_cegar_ood` 26/30 (86.7%, 8/10 graph coloring, 10/10 precedence job scheduling, 8/10 totient/divisor/Fibonacci NT; +76.67 pp vs `direct1024`, $p = 1.55 \times 10^{-6}$, 5.7× faster)**.
  - Failure split (4/30, preserved frozen): 2/4 DSL/GBNF naming (`sigma` vs `sumdiv`), 2/4 zero-shot semantic compilation slips (`s5cood-0-05/07`).
  - HiGHS MILP (`scipy.optimize.milp`) cross-benchmark: **19/19 (100% exact match)** across `s5_test` `vendor_mincost` (9) + `s5c_ood` `job_scheduling` (10) (`PARC = 6.23 ms` vs `HiGHS = 3.40 ms`).
- **Stage 5D AIME 2025 `BT-CAS` (`evidence/stage5d/bt_cas/`, n=9 untouched AIME 2025)**:
  - Dev pilot (`dev_hard` AIME n=6): `pot2048` solved `aime25-05` (`279`); `bt_cas_1pass` solved `aime25-16` (`468`).
  - Held-out `contest` AIME (`n=9`, AIME `[0, 999]` invariant, 4 s timeout, 0 `%1000` hacks): `pot2048` **0/9** (1,029 tok, 22.9 s), `bt_cas_1pass` **0/9** (1,941 tok, 40.3 s), `bt_cas_repair` **0/9** (3,498 tok, 73.7 s, 11 len stops) — **rejected** due to Olympiad derivation truncation and unconstrained Python/SymPy API/timeout failures. Report: `docs/STAGE5_HYBRID_OOD_REPORT.md`.
