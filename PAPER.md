# Grammar-Constrained Neuro-Symbolic Compilation vs. Budgeted Thinking on Consumer 4 GB Edge Hardware

**Panu Intelligence Technical Paper (v1.0 — Stage 6 Audited at Commit `09ded93`)**

---

## Abstract

Closing the reasoning gap between compact local language models and frontier cloud systems without weight updates requires identifying *which* inference-time mechanisms genuinely improve accuracy per unit compute on edge hardware. We present a controlled, hardware-verified empirical investigation of a frozen 4-billion-parameter model (**Qwen3-4B Q4_K_M**) running exclusively on a consumer **4 GB VRAM RTX 3050 Laptop GPU** (`37/37` CUDA layers, `8,192` context with `q8_0` KV cache, `llama.cpp b13758`, zero external APIs) across **1,153 local GPU calls** and **806,989 generated tokens** spanning six cryptographically frozen held-out campaigns (Stages 4B and 5A–5D) and an independent adversarial audit (Stage 6).

Our central finding is a sharp mechanistic dichotomy:

1. **Where Neural Scaling Plateaus or Fails**: Server-enforced reasoning budgets (`--reasoning-budget 1536`) rescue native thinking by **+31.03 pp** over unrestricted thinking (`18/29 = 62.1%` vs. `9/29 = 31.0%`, $p = 0.00391$) on untouched competition math, yet only **tie** single-pass `/no_think` `direct2048` (`18/29 = 62.1%`) at **2.18×** the token cost (`1,870` vs. `856` tokens). Generic prose Experience Memory degrades competition thinking (`−3.45` to `−10.34 pp`). On 9 untouched AIME 2025 problems where verified **GPT-5.2 (high)** scores **36/36 (100%)**, all 7 pure-neural arms and all 3 unconstrained Python/SymPy synthesis arms (`BT-CAS`) score **0/9 (0.0%)**.
2. **Where Narrow Grammar-Constrained Neuro-Symbolic Compilation Excels**: Coupling frozen Qwen3-4B to a **100% closed-AST, multi-backend mathematical IR** via real GPU **GBNF grammar-constrained decoding**, deterministic **CEGAR verification**, and **`Compile-or-Defer` hybrid routing** (**PARC** and **PARC-Hybrid**) delivers large, statistically significant accuracy and efficiency breakthroughs:
   - **Zero-Shot Out-of-Distribution Generalization (Stage 5C, VERIFIED)**: Strictly frozen PARC (zero OOD examples, zero memory cards, `UNIFIED_PARC_GBNF` only) solves **26/30 (86.7%)** across three completely unseen families (`graph_coloring` 8/10, `job_scheduling` 10/10, `nt_div_totient` 8/10) versus `direct1024` **3/30 (10.0%)** (**+76.67 pp**, $p = 1.55 \times 10^{-6}$, `6.17×` fewer tokens, `5.67×` faster).
   - **In-Distribution Specialized Compilation (Stage 5A, PARTIALLY VERIFIED with regex caveat)**: Across 60 unseen problems in 6 families, PARC achieves **59/60 (98.3%)** at `68.6` tokens / `1.45 s` versus `reserve_think_2048` **3/60 (5.0%)** (**+93.33 pp**, $p = 4.09 \times 10^{-16}$, `28.73×` fewer tokens, `27.21×` faster) and incumbent `fds_repair` **27/60 (45.0%)** (**+53.33 pp**, $p = 4.66 \times 10^{-10}$), with every component contributing monotonically.
   - **Zero-Regex Heterogeneous Hybrid Routing (Stage 5B, PARTIALLY VERIFIED with post-hoc guard caveat)**: On 32 mixed problems (16 untouched MATH-500 L3–L5 + 16 paraphrased exact CSP/NT), `parc_hybrid_fast` achieves **24/32 (75.0%)** in `7.76 s` (`+31.25 pp` vs. `direct2048`, $p = 0.0213$, `2.61×` faster; `+34.38 pp` vs. `ckpt_think_2048`, $p = 0.0266$, `4.73×` faster), with **16/16 (100%)** on paraphrased exact tasks. Adding two generalizable semantic-gate guards lifts frozen `s5b_test` post-hoc to **27/32 (84.4%)** (`0` regressions) and replicates prospectively at **13/16 (81.2%)** on brand-new `s5b_fresh`.
   - **Industrial Solver Equivalence (VERIFIED)**: Across all 20 linear integer optimization models (`s5_test` `vendor_mincost` + `s5c_ood` `job_scheduling`), PARC's interval-pruned branch-and-bound matches SciPy's C++ **HiGHS MILP** solver on **20/20 (100%)** instances (`19/20` matching gold; `s5test-2-05` documented in Section 9).

---

## 1. Introduction & Research Motivation

Inference-time compute scaling has emerged as a primary lever for reasoning performance, yet most reported gains rely on either massive frontier models or tens of thousands of unconstrained chain-of-thought tokens. On a constrained **4 GB VRAM edge GPU**, unconstrained native thinking routinely exhausts context or generation caps before producing a final answer, while multi-sample voting (`SC@k`) and multi-turn self-reflection amplify latency without fixing systematic symbolic blind spots.

Earlier stages of Panu Intelligence (Stages 1–4) established that: (i) exact symbolic execution significantly outperforms neural arithmetic on algebraic word and constraint problems (`DP-NSV`, `CM-NSV`), (ii) recursive decomposition and multi-call voting degrade small-model contest performance at fixed caps, and (iii) `8,192`-token context with `q8_0` KV quantization fits cleanly in 4 GB VRAM with full `37/37` CUDA layer offloading.

Stages 4B and 5 address four concrete scientific questions:
1. **Budgeted Native Thinking (Stage 4B-1)**: Does real server-enforced `--reasoning-budget`, paired with concise visible checkpointing and label-free Experience Memory, outperform single-pass `/no_think` on untouched competition math?
2. **Grammar-Constrained Semantic Compilation (Stages 4B-2 & 5A)**: Can real GPU GBNF decoding, a unified closed-AST multi-backend IR, CEGAR semantic repair, and compiler Experience Memory push a frozen 4B model near ceiling on exact combinatorial and number-theory tasks?
3. **Heterogeneous Hybrid Intelligence & Zero-Shot OOD Generalization (Stages 5B & 5C)**: Do these gains survive when domain-specific grammar regexes are removed, problem wording is paraphrased, free-form competition math is mixed in, or entirely unseen problem families are introduced zero-shot?
4. **Olympiad Frontier Boundary (Stage 5D)**: Can pairing `--reasoning-budget 1536` with an AST-whitelisted Python/SymPy sandbox (`BT-CAS`) break the `0/9` AIME 2025 wall?

---

## 2. Experimental Protocol & Hardware Environment

All experiments share identical, pinned local hardware and cryptographic audit controls:
- **Hardware**: Windows 11, NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM), 32 GB system RAM, `nvidia-smi` telemetry sampled every 500 ms (`gpu.csv`).
- **Model & Runtime**: `Qwen3-4B-Q4_K_M.gguf` (SHA-256 `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`), `llama.cpp` build `b13758` (`df263f8d2`), `-c 8192 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np 1 -b 256 -ub 128 -t 8 -tb 8 --fit off --jinja --offline --no-webui --no-context-shift -lv 4`, bound strictly to `127.0.0.1`.
- **Leakage & Freeze Protocol**: Every held-out evaluation freezes SHA-256 hashes of all code and dataset files in `freeze.json` prior to inference. Development pilots run strictly on disjoint `dev` splits. Every completed GPU session is verified token-by-token (`eval time =` lines in `server.log.gz` matched against every client JSONL row) and telemetry-checked against `gpu.csv`.
- **Statistical Reporting**: All paired accuracy comparisons report exact two-sided McNemar $p$-values, win/loss counts (`W/L`), 10,000-resample paired bootstrap 95% confidence intervals, actual mean output tokens, GPU wall latency, and CPU solver time.

---

## 3. Stage 4B: Budgeted Native Thinking & Combinatorial Repair (`FDS-Repair`)

### 3.1 Study 4B-2: Combinatorial Semantic Repair (`evidence/stage4b/finite/`, `n=24`)
Across 24 brand-new unseen problems in 4 families (`finite0` linear count, `finite1` modular count, `finite2` vendor min-cost, `finite3` nonlinear quadratic allocation), `fds_repair` (512 cap, Degenerate-Domain Guard + 1-step repair) achieved **17/24 (70.8%)** in `98.8` tokens (`1.99 s`) versus `direct2048` **1/24 (4.2%)** (`+66.67 pp`, 16W/0L, $p = 3.05 \times 10^{-5}$, `13.77×` faster) and `reserve_think_2048` **2/24 (8.3%)** (`+62.50 pp`, 16W/1L, $p = 0.000275$, `19.38×` faster), with `0` mismatches between exhaustive and pruned search. Diagnosing all 7 remaining failures (5/7 wrote `mod` instead of `%`, 1/7 wrote `expr; MIN`, 1/7 wrote contradictory constraints) directly motivated Stage 5 PARC.

### 3.2 Study 4B-1: Budgeted Thinking 2×2 Factorial (`evidence/stage4b/contest/`, `n=29`)
During dev piloting (`runs/stage4b_pilot2/`, `n=12` archived hard failures), we discovered that `llama-server.exe b13758` ignores per-request JSON `reasoning_budget` and enforces budgets exclusively via CLI flags `--reasoning-budget` and `--reasoning-budget-message`. We rejected zero-lift multi-call search arms early on dev (`cct4096`: 5/12 at 3,874 tok; `sd_sc3`: 5/12 at 5,993 tok; `4096`-cap arms: 3–6/12 with 6–9/12 truncations) and froze a matched-seed **2×2 factorial** (`{NoCkpt, Ckpt} × {NoMem, Mem}`) at `--reasoning-budget 1536` (cap `2,048`) on **29 brand-new untouched contest items** (9 AIME 2025, 6 MATH-5, 2 MATH-4, 12 MATH-3):

| Arm (Matched 2,048 Cap) | Total (`n=29`) | AIME (`n=9`) | MATH-5 (`n=6`) | MATH-4 (`n=2`) | MATH-3 (`n=12`) | Len Stops | Mean Tok | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `native2048` (unrestricted `/think`) | 9/29 (31.0%) | 0/9 | 1/6 | 0/2 | 8/12 | 20/29 | 1,925.4 | 37.74 s |
| `sc3_2048` (`3×682` `/no_think`) | 14/29 (48.3%) | 0/9 | 3/6 | 2/2 | 9/12 | 38 | 1,508.1 | 28.63 s |
| `mem_reserve2048` (`--budget 1536` + Ckpt + Mem) | 15/29 (51.7%) | 0/9 | 2/6 | 1/2 | **12/12** | 10/29 | 1,791.3 | 36.00 s |
| `mem_only_2048` (`--budget 1536` + Mem) | 17/29 (58.6%) | 0/9 | 3/6 | **2/2** | **12/12** | 10/29 | 1,861.7 | 37.12 s |
| `ckpt_only_2048` (`--budget 1536` + `<250w` Ckpt) | 17/29 (58.6%) | 0/9 | **5/6** | 1/2 | 11/12 | **7/29** | 1,776.2 | 35.41 s |
| `reserve2048` (`--budget 1536`, generic prompt) | **18/29 (62.1%)** | 0/9 | 4/6 | **2/2** | **12/12** | 10/29 | 1,869.9 | 37.20 s |
| **`direct2048`** (`/no_think`, cap 2048) | **18/29 (62.1%)** | 0/9 | **5/6** | **2/2** | 11/12 | **4/29** | **856.2** | **16.65 s** |
| **Verified GPT-5.2 (high)** (`aime-rescore.json`) | — | **36/36 (100%)** | — | — | — | — | — | — |

**Key Takeaways**:
1. **Validated positive**: Real `--reasoning-budget 1536` rescues native thinking by **+31.03 pp** (`reserve2048` vs. `native2048`, 9W/0L, $p = 0.00391$) and `ckpt_only_2048` cuts length stops from `20/29` to `7/29` (`+27.59 pp`, $p = 0.00781$).
2. **Negative finding — Thinking Token Tax**: `reserve2048` merely tied single-pass `/no_think` `direct2048` (`18/29` = `18/29`) while consuming **2.18× more tokens** (`1,869.9` vs. `856.2`) and **2.23× more latency** (`37.20 s` vs. `16.65 s`).
3. **Negative finding — Prose Experience Memory Degradation**: Injecting generic strategy paragraphs reduced accuracy in both factorial branches (`mem_only_2048 − reserve2048 = −3.45 pp`; `mem_reserve2048 − ckpt_only_2048 = −6.90 pp`; `mem_reserve2048 − reserve2048 = −10.34 pp`).
4. **Negative finding — AIME Frontier Wall**: Every pure-neural arm scored **0/9** on the 9 untouched AIME 2025 problems (`6/9` truncated even with budgeting; `3/9` failed exact discrete counting over $2^{12}$–$10^4$ states) versus **36/36 (100%)** by verified MathArena GPT-5.2 (high).

---

## 4. Stage 5A: Panu Adaptive Reasoning Compiler (`PARC`)

### 4.1 Architecture (`stage5/ir.py`, `stage5/grammar.py`, `stage5/parc.py`)
PARC compiles natural-language math problems into a single-line, **100% closed-AST** intermediate representation (`MODEL: ...`) executed without `exec()`/`eval()` across three automatic backends:
1. **`finite_csp`**: Interval-pruned branch-and-bound finite-domain CSP solver supporting arbitrary integer polynomials (`^0..4`), `%`, global `ALLDIFF`, witness extraction, and deletion-filtered minimal UNSAT core extraction.
2. **`linear_rref`**: Exact rational Gaussian elimination (RREF) and 1D algebraic solver.
3. **`nt_loop`**: Bounded exact number-theory evaluator supporting `sum_i`, `count_i`, `prod_i`, `min_i`, `max_i`, `modpow`/`pow`, `modinv`, `crt`, `isprime`, `numdiv`, `sumdiv`, `totient`, `fibmod`, `comb`, `gcd`, `lcm`, and cycle-detected `recmod2` ($N \le 10^{18}$).

**Dev-Pilot GBNF Discovery ("Syntax-Forced Semantic Drift")**: On the 12-item `s5_dev` pilot (before `s5_test` was ever touched), we found (i) `llama-server.exe b13758` requires hyphenated GBNF rule identifiers (`[a-z0-9-]`, rejecting underscores), and (ii) overly restrictive GBNF grammars blocking parser-valid idioms (`==`, chained `a<=x<=b`, 3-arg `pow`) derailed token probabilities into semantic omissions (`parc_gbnf` 6/12 vs. `parc_raw` 7/12). Widening GBNF to accept all parser-valid idioms lifted `s5_dev_v2` to **12/12 (100%)**.

### 4.2 Held-Out Confirmatory Results (`evidence/stage5/parc/`, `n=60` In-Distribution Specialized Grammar)
Frozen in `test-freeze.json` across 6 disjoint families × 10 (`weighted_count`, `modular_count`, `vendor_mincost`, `quad_opt`, `alldiff_assign`, `nt_modular`) under common random numbers:

| Arm (Frozen Qwen3-4B, 8,192 ctx `q8_0`) | Accuracy (`n=60`) | Syntax Valid | CEGAR (`+Rec/-Reg`) | Mean Out Tok | Mean Latency | CPU Solver |
|---|---:|---:|---:|---:|---:|---:|
| `reserve_think_2048` (`--budget 1536`, cap 2048) | 3/60 (5.0%) | 28/60 | — | 1,971.0 | 39.38 s | 0.0 ms |
| `direct1024` (`/no_think`, cap 1024) | 5/60 (8.3%) | 21/60 | — | 957.8 | 18.25 s | 0.0 ms |
| `fds_repair` (Stage 4B-2 Incumbent, cap 512) | 27/60 (45.0%) | 40/60 | 1 (`+0/−0`) | 98.8 | 1.98 s | 7.7 ms |
| `parc_raw` (Unified Multi-Backend IR only) | 41/60 (68.3%) | 50/60 | — | 62.2 | 1.30 s | 14.8 ms |
| `parc_gbnf` (+ Real GPU GBNF) | 47/60 (78.3%) | 56/60 | — | 62.9 | **1.24 s** | 16.0 ms |
| `parc_gbnf_cegar` (+ Domain & Witness CEGAR) | 52/60 (86.7%) | 56/60 | 7 (`+5/−0`) | 75.6 | 1.51 s | 18.5 ms |
| **`parc_full`** (+ Compiler Experience Memory) | **59/60 (98.3%)** | **60/60** | 5 (`+3/−0`) | **68.6** | **1.45 s** | **17.7 ms** |

Every ablation step improves accuracy monotonically (`+23.33 pp` IR → `+10.00 pp` GBNF → `+8.33 pp` CEGAR [`5W/0L`, $p = 0.0625$] → `+11.67 pp` formal Experience Memory [`8W/1L`, $p = 0.0391$, `−7.0` tok]). Overall `parc_full` beats `reserve_think_2048` by **+93.33 pp** ($p = 4.09 \times 10^{-16}$, `28.73×` fewer tokens, `27.21×` faster), `direct1024` by **+90.00 pp** ($p = 1.58 \times 10^{-15}$), and `fds_repair` by **+53.33 pp** ($p = 4.66 \times 10^{-10}$). All 50 finite CSPs matched exhaustive search (`2.08×` mean node reduction).

**Stage 6 Audit Transparency Note**: In Stage 5A, `select_grammar(q)` used template-coupled regexes matching all `60/60` items to their specialized grammar (`50/50` `finite_csp`, `10/10` `nt_loop`) and `EXPERIENCE_MEMORY` fired on `50/60` items; moreover, UNSAT-core extraction triggered `0` times on `parc_gbnf_cegar`/`parc_full` (all 8 held-out CEGAR recoveries came from Degenerate-Domain Guards and Missing-Integer/Witness checks). Stage 5A is therefore explicitly classified as an **in-distribution specialized-grammar** result, motivating Stages 5B and 5C.

---

## 5. Stage 5B: Unified Hybrid Intelligence (`PARC-Hybrid`) & Semantic-Gate Guards

Real workloads mix free-form competition math with exact discrete/number-theory problems. `stage5/hybrid.py` eliminates domain-grammar routing (`select_grammar` is **never called**) and introduces a **Compile-or-Defer GBNF** (`root ::= "DEFER" | ("MODEL: " (finite-body | nt-body))`) coupled with a deterministic **CEGAR Semantic Gate** (`penalty == [0, 0, 0]`): problems that emit 1-token `DEFER` or fail semantic verification escalate to a neural solver (`direct2048` in `parc_hybrid_fast`; `ckpt_think_2048` in `parc_hybrid_think`).

Evaluated on **`s5b_test` (`n=32` frozen)**: 16 untouched numeric MATH-500 L3–L5 problems + 16 freshly paraphrased exact problems (`power relays`, `server clusters`, `badge IDs`, prime/congruence/recurrence):

| Arm (`s5b_test`, `n=32` frozen) | ALL (`n=32`) | `exact_para` (`n=16`) | `freeform_math` (`n=16`) | Mean Tok | Mean Latency |
|---|---:|---:|---:|---:|---:|
| `ckpt_think_2048` (`--budget 1536`) | 13/32 (40.6%) | 2/16 (12.5%) | **11/16 (68.8%)** | 1,845.1 | 36.73 s |
| `direct2048` (`/no_think`) | 14/32 (43.8%) | 3/16 (18.8%) | **11/16 (68.8%)** | 1,042.8 | 20.28 s |
| `parc_only` (forced `UNIFIED_ONLY_GBNF`) | 18/32 (56.2%) | **16/16 (100.0%)** | 2/16 (12.5%) | **110.8** | **2.41 s** |
| `parc_hybrid_think` (Gate → `ckpt_think_2048`) | **24/32 (75.0%)** | **16/16 (100.0%)** | 8/16 (50.0%) | 817.8 | 16.47 s |
| **`parc_hybrid_fast`** (Gate → `direct2048`, 1 server) | **24/32 (75.0%)** | **16/16 (100.0%)** | 8/16 (50.0%) | **386.4** | **7.76 s** |

`parc_hybrid_fast` beats `direct2048` by **+31.25 pp** (13W/3L, $p = 0.0213$, `2.70×` fewer tokens, `2.61×` faster) and `ckpt_think_2048` by **+34.38 pp** (16W/5L, $p = 0.0266$, `4.78×` fewer tokens, `4.73×` faster), with **16/16 (100%)** recall and accuracy on paraphrased exact tasks. Independent Stage 6 auditing verified that `symbolic_cue` flipped **0/32** routing decisions (`DEFER` + CEGAR handled all 13/16 escalations), though general math cues in `retrieve_memory` remained active (`12/16` exact).

**Post-Hoc Guard Ablation vs. Prospective Fresh Replication (`stage5/hybrid_gates.py`)**: Inspecting the 3 `nt_loop` false-accepts on `s5b_test` (`s5btest-math-03` dropped decimal `5.6 -> 56`; `s5btest-math-08/11` returned `0` from vacuous `count_i` predicates) motivated two generalizable guards: **Literal Fidelity** (escalate integer-only `nt_loop` when the question has decimals/fractions without `/`) and **Zero-Output Count** (escalate `count_i`/`COUNT` returning `0`).
- **Dev check (`s5b_dev_v2`, `n=8`)**: **8/8 (100%)**, `0` regressions.
- **Strictly post-hoc ablation on frozen `s5b_test` (`n=32`)**: **27/32 (84.4%)** (`+40.62 pp` vs. `direct2048`, $p = 0.000244$; `11/16` freeform + `16/16` exact).
- **Prospective fresh held-out check (`s5b_fresh`, `n=16` brand-new items)**: **13/16 (81.2%)** (`8/8 = 100%` exact + `5/8` freeform, `308.6` tok, `6.64 s`, `+31.25 pp` vs. `direct2048`, `3.21×` fewer tokens, `0` guard triggers and `0` regressions).

---

## 6. Stage 5C: Zero-Shot Out-of-Distribution Generalization & HiGHS MILP Benchmark

To test genuine out-of-distribution compilation free of *any* regex or prompt coupling, Stage 5C (`evidence/stage5c/ood/`, `n=30`) evaluated strictly frozen Stage 5 PARC (`BASE_PROMPT` + `UNIFIED_PARC_GBNF` **only**, **zero** `select_grammar`, **zero** `EXPERIENCE_MEMORY`, **zero** `symbolic_cue`, **zero** OOD examples) on **30 brand-new problems across 3 completely unseen families**: `graph_coloring` (5-vertex proper 3-coloring counting/min-cost), `job_scheduling` (DAG precedence-constrained integer start times, pure linear MILP), and `nt_div_totient` (unseen `totient`, `numdiv`, `sumdiv`, `fibmod`, `comb` queries):

| Arm (`s5c_ood`, `n=30` Zero-Shot OOD) | Total (`n=30`) | `graph_coloring` | `job_scheduling` | `nt_div_totient` | Syntax Valid | Mean Tok | Mean Latency | CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct1024` (`/no_think`) | 3/30 (10.0%) | 1/10 | 2/10 | 0/10 | 6/30 | 993.4 | 19.66 s | 0.0 ms |
| `parc_raw_ood` (zero-shot) | 22/30 (73.3%) | 5/10 | **10/10** | 7/10 | 23/30 | **79.1** | **1.73 s** | 2.6 ms |
| `parc_gbnf_ood` (+ `UNIFIED_PARC_GBNF`) | 25/30 (83.3%) | **8/10** | **10/10** | 7/10 | 27/30 | 88.1 | 1.86 s | 2.4 ms |
| **`parc_cegar_ood`** (+ CEGAR) | **26/30 (86.7%)** | **8/10** | **10/10** | **8/10** | **28/30** | 161.1 | 3.47 s | 4.3 ms |

- **Statistical Significance**: `parc_cegar_ood` beats `direct1024` by **+76.67 pp** (24W/1L, 95% CI `[+56.7, +93.3]`, **$p = 1.55 \times 10^{-6}$**, `6.17×` fewer tokens, `5.67×` faster), with zero-regression monotonic gains from GBNF (`+10.00 pp`, 3W/0L) and CEGAR (`+3.33 pp`, 1W/0L).
- **Failure Split (4/30 in `parc_cegar_ood`, preserved frozen)**:
  - *(a) DSL/GBNF naming-surface gaps (2/4)*: `s5cood-2-03` and `s5cood-2-06` emitted problem notation `sigma(n)` instead of whitelisted `sumdiv(n)` (CEGAR recovered `s5cood-2-09` from `sigma<n>` → `sumdiv(n)`).
  - *(b) Zero-shot semantic compilation errors (2/4)*: `s5cood-0-05` hallucinated an extra graph edge `c3 != c4` creating $K_4 \implies 0$; `s5cood-0-07` wrote `(v1-v3)=0 != 1` (inverting inequality into equality).
- **Industrial HiGHS MILP Cross-Check (`scipy.optimize.milp`)**: Independently translating all **20 linear MILP tasks** (`10` `s5_test` `vendor_mincost` + `10` `s5c_ood` `job_scheduling`) into SciPy's C++ HiGHS solver yields **20/20 (100%) exact PARC == HiGHS agreement** and **19/20 exact match to gold**, at `6.23 ms` mean CPU solve time (PARC B&B) vs. `3.40 ms` (HiGHS).

---

## 7. Stage 5D: Budgeted-Thinking Exact Program Synthesis (`BT-CAS`) on AIME 2025

To test whether combining `--reasoning-budget 1536` with an AST-whitelisted, subprocess-isolated SymPy/Python sandbox (`stage2/sandbox.py`, 4 s timeout), AIME `[0, 999]` domain invariants, and at most 1 execution-guided repair turn (explicitly forbidding `% 1000` hacks) breaks the `0/9` AIME wall, we piloted on `dev_hard` AIME (`n=6`, where `pot2048` solved `aime25-05 = 279` and `bt_cas_1pass` solved `aime25-16 = 468`) and froze held-out `contest` AIME (`n=9`):

| Arm (`contest` AIME 2025, `n=9`) | Accuracy | Valid `[0,999]` | Len Stops | `%1000` Hacks | Mean Tok | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|
| Pure-neural `direct2048` / `reserve2048` / `ckpt_only_2048` (Stage 4B-1) | 0/9 (0.0%) | 1–6/9 | 3–8 | — | 1,523–2,048 | 30.0–41.3 s |
| `pot2048` (`/no_think` SymPy sandbox) | **0/9 (0.0%)** | 1/9 | 3 | 0 | 1,029.4 | 22.85 s |
| `bt_cas_1pass` (`--budget 1536` + SymPy sandbox) | **0/9 (0.0%)** | 2/9 | 6 | 0 | 1,940.7 | 40.25 s |
| `bt_cas_repair` (+ max 1 repair turn) | **0/9 (0.0%)** | 2/9 | 11 | 0 | 3,497.8 | 73.67 s |
| **Verified GPT-5.2 (high)** (`aime-rescore.json`) | **36/36 (100%)** | 36/36 | 0 | — | — | — |

**Conclusion**: Unconstrained Python/SymPy synthesis fails on AIME 2025 due to Olympiad derivation truncation (`6/9` pass-1 length stops, `11` across repair), Python/SymPy API hallucinations (`from sympy import comb/permutations`, `import sys`), brute-force 4 s timeouts, and semantic errors on the two executable scripts (`aime25-18`: `64` vs. `82`; `aime25-12`: `628` vs. `510`). **Unconstrained `BT-CAS` is rejected** for frozen 4B AIME reasoning — sharply contrasting with narrow GBNF-constrained closed-IR compilation (Stage 5C: `86.7%` zero-shot OOD).

---

## 8. Stage 6 Independent Adversarial Audit & Caveats

An independent read-only audit at commit `09ded93` ([AUDIT_REPORT_STAGE6.md](AUDIT_REPORT_STAGE6.md), reproducible via `python scripts/verify_stage6_audit.py`) verified all raw `server.log.gz`, `gpu.csv`, `freeze.json`, `*.jsonl`, and `data/` artifacts, returning **7 VERIFIED**, **3 PARTIALLY VERIFIED (with caveats)**, and **0 REFUTED** verdicts:

1. **Caveat 1 — Git-Only Provenance**: All 7 `freeze.json` files (42 file hashes) pass with `0` mismatches and pre-run UTC timestamps precede `session.json` by 2–3 s, but commit `09ded93` packaged all Stage 4B/5 artifacts together and `.gitignore` excludes `data/`. Clean-clone verification regenerates synthetic splits via seeded builders and checks digests against `freeze.json`.
2. **Caveat 2 — Stage 5A Specialized Grammar Coupling**: Stage 5A's `98.3%` (`59/60`) relies on template-coupled `select_grammar` regexes (`60/60`) and `EXPERIENCE_MEMORY` (`50/60`), with `0` UNSAT-core activations on `parc_full`. Generalization without those cues is independently established by Stage 5B (`16/16` + `8/8` paraphrased exact) and Stage 5C (`26/30 = 86.7%` zero-shot OOD with `0` regexes and `0` memory cards).
3. **Caveat 3 — Stage 5B Post-Hoc vs. Prospective Guard Distinction**: `hybrid_guarded` `27/32 (84.4%)` on `s5b_test` is a clearly labeled post-hoc ablation; primary frozen `parc_hybrid_fast` is `24/32 (75.0%)`, and prospective `s5b_fresh` is `13/16 (81.2%)` with `0` guard triggers (`0` regressions).

---

## 9. Audit Footnote: Forensic Resolution of `s5test-2-05`

Read-only inspection of `s5test-2-05` (the sole `parc_full` failure in Stage 5A, where both PARC B&B and SciPy HiGHS returned `80` against gold `74`) confirms **a model semantic compilation error (`=` vs. `>=`), NOT a gold-generator or solver bug**:
- The problem requires *"at least 56 usable samples"* (`2*a + 4*b + 6*c + 8*d >= 56`) with `a+b+c+d = 14`, `0 <= a <= 8, 0 <= b <= 4, 0 <= c <= 8, 0 <= d <= 8`, minimizing `7*a + 5*b + 5*c + 9*d`.
- Independent brute-force confirms gold **`74`** at `(2, 4, 8, 0)` (`68 >= 56` samples), which `parc_gbnf_cegar` compiled and solved correctly (`74`).
- `parc_full` compiled `2*a + 4*b + 6*c + 8*d = 56`, under which both PARC B&B and HiGHS independently return the exact optimum **`80`** at `(5, 4, 5, 0)`. Frozen evidence and scores (`59/60`) remain untouched.

---

## 10. Limitations & Future Directions

1. **Expressiveness Boundary**: PARC excels on bounded finite-domain CSPs, linear/quadratic integer optimization, and bounded number-theory/recurrence problems, but does not replace open-ended Olympiad proof synthesis (`0/9` on AIME 2025).
2. **Stage 6+ Research Path**: (a) Extend PARC's closed GBNF IR with bounded vector/bitmask primitives (`>6` boolean/integer variables) and standard math aliases (`sigma`, `phi`) to target discrete combinatorial AIME problems without `exec()`; (b) route large linear PARC-IR models directly into HiGHS MILP (`scipy.optimize.milp`) for 20–100+ variable optimization on edge hardware.

---

## References & Evidence Index

- Independent Stage 6 Audit Report: [AUDIT_REPORT_STAGE6.md](AUDIT_REPORT_STAGE6.md)
- Automated Audit Script: [scripts/verify_stage6_audit.py](scripts/verify_stage6_audit.py)
- Stage 4B Report & Evidence: [docs/STAGE4B_REPORT.md](docs/STAGE4B_REPORT.md), `evidence/stage4b/`
- Stage 5A PARC Report & Evidence: [docs/STAGE5_PARC_REPORT.md](docs/STAGE5_PARC_REPORT.md), `evidence/stage5/parc/`
- Stage 5B–5D Report & Evidence: [docs/STAGE5_HYBRID_OOD_REPORT.md](docs/STAGE5_HYBRID_OOD_REPORT.md), `evidence/stage5b/`, `evidence/stage5c/`, `evidence/stage5d/`
- Verified Frontier Reference: MathArena GPT-5.2 (high) AIME 2025 rescore (`evidence/stage4b/contest/aime-rescore.json`, 36/36 matched)
