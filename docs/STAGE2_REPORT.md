# Stage 2: Cross-Modal Neuro-Symbolic Verification & Contest-Math SymPy-PoT on a 4 GB GPU

**Autonomous research report • 29 December 2026 • Panu Intelligence**

## Executive Summary

Building on Stage 1's discovery of the **Translation vs. Execution Bottleneck Dichotomy** ([Stage 1 Report](SEMANTIC_RESULTS.md)), Stage 2 designed, piloted, cryptographically froze, and evaluated two complementary neuro-symbolic reasoning architectures for **Qwen3-4B Q4_K_M** on a single **4 GB RTX 3050 Laptop GPU** (`37/37` CUDA layers, `2,048` context, llama.cpp `b13758`, zero fine-tuning, zero paid APIs) on **248 brand-new unseen held-out reasoning problems** strictly disjoint from all prior experiments:

1. **Universal Cross-Modal Consensus Precision (97.4% overall; 100.0% on Algebra & MATH-500 L4–5):** Across four independent held-out evaluations spanning Stage 1 and Stage 2, whenever a single natural-language `/no_think` Chain-of-Thought (`cot1`) and an independent exact symbolic or SymPy/Python execution (`sym1` / `pot_repair`) produced the same canonical rational/integer answer, precision was **224 / 230 (97.4%)** — including **27/27 (100.0%)** on Stage 1 Fresh, **28/28 (100.0%)** on Stage 2A Fresh, **10/10 (100.0%)** on MATH-500 L4–5 Dev, and **21/21 (100.0%)** on MATH-500 L4–5 Held-Out Test. This provides a zero-label, high-precision early-stopping signal that cuts test-time compute by 14–28% below 3-sample Self-Consistency (`SC@3`).
2. **Study 2A — Fresh Constraints & Word Problems (`evidence/stage2a/`, n = 168: 120 unseen GSM8K + 48 unseen Fresh):**
   - Pure symbolic **DP-NSV** replicated and strengthened its Stage 1 win on Fresh structured constraints/inequalities: **93.8% (45/48)** at **141.7 output tokens (2.83 s)** — beating **3-sample CoT Self-Consistency (`sc3`, 75.0%, 485.5 tok, 8.78 s) by +18.75 pp** ($p = 0.0225$) using **3.4× fewer tokens**, and beating `direct256` (72.9%) by **+20.83 pp** ($p = 0.0129$).
   - **Pure Cross-Modal Voting (`cm_nsv_no_judge`, zero LLM judge override)** achieved the **highest combined accuracy across all 168 items: 86.9% (146/168)** — beating both `direct256` (83.3%) and `sc3` (84.5%) while using **28.2% fewer output tokens than `sc3`** (278.7 vs 388.3).
   - **Negative Result (Validated Rejection):** Adding an LLM cross-modal judge (`cm_judge`) that forced regeneration in the closed DSL **degraded GSM8K from 87.5% to 75.8% (−11.67 pp, 1W/15L, $p = 0.000519$)** because the 4B judge overrode 2/2 agreeing CoTs with broken DSL translations.
3. **Study 2B — Hard Contest Math on MATH-500 Level 4–5 (`evidence/stage2b/`, n = 80: 40 Level 4 + 40 Level 5 across all 7 subjects):**
   - Removing Stage 1's 256-token truncation wall (`cot_direct`, `/no_think` 1,024 cap) jumped Qwen3-4B from **27.8% (Stage 1)** to **63.7% (51/80)** overall and **85.0% (34/40) on Level 4**.
   - **AST-Sandboxed SymPy/Python Program-of-Thought + 1-Step Execution-Feedback Repair (`pot_repair`)** solved **38.8% (31/80)** in just **180.8 tokens (3.46 s)** — with execution-feedback repair adding **+8.75 pp (7W/0L, $p = 0.0156$)** overall and **+15.00 pp (6W/0L, $p = 0.0312$)** on Level 4 with zero regressions.
   - **Zero-Judge Cross-Modal SymPy-PoT + CoT Verification (`pot_cm_nsv`)** achieved the **highest overall held-out accuracy: 68.8% (55/80)** — **87.5% (35/40) on Level 4** and **50.0% (20/40) on Level 5 (+10.0 pp over `cot_sc3`'s 40.0% and +7.5 pp over `cot_direct`'s 42.5%)**, cutting invalid/truncated failures from 18 (`cot_direct`) and 14 (`cot_sc3`) down to **5**, while using **274 fewer tokens (−14.1%, −4.8 s) than `cot_sc3`**. Subject highlights: **Prealgebra 11/11 (100%)**, **Precalculus 2/2 (100%)**, **Algebra 20/22 (90.9%)**.
   - **Catastrophic Edge-VRAM Failure of Native `/think` (`native1536`, 20-item stratified audit):** Under the validated 2,048-token context, Qwen3-4B's native `/think` mode collapsed to **10.0% (2/20)** with **18/20 length truncations** (1,499.9 tok, 27.78 s). At nearly identical compute (`+128 tok`, `+2.1 s`), **`pot_cm_nsv` scored 70.0% (14/20, +60.0 pp, 12W/0L, 95% CI [+40.0, +80.0], $p = 0.000488$)**; single-call `/no_think` `cot_direct` scored **65.0% (+55.0 pp, 11W/0L, $p = 0.000977$, 2.3× faster)**; and `pot_repair` scored **45.0% (+35.0 pp, 8W/1L, $p = 0.0391$, 9.7× faster)**.

---

## 1. Study 2A: Cross-Modal Neuro-Symbolic Verification vs. Self-Consistency (`evidence/stage2a/`)

**Dataset (`data/stage2/s2a_public.json`):** 120 brand-new GSM8K test items (disjoint from the 200 RTX items and 120 Stage 1 items) + 48 brand-new Fresh 6-family constraint/integer-optimization items (RNG `920631`, 144 private parameter probes). Frozen in `evidence/stage2a/freeze.json` prior to inference.

| Suite | Method | Exact Accuracy | 4-Vec Robust | Calls | Mean Out Tok | Mean Latency (s) | Solves / 1k Out |
|---|---|---:|---:|---:|---:|---:|---:|
| **GSM8K (120)** | `direct256` (`/no_think` CoT) | 105/120 (87.5%) | — | 1.00 | 116.5 | 2.14 | 7.51 |
| | `sc3` (`SC@3`, 3×256) | **106/120 (88.3%)** | — | 3.00 | 349.4 | 6.34 | 2.53 |
| | `sym1` (1-call symbolic) | 71/120 (59.2%) | — | 1.00 | 35.0 | 0.74 | **16.90** |
| | `dp_nsv` (Stage 1 pure symbolic) | 82/120 (68.3%) | — | 2.46 | 140.9 | 2.85 | 4.85 |
| | **`cm_nsv_no_judge`** (cross-modal vote) | **105/120 (87.5%)** | — | 3.19 | 261.4 | 4.98 | 3.35 |
| | `cm_nsv` (+ DSL judge override) | 91/120 (75.8%) | — | 3.38 | 267.8 | 5.11 | 2.83 |
| **Fresh (48)** | `direct256` | 35/48 (72.9%) | — | 1.00 | 159.4 | 2.90 | 4.57 |
| | `sc3` (`SC@3`, 3×256) | 36/48 (75.0%) | — | 3.00 | 485.5 | 8.78 | 1.54 |
| | `sym1` | 32/48 (66.7%) | 27/48 (56.2%) | 1.00 | 34.4 | 0.72 | **19.37** |
| | **`dp_nsv`** (Stage 1 pure symbolic) | **45/48 (93.8%)** | 31/48 (64.6%) | 2.50 | **141.7** | **2.83** | 6.62 |
| | `cm_nsv_no_judge` | 41/48 (85.4%) | — | 3.17 | 321.7 | 6.01 | 2.66 |
| | **`cm_nsv`** | **45/48 (93.8%)** | **38/48 (79.2%)** | 3.33 | 327.6 | 6.14 | 2.86 |
| **Combined (168)** | `direct256` | 140/168 (83.3%) | — | 1.00 | 128.8 | 2.36 | 6.47 |
| | `sc3` | 142/168 (84.5%) | — | 3.00 | 388.3 | 7.04 | 2.18 |
| | `dp_nsv` | 127/168 (75.6%) | — | 2.47 | 141.1 | 2.84 | 5.36 |
| | **`cm_nsv_no_judge`** | **146/168 (86.9%)** | — | 3.18 | **278.7** | **5.27** | 3.12 |
| | `cm_nsv` | 136/168 (81.0%) | — | 3.37 | 284.9 | 5.41 | 2.84 |

### Key Paired Contrasts & Failure Analysis (Study 2A)
- **Fresh `dp_nsv − sc3`:** **+18.75 pp** (11W/2L), 95% CI `[+6.2, +33.3]`, exact McNemar **$p = 0.0225$**, **−343.8 tokens/item**. `SC@3` only gained +2.08 pp (+1 item) over `direct256` on Fresh, confirming that majority voting over correlated CoT samples fails on systematic algebraic/integer-bound errors where exact RREF + integer bounds succeed.
- **GSM8K `cm_nsv − cm_nsv_no_judge`:** **−11.67 pp** (1W/15L), 95% CI `[−18.3, −5.8]`, **$p = 0.000519$**. Every single one of those 15 losses came from `cm_judge_sym`: when `cot1 == cot2` agreed (right 15/16 times) and disagreed with a broken DSL model, forcing the 4B judge to emit a closed-DSL `MODEL:` echoed the translation error and overrode correct CoT consensus.
- **Cross-Modal Route Precision (Study 2A):**
  - `consensus_1` (`cot1 == sym1`): **68/71 (95.8%)** on GSM8K; **28/28 (100.0%)** on Fresh.
  - `cross_modal_vote` (CoT + DP-NSV agree): **10/10 (100.0%)** on GSM8K; **8/8 (100.0%)** on Fresh.
  - Oracle (`sc3` ∪ `dp_nsv`): **110/120 (91.7%)** on GSM8K; **47/48 (97.9%)** on Fresh.

---

## 2. Study 2B: Contest-Math SymPy-PoT + Cross-Modal Verification (`evidence/stage2b/`)

### 2.1 Development Pilots (`s2b_dev`, n = 20 unseen MATH-500 L4–5, disjoint from test)
- **Pilot 2B v1** (`runs/stage2b_dev/`, 768-tok CoT + stdlib-only Python + `pot_verify`): `cot_direct` jumped from Stage 1's 27.8% to **70.0% (14/20)** (14/15 = 93.3% on untruncated outputs; 5/20 truncated at 768 tok). `pot1` solved **55.0% (11/20)** in 4.04 s, with **10/10 (100.0%)** cross-modal consensus precision. Failure analysis revealed two issues: (1) all 4 AST rejections came from Qwen naturally importing locally-installed `sympy` (`from sympy import symbols, Eq, solve`), and (2) `pot_verify` echoed buggy code and overrode 2/2 agreeing CoTs (`15/20 → 14/20`).
- **Pilot 2B v2** (`runs/stage2b_dev_v2/`, 1,024-tok CoT + AST-whitelisted SymPy CAS + zero-judge cross-modal voting): `pot1` 45.0% → `pot_repair` 50.0% → `cot_direct` 70.0% → `cot_sc3` 80.0% (1,840 tok) → **`pot_cm_nsv` 85.0% (17/20; 10/10 = 100.0% on MATH-4, 7/10 on MATH-5)** with **0 losses against every arm** and **−461 fewer tokens than `cot_sc3`**. Frozen in `evidence/stage2b/freeze.json`.

### 2.2 Held-Out Evaluation (`s2b_test`, n = 80 brand-new unseen MATH-500 L4–5: 40 L4 + 40 L5)

| Split | Method | Exact Accuracy | Invalid | Len Stops | Calls | Mean Out Tok | Mean Latency (s) | Solves / 1k Out |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ALL (80)** | `pot1` (SymPy/Python) | 24/80 (30.0%) | 32 | 0 | 1.00 | 132.0 | 2.51 | **2.272** |
| | `pot_repair` (+ 1-step fix) | 31/80 (38.8%) | 19 | 0 | 1.40 | 180.8 | 3.46 | 2.143 |
| | `cot_direct` (`/no_think` 1024) | 51/80 (63.7%) | 20 | 19 | 1.00 | 636.1 | 11.65 | 1.002 |
| | `cot_sc3` (`SC@3`, 3×1024) | 53/80 (66.2%) | 14 | 28 | 3.00 | 1,943.3 | 35.49 | 0.341 |
| | **`pot_cm_nsv`** | **55/80 (68.8%)** | **5** | 24 | 3.48 | **1,669.2** | **30.68** | 0.412 |
| **MATH-4 (40)** | `pot1` | 16/40 (40.0%) | 16 | 0 | 1.00 | 102.0 | 1.96 | 3.920 |
| | `pot_repair` | 22/40 (55.0%) | 7 | 0 | 1.40 | 136.8 | 2.63 | **4.021** |
| | `cot_direct` | 34/40 (85.0%) | 2 | 1 | 1.00 | 454.5 | 8.29 | 1.870 |
| | **`cot_sc3`** | **37/40 (92.5%)** | 0 | 4 | 3.00 | 1,438.6 | 26.15 | 0.643 |
| | `pot_cm_nsv` | 35/40 (87.5%) | **0** | 1 | 3.00 | **934.0** | **17.15** | 0.937 |
| **MATH-5 (40)** | `pot1` | 8/40 (20.0%) | 16 | 0 | 1.00 | 162.0 | 3.06 | **1.235** |
| | `pot_repair` | 9/40 (22.5%) | 12 | 0 | 1.40 | 224.9 | 4.28 | 1.001 |
| | `cot_direct` | 17/40 (42.5%) | 18 | 18 | 1.00 | 817.7 | 15.01 | 0.520 |
| | `cot_sc3` | 16/40 (40.0%) | 14 | 24 | 3.00 | 2,448.1 | 44.82 | 0.163 |
| | **`pot_cm_nsv`** | **20/40 (50.0%)** | **5** | 23 | 3.95 | **2,404.4** | **44.21** | 0.208 |

### 2.3 Subject Breakdown on Held-Out MATH-500 L4–5 (n = 80)

| Subject | n | `cot_direct` | `cot_sc3` | `pot_repair` | **`pot_cm_nsv`** |
|---|---:|---:|---:|---:|---:|
| Prealgebra | 11 | 10/11 (90.9%) | 10/11 (90.9%) | 7/11 (63.6%) | **11/11 (100.0%)** |
| Precalculus | 2 | 1/2 (50.0%) | 2/2 (100.0%) | 2/2 (100.0%) | **2/2 (100.0%)** |
| Algebra | 22 | 17/22 (77.3%) | 17/22 (77.3%) | 10/22 (45.5%) | **20/22 (90.9%)** |
| Number Theory | 18 | 13/18 (72.2%) | **15/18 (83.3%)** | 6/18 (33.3%) | 12/18 (66.7%) |
| Counting & Probability | 9 | 6/9 (66.7%) | 5/9 (55.6%) | 5/9 (55.6%) | **6/9 (66.7%)** |
| Geometry | 4 | 2/4 (50.0%) | 2/4 (50.0%) | 0/4 (0.0%) | **2/4 (50.0%)** |
| Intermediate Algebra | 14 | 2/14 (14.3%) | 2/14 (14.3%) | 1/14 (7.1%) | **2/14 (14.3%)** |

### 2.4 Stratified 20-Item Native `/think` Audit (`s2b_audit`, 10 L4 + 10 L5)

| Method | Exact Accuracy | Invalid | Len Stops | Mean Out Tok | Mean Latency (s) | Contrast vs `native1536` |
|---|---:|---:|---:|---:|---:|---|
| `native1536` (`/think`) | 2/20 (10.0%) | 18 | 18 | 1,499.9 | 27.78 | — |
| `pot_repair` (SymPy CAS) | 9/20 (45.0%) | 3 | 0 | **150.7** | **2.87** | **+35.0 pp** (8W/1L, $p = 0.0391$, **9.7× faster**) |
| `cot_direct` (`/no_think` 1024) | 13/20 (65.0%) | 4 | 4 | 645.9 | 11.83 | **+55.0 pp** (11W/0L, $p = 0.000977$, **2.3× faster**) |
| `cot_sc3` (`SC@3`) | 14/20 (70.0%) | 3 | 8 | 1,993.8 | 36.41 | **+60.0 pp** (12W/0L, $p = 0.000488$) |
| **`pot_cm_nsv`** | **14/20 (70.0%)** | **0** | 5 | 1,628.3 | 29.89 | **+60.0 pp** (12W/0L, 95% CI `[+40, +80]`, $p = 0.000488$) |

### 2.5 Key Paired Contrasts & Replay Note (Study 2B)
- **`pot_repair − pot1` (Execution-Feedback Repair):** **+8.75 pp** (7W/0L, 95% CI `[+2.5, +15.0]`, **$p = 0.0156$**) overall; **+15.00 pp** (6W/0L, **$p = 0.0312$**) on MATH-4.
- **`pot_cm_nsv` Cross-Modal Precision:** `consensus_1` (`cot1 == pot_repair`) was **21/21 = 100.0% accurate**; `consensus_2_pot` (`cot2 == pot_repair`) was **3/4 = 75.0% accurate**; `oracle(cot_sc3 ∪ pot_repair)` was **63/80 (78.8%)**.
- **Determinism note (`stage2/audit.py`):** One SymPy exception string (`test/algebra/975.json`) iterated over an internal Python `set` whose order varies with `PYTHONHASHSEED`, altering the prompt hash of its `pot_fix` lookup without altering any model draw or score. `stage2/audit.py` replays all 352 recorded calls cleanly by exact `(uid, rep, tag, seed, cap)` identity while preserving `evidence/stage2b/freeze.json` unmodified.

---

## 3. Complete Hardware & Compute Accounting Across All Frozen Campaigns

All runs used the pinned Qwen3-4B Q4_K_M GGUF (`SHA-256: 7485fe6f...`), llama.cpp CUDA build `b13758` (`df263f8d2`), `37/37` GPU layers offloaded, RTX 3050 Laptop 4 GB, and 500 ms `nvidia-smi` telemetry verified token-by-token against `server.log`:

| Campaign | Evidence Dir | Physical Calls | Input Tok | Output Tok | Wall Time (s) | Peak VRAM (MiB) | Peak Temp (°C) |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX Baseline (G24 + AIME + GSM200) | `evidence/rtx/` | 2,699 | 295,092 | 46,325 | 955.1 | 2,956 | 88 |
| Stage 1 (DP-NSV Semantic Study) | `evidence/semantic/` | 1,268 | 413,641 | 108,264 | 2,073.4 | 3,054 | 84 |
| Stage 2A (CM-NSV vs SC@3) | `evidence/stage2a/` | 1,070 | 313,006 | 91,351 | 1,719.5 | 3,044 | 82 |
| Stage 2B (MATH-500 L4–5 + Native) | `evidence/stage2b/` | 372 | 61,811 | 199,930 | 3,734.9 | 3,044 | 82 |
| **Grand Total (Verified)** | — | **5,409** | **1,083,550** | **445,870** | **8,482.9** | **3,054** | **88** |

---

## 4. Scientific Synthesis, Limits & Stage 3 Directions

### Validated Principles
1. **Use exact symbolic / CAS verification as a cross-modal partner, not a mandatory bottleneck.** Pure symbolic DP-NSV dominates structured constraint/inequality optimization (**93.8% vs 75.0% `SC@3`** at 3.4× fewer tokens), while concise `/no_think` CoT dominates free-form linguistic parsing and proof-style contest math. Combining them via **zero-judge cross-modal consensus & voting** yields **97.4% consensus precision** (100.0% on Fresh and MATH-500 L4–5) and strictly improves the accuracy-vs-compute Pareto frontier (**86.9%** combined in Study 2A with −28% tokens vs `SC@3`; **68.8%** on MATH-500 L4–5 and **50.0%** on Level 5 in Study 2B with −14% tokens vs `SC@3`).
2. **Never let a 4B LLM judge override 2/2 agreeing CoTs by regenerating symbolic code.** Validated independently as a negative result in both Pilot 2B (`pot_verify`) and Study 2A (`cm_judge`, −11.67 pp on GSM8K, $p = 0.000519$).
3. **Under 4 GB edge VRAM (`-c 2048`), concise `/no_think` CoT + SymPy-PoT dramatically beats native `/think`.** Qwen3-4B's native `/think` mode exhausted 1,536 tokens on 90% of MATH-500 L4–5 items (10.0% accuracy), whereas `pot_cm_nsv` reached **70.0% (+60.0 pp, $p = 0.000488$)** at matched compute.

### Honest Limits (No Overclaiming)
- **No claim of general frontier parity:** While Qwen3-4B reached **88.3% on GSM8K**, **93.8% on Fresh constraints**, **92.5% (`sc3`) / 87.5% (`pot_cm_nsv`) on MATH-500 Level 4**, and **50.0% on MATH-500 Level 5** (exact-numeric subset), it scored **14.3% (2/14)** on Level 4–5 Intermediate Algebra (where 1,024 tokens still truncated multi-page polynomial/functional derivations) and **0/30** on AIME 2026 in the earlier 640-token no-tools run.
- Study 2B evaluated exact-numeric (integer and rational fraction) MATH-500 L4–5 items without Asymptote diagrams; symbolic radical/interval/tuple answers remain untested.

### Highest-Leverage Next Experiments (Stage 3)
1. **Interactive Step-Level Tool Interleaving (REPL-in-the-Loop) for Intermediate Algebra & AIME 2026:** Instead of generating one monolithic CoT *or* one monolithic script, allow concise `/no_think` CoT to invoke inline `<<calc/sympy>>` steps (1–3 short calls) so algebraic expansion/factoring/root-finding never consumes 800 tokens of prose — directly attacking the 2/14 Intermediate Algebra and 0/30 AIME 2026 ceilings!
2. **Context-Window Preflight (`-c 4096`) & KV-Cache Quantization (`-ctk q8_0 -ctv q8_0`):** Test whether quantized KV cache fits `-c 4096` inside 4 GB VRAM with 37/37 GPU layers, enabling fair evaluation of `native3072` (`/think`) and longer Intermediate Algebra derivations without truncation.
3. **Adaptive Routing Classifier (Zero-Training Symbolic Complexity Gate):** In Study 2A, `dp_nsv` scored 93.8% on Fresh (142 tok) while `cm_nsv_no_judge` scored 87.5% on GSM8K. Routing explicitly constrained inequality/multi-equation tasks (detected by symbolic constraint features: `>= 2` coupled unknowns or `minint`/`maxint` bounds) directly to symbolic priority while keeping CoT majority priority for open linguistic word problems can close the gap toward the **91.7% GSM8K / 97.9% Fresh** oracle!
