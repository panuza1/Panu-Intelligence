# Stage 1: Semantic Translation & Dual-Paradigm Neuro-Symbolic Verification (DP-NSV)

**Local inference study • 29 December 2026 • Panu Intelligence**

**Key findings.** On fresh held-out evaluations using Qwen3-4B Q4_K_M on a 4 GB RTX 3050 (37/37 GPU offload, 2,048 context), our pre-registered **Dual-Paradigm Neuro-Symbolic Verification (`adaptive`, DP-NSV)** algorithm achieved:
- **Primary confirmatory contrast (120 held-out GSM8K, seed 73):** **74.2% (89/120)** vs **56.7% (68/120)** for the prior single-equation calculator — a statistically significant gain of **+17.50 pp** (29 wins, 8 losses; 95% paired bootstrap **[+8.33, +26.67]**; exact two-sided McNemar **$p = 0.000753$**).
- **Ablation isolation on GSM8K:** DP-NSV outperformed single-call symbolic translation (`program`, 61.7%) by **+12.50 pp** (16W/1L, $p = 0.000275$) and outperformed 1-step symbolic diagnostic repair (`diag_adaptive`, 64.2%) by **+10.00 pp** (13W/1L, $p = 0.00183$).
- **Fresh 6-family constraint / integer-optimization suite (48 items, 144 private parameter probes):** DP-NSV reached **91.7% (44/48)** accuracy (0 invalid) and **70.8% (34/48)** 4-vector parameter-rebinding robustness — beating the prior calculator (20.8%) by **+70.83 pp** ($p = 1.08 \times 10^{-9}$), beating 1-step diagnostic repair (72.9%) by **+18.75 pp** (9W/0L, $p = 0.00391$), and **beating concise natural-language CoT (`direct256`, 68.8%) by +22.92 pp** (12W/1L, 95% CI **[+10.42, +35.42]**, $p = 0.00342$, template-level 95% CI **[+4.2, +50.0]**) using **29 fewer output tokens** (139.2 vs 168.2).
- **Critical scientific discovery — the Translation vs. Execution Bottleneck Dichotomy:** When allowed concise step-by-step prose in non-thinking mode (`direct256`, 117.0 mean tokens), Qwen3-4B reached **88.3% (106/120)** on GSM8K (+72.50 pp over the 15.8% number-only `compact96` control, $p = 3.38 \times 10^{-24}$; +14.17 pp over pure-DSL DP-NSV) and **27.8% (10/36)** on MATH-500 level 4–5 (solving **10/10 = 100%** of items that finished without hitting the 256-token cap, while 25/36 truncated). Meanwhile, native `/think` mode (`native1536`) averaged **949.2 tokens (17.40 s/item)** on the 24-item audit subset and scored **62.5% (15/24)** — slower by **6.2×** and lower than `/no_think` `direct256` (**70.8%, 17/24** at 155.0 tokens, 2.81 s).
- **Cross-modal complementarity:** When `direct256` (natural-language CoT) and symbolic DP-NSV agreed, precision was **96.6% (84/87)** on GSM8K and **100.0% (32/32)** on Fresh, with oracle unions of **92.5% (111/120)** on GSM8K and **93.8% (45/48)** on Fresh.

[Protocol](SEMANTIC_PROTOCOL.md) · [Frozen Translation Plan](TRANSLATION.md) · [Analysis JSON](../evidence/semantic/analysis.json) · [Hardware Audit](../evidence/semantic/hardware.json)

---

## 1. Main Results Across Held-Out Suites (Seed 73)

All methods obey a strict 256-token ceiling per item except `native1536` (1,536 tokens, audit subset only). Every single decision (2,244 rows) was verified offline against the frozen protocol hashes (`base-freeze.json`, `translate-freeze.json`) and server logs.

### 1.1 Held-Out GSM8K (n = 120, disjoint from prior 200 items)

| Method | Exact Accuracy | Invalid | Length Stops | Calls | Mean Out Tok | Mean Latency (s) | Solves / 1k Out Tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| `compact96` (number-only) | 19/120 (15.8%) | 10 | 3 | 1.00 | 10.3 | 0.27 | 15.36 |
| `rhs` (1-eq model RHS) | 42/120 (35.0%) | 4 | 0 | 1.00 | 25.9 | 0.54 | 13.54 |
| `equation` (prior calculator) | 68/120 (56.7%) | 8 | 0 | 1.00 | 25.9 | 0.54 | **21.92** |
| `program` (Pass 1 symbolic) | 74/120 (61.7%) | 12 | 0 | 1.00 | 33.3 | 0.71 | 18.50 |
| `diag_adaptive` (1-step repair) | 77/120 (64.2%) | 9 | 1 | 1.27 | 49.4 | 1.03 | 13.00 |
| `cascade` (offline eq→prog) | 78/120 (65.0%) | 4 | 0 | 1.24 | 35.2 | 0.74 | 18.47 |
| **`adaptive` (DP-NSV)** | **89/120 (74.2%)** | **1** | 2 | 2.44 | 137.1 | 2.78 | 5.41 |
| **`direct256` (concise CoT)** | **106/120 (88.3%)** | 5 | 4 | 1.00 | 117.0 | 2.16 | 7.55 |

Key paired contrasts on GSM8K (10,000 paired bootstrap, exact two-sided McNemar):
- **Primary (`adaptive − equation`):** **+17.50 pp** (29W / 8L), 95% CI `[+8.33, +26.67]`, $p = 0.000753$.
- **`adaptive − diag_adaptive`:** **+10.00 pp** (13W / 1L), 95% CI `[+4.17, +15.83]`, $p = 0.00183$.
- **`adaptive − program`:** **+12.50 pp** (16W / 1L), 95% CI `[+6.67, +19.17]`, $p = 0.000275$.
- **`cascade − equation`:** **+8.33 pp** (10W / 0L), 95% CI `[+4.17, +13.33]`, $p = 0.00195$ (at only +9.3 mean output tokens).
- **`adaptive − direct256`:** **−14.17 pp** (5W / 22L), 95% CI `[−22.50, −5.83]`, $p = 0.00151$.
- **`direct256 − compact96`:** **+72.50 pp** (89W / 2L), 95% CI `[+63.33, +80.83]`, $p = 3.38 \times 10^{-24}$.

### 1.2 Fresh 6-Family Constraint & Algebra Suite (n = 48, 144 private parameter probes)

| Method | Exact Accuracy | 4-Vector Robust | Invalid | Calls | Mean Out Tok | Mean Latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| `rhs` | 1/48 (2.1%) | — | 3 | 1.00 | 26.6 | 0.54 |
| `equation` | 10/48 (20.8%) | 6/48 (12.5%) | 9 | 1.00 | 26.6 | 0.54 |
| `direct256` | 33/48 (68.8%) | — | 6 | 1.00 | 168.2 | 3.07 |
| `program` | 34/48 (70.8%) | 30/48 (62.5%) | 9 | 1.00 | 32.8 | 0.68 |
| `diag_adaptive` | 35/48 (72.9%) | 31/48 (64.6%) | 8 | 1.42 | 49.0 | 1.01 |
| **`adaptive` (DP-NSV)** | **44/48 (91.7%)** | **34/48 (70.8%)** | **0** | 2.42 | 139.2 | 2.76 |

Per-family exact accuracy (`direct256` vs `equation` vs `adaptive`):
- `fresh0` (two-price linear system): `7/8` vs `7/8` vs **`8/8`** (8/8 robust)
- `fresh1` (transfer + ratio linear system): `6/8` vs `0/8` vs **`8/8`** (8/8 robust)
- `fresh2` (`maxint` integer-bound rides): **`1/8`** vs `0/8` vs **`8/8`** (8/8 robust)
- `fresh3` (`minint` integer-bound packs): `8/8` vs `0/8` vs **`8/8`** (2/8 robust; constant folding in `plan` reduced literal rebinding)
- `fresh4` (salt concentration blending): `3/8` vs `3/8` vs **`4/8`** (0/8 robust; decimals like `0.57` bypassed literal `%` binding)
- `fresh5` (two-leg speed/distance algebra): `8/8` vs `0/8` vs **`8/8`** (8/8 robust)

### 1.3 MATH-500 Level 4–5 Integer Subset (n = 36)

| Method | Exact Accuracy | Invalid | Length Stops | Calls | Mean Out Tok | Mean Latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| `equation` | 2/36 (5.6%) | 27 | 3 | 1.00 | 39.2 | 0.78 |
| `program` / `diag_adaptive` / `adaptive` | 2/36 (5.6%) | 31 / 31 / 29 | 1 / 2 / 8 | 1.00–2.94 | 40.0–191.3 | 0.81–3.74 |
| **`direct256`** | **10/36 (27.8%)** | 26 | **25** | 1.00 | 236.6 | 4.35 |

Crucially, `direct256` hit the 256-token length cap on **25/36** MATH-500 items, and achieved **10/10 (100%)** accuracy on the items that produced a parseable answer within 256 tokens. Closed-form linear/1D-algebraic DSL translation failed (29–31/36 invalid) because contest-math derivations require general symbolic algebra, series/summations, modular reasoning, or multi-step proofs beyond a 1-shot linear constraint language.

### 1.4 Native Thinking Audit & Seed-151 Stability (n = 24)

| Method | Audit (Seed 73) | Repeat (Seed 151) | Length Stops (Seed 73) | Mean Out Tok (Seed 73) | Mean Latency (s) |
|---|---:|---:|---:|---:|---:|
| `direct96` | 7/24 (29.2%) | — | 17 | 89.4 | 1.65 |
| **`direct256`** | **17/24 (70.8%)** | **16/24 (66.7%)** | 6 | 155.0 | 2.81 |
| `native256` (`/think`) | 1/24 (4.2%) | — | 23 | 255.0 | 4.65 |
| `native1536` (`/think`) | 15/24 (62.5%) | — | 6 | 949.2 | 17.40 |
| `equation` | 6/24 (25.0%) | 7/24 (29.2%) | 1 | 28.6 | 0.58 |
| `program` | 9/24 (37.5%) | 10/24 (41.7%) | 0 | 31.1 | 0.66 |
| `diag_adaptive` | 9/24 (37.5%) | 11/24 (45.8%) | 1 | 65.8 | 1.34 |
| `adaptive` (DP-NSV) | 13/24 (54.2%) | 13/24 (54.2%) | 3 | 152.0 | 3.03 |

Audit breakdown by suite (`direct256` vs `native1536` vs `adaptive`):
- GSM (12): `12/12` (117 tok) vs `12/12` (667 tok) vs `8/12`
- Fresh (6): `4/6` vs `2/6` (1,041 tok) vs **`5/6`**
- MATH (6): `1/6` vs `1/6` (1,422 tok, 5/6 truncated!) vs `0/6`

---

## 2. Hardware & Log Accounting (`evidence/semantic/hardware.json`)

Every physical call across all five sessions matched the ordered `llama-server.exe` timing logs and 500 ms `nvidia-smi` telemetry (`37/37` layers on CUDA0, build `b13758/df263f8d2`, Qwen3-4B Q4_K_M SHA-256 `7485fe...`):

| Session | Calls | Input Tok | Prefill Tok | Output Tok | Wall (s) | Peak MiB | Peak °C |
|---|---:|---:|---:|---:|---:|---:|---:|
| `preflight` | 1 | 70 | 70 | 204 | 4.1 | 3,054 | 60 |
| `native` | 47 | 4,643 | 2,311 | 28,669 | 525.4 | 3,052 | 82 |
| `base` | 473 | 57,503 | 38,869 | 42,535 | 795.7 | 3,044 | 84 |
| `dev` | 49 | 24,921 | 6,281 | 1,932 | 40.1 | 2,938 | 79 |
| `translate` | 698 | 326,504 | 133,688 | 34,924 | 708.1 | 3,046 | 81 |
| **Total** | **1,268** | **413,641** | **181,219** | **108,264** | **2,073.4** | **3,054** | **84** |

---

## 3. Research Conclusions & Stage 2 Hypotheses

1. **DP-NSV is validated as a genuine algorithmic win over prior symbolic baselines (+17.5 pp on GSM8K, +70.8 pp on Fresh) and beats natural-language CoT by +22.9 pp on structured constraint/optimization problems** — with zero invalid outputs on Fresh and high cross-modal consensus precision (96.6% GSM8K, 100.0% Fresh).
2. **Pure DSL-first translation is suboptimal for free-form word problems (GSM8K) and contest math (MATH-500)** where concise `/no_think` CoT (`direct256`) preserves semantic comprehension and outperforms both pure DSL and verbose `/think`.
3. **Stage 2 Direction A — Cross-Modal Neuro-Symbolic Verification (`CM-NSV`)**: Combine concise natural-language CoT (`direct`) with fast symbolic verification (`program`/solver) + targeted cross-modal adjudication ONLY on disagreements, benchmarked strictly against **compute-matched CoT Self-Consistency (`SC@k`)** on a brand-new unseen held-out split. Target: push Qwen3-4B >92% on GSM8K and >95% on Fresh simultaneously!
4. **Stage 2 Direction B — Contest Math Neuro-Symbolic Execution & Budget Scaling (MATH-500 L4–5)**: Test whether extending concise `/no_think` CoT (512–1024 tokens, fixing the 69% truncation wall) and adding **Sandboxed Exact Python/Math Program-of-Thought + Cross-Modal Consensus** dramatically outperforms both `/no_think` direct, `/think` `native1536`, and `SC@k` on brand-new unseen MATH-500 Level 4–5 problems!
