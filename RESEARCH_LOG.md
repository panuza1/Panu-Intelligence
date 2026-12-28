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
