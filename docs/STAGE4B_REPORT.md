# Stage 4B Research Report: Budgeted Native Thinking, Combinatorial Repair (`FDS-Repair`), and AIME Frontier-Gap Diagnosis

## 1. Executive Summary

Stage 4B ran two strictly disjoint, cryptographically frozen confirmatory studies on frozen **Qwen3-4B Q4_K_M** (RTX 3050 Laptop 4 GB VRAM, 32 GB RAM, `llama.cpp b13758` / `df263f8d2`, `37/37` CUDA layers, `8,192` context with `q8_0` KV cache):

1. **Study 4B-2 (`evidence/stage4b/finite/`, n=24 unseen combinatorial problems across 4 families)**:
   - Validated **Finite-Domain Semantic Repair (`fds_repair`)** at **17/24 (70.8%)** in **98.8 tokens / 1.99 s** vs `direct2048` **1/24 (4.2%)** (+66.67 pp, $p = 3.05 \times 10^{-5}$, 13.8× faster) and `reserve_think_2048` **2/24 (8.3%)** (+62.50 pp, $p = 0.000275$, 19.4× faster).
   - Diagnosed all 7 remaining failures (5/7 `mod` vs `%`, 1/7 `expr; MIN`, 1/7 contradictory constraints), directly motivating Stage 5 **PARC** (which later lifted held-out accuracy across 6 families to **59/60 = 98.3%**).
2. **Study 4B-1 (`evidence/stage4b/contest/`, n=29 brand-new untouched contest problems: 9 AIME 2025 + 6 MATH-5 + 2 MATH-4 + 12 MATH-3)**:
   - Isolated real server-enforced `--reasoning-budget 1536`, `<250-word` visible Checkpoint Prompt, and label-free Experience Memory in a **matched-seed 2×2 factorial design** (`contest1536.jsonl`).
   - **Confirmed positive finding**: Server-enforced `--reasoning-budget 1536` rescued native thinking by **+31.03 pp** (`reserve2048` **18/29 = 62.1%** vs unrestricted `native2048` **9/29 = 31.0%**, 9W/0L, 95% CI `[+13.8, +48.3]`, **$p = 0.00391$**, −55.5 fewer tokens); `ckpt_only_2048` achieved **17/29 (58.6%)** (+27.59 pp vs `native2048`, 8W/0L, **$p = 0.00781$**, −149.2 fewer tokens, cutting length stops from 20/29 to 7/29).
   - **Confirmed negative findings**:
     1. Budgeted thinking at 2,048 cap only **tied** single-pass `/no_think` `direct2048` (**18/29 = 62.1%** at **856.2 tokens / 16.7 s** — 2.2× cheaper than `reserve2048` at 1,869.9 tokens / 37.2 s).
     2. Generic prose Experience Memory **degraded** free-form competition thinking (`mem_only_2048` −3.45 pp vs `reserve2048`; `mem_reserve2048` −6.90 pp vs `ckpt_only_2048` and −10.34 pp vs `reserve2048`), contrasting sharply with PARC's formal compiler Experience Memory (+11.67 pp, $p = 0.0391$).
     3. All 7 pure-neural arms scored **0/9 (0.0%)** on the 9 untouched AIME 2025 problems versus **36/36 (100.0%)** by verified **MathArena GPT-5.2 (high)** (`evidence/stage4b/contest/aime-rescore.json`).

---

## 2. Study 4B-2: Combinatorial Semantic Compilation (`FDS-Repair`, n=24)

Frozen in `evidence/stage4b/finite/freeze.json`, evaluated across 4 unseen families × 6 (`finite0` linear count, `finite1` modular count, `finite2` vendor min-cost, `finite3` nonlinear quadratic allocation):

| Arm (8,192 ctx `q8_0`) | Accuracy (`n=24`) | `finite0` | `finite1` | `finite2` | `finite3` | Mean Out Tok | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `direct2048` (`/no_think`, cap 2048) | 1 / 24 (4.2%) | 0/6 | 0/6 | 1/6 | 0/6 | 1,410.1 | 27.41 s |
| `reserve_think_2048` (`--budget 1536`, cap 2048) | 2 / 24 (8.3%) | 0/6 | 0/6 | 2/6 | 0/6 | 1,956.8 | 38.57 s |
| `finite_1shot` (cap 512) | 16 / 24 (66.7%) | **6/6** | 1/6 | 3/6 | **6/6** | **73.5** | **1.48 s** |
| **`fds_repair`** (+ Degenerate-Domain Guard & 1-step repair) | **17 / 24 (70.8%)** | **6/6** | 1/6 | **4/6** | **6/6** | 98.8 | 1.99 s |

- `fds_repair` vs `direct2048`: **+66.67 pp** (16W/0L, 95% CI `[+45.8, +83.3]`, $p = 3.05 \times 10^{-5}$, −1,311.3 tok, 13.8× faster).
- `fds_repair` vs `reserve_think_2048`: **+62.50 pp** (16W/1L, 95% CI `[+37.5, +83.3]`, $p = 0.000275$, −1,858.0 tok, 19.4× faster).
- Exhaustive vs interval-pruned equivalence verified with **0 mismatches** across all 24 items.

---

## 3. Study 4B-1: Dev Exploration (`dev_hard`, n=12) & Held-Out Confirmatory Test (`contest`, n=29)

### 3.1 Dev Exploration (`runs/stage4b_pilot2/`, 6 prior AIME + 6 prior MATH-5 failures)
- Discovered that `llama-server.exe b13758` ignores per-request JSON `reasoning_budget` and enforces budgets exclusively via CLI startup flags `--reasoning-budget` and `--reasoning-budget-message`.
- Rejected zero-lift multi-call search arms early on dev (`cct4096`: 5/12 at 3,874 tok; `sd_sc3`: 5/12 at 5,993 tok; `reserve4096`: 3/12 at 3,914 tok; `ckpt_only_4096` / `mem_reserve4096`: 6/12 at 3,663–3,790 tok with 6/12 length stops).
- On `dev_hard`, `ckpt_only_2048` peaked at **7/12 (58.3%)** (2/6 AIME + 5/6 MATH-5, 1/12 len stop) vs `native2048` 0/12 ($p = 0.0156$), `reserve2048` 3/12, and `direct2048` 4/12.

### 3.2 Held-Out Confirmatory Results (`evidence/stage4b/contest/`, n=29 Brand-New Items)

| Arm (Matched 2,048 Cap, 8,192 ctx `q8_0`) | Total (`n=29`) | AIME (`n=9`) | MATH-5 (`n=6`) | MATH-4 (`n=2`) | MATH-3 (`n=12`) | Len Stops | Mean Out Tok | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `native2048` (unrestricted `/think`) | 9 / 29 (31.0%) | 0/9 | 1/6 | 0/2 | 8/12 | 20 / 29 | 1,925.4 | 37.7 s |
| `sc3_2048` (`3×682` `/no_think`) | 14 / 29 (48.3%) | 0/9 | 3/6 | 2/2 | 9/12 | 38 | 1,508.1 | 28.6 s |
| `mem_reserve2048` (`--budget 1536` + Ckpt + Mem) | 15 / 29 (51.7%) | 0/9 | 2/6 | 1/2 | **12/12** | 10 / 29 | 1,791.3 | 36.0 s |
| `mem_only_2048` (`--budget 1536` + Mem) | 17 / 29 (58.6%) | 0/9 | 3/6 | **2/2** | **12/12** | 10 / 29 | 1,861.7 | 37.1 s |
| `ckpt_only_2048` (`--budget 1536` + `<250w` Ckpt) | 17 / 29 (58.6%) | 0/9 | **5/6** | 1/2 | 11/12 | **7 / 29** | 1,776.2 | 35.4 s |
| **`reserve2048`** (`--budget 1536`, generic prompt) | **18 / 29 (62.1%)** | 0/9 | 4/6 | **2/2** | **12/12** | 10 / 29 | 1,869.9 | 37.2 s |
| **`direct2048`** (`/no_think`, cap 2048) | **18 / 29 (62.1%)** | 0/9 | **5/6** | **2/2** | 11/12 | **4 / 29** | **856.2** | **16.7 s** |
| **Verified GPT-5.2 (high)** (`aime-rescore.json`) | — | **36/36 (100%)** | — | — | — | — | — | — |

### 3.3 Matched-Budget Paired Contrasts (`contest`, n=29)
- **Reasoning-Budget Enforcement**:
  - `reserve2048 - native2048`: **+31.03 pp** (9W/0L, 95% CI `[+13.8, +48.3]`, **$p = 0.00391$**, −55.5 tok).
  - `ckpt_only_2048 - native2048`: **+27.59 pp** (8W/0L, 95% CI `[+13.8, +44.8]`, **$p = 0.00781$**, −149.2 tok).
- **Checkpoint Prompt Effect**:
  - `ckpt_only_2048 - reserve2048`: −3.45 pp (1W/2L, $p = 1.0$, −93.7 tok, length stops 10 → 7; +16.7 pp on MATH-5 `5/6` vs `4/6`).
- **Experience Memory Effect (Negative on Free-Form Competition Math)**:
  - `mem_only_2048 - reserve2048`: −3.45 pp (0W/1L, $p = 1.0$).
  - `mem_reserve2048 - ckpt_only_2048`: −6.90 pp (1W/3L, $p = 0.625$; −50.0 pp on MATH-5 `2/6` vs `5/6`).
- **Budgeted Thinking vs Non-Thinking Direct**:
  - `reserve2048 - direct2048`: +0.00 pp (1W/1L, $p = 1.0$, **+1,013.7 tok**, +20.5 s).

---

## 4. Diagnosis of Remaining AIME 2025 Reasoning Failures (`0/9` vs GPT-5.2 `36/36`)

Post-hoc inspection of all 9 untouched AIME 2025 items (`aime25-02, 07, 12, 15, 18, 20, 25, 27, 30`) revealed two distinct structural failure modes:
1. **Incomplete Olympiad Derivation / Horizon Overflow (6/9 items: `aime25-02, 07, 12, 15, 27, 30`)**: Even after 1,536 thinking tokens + 512 visible tokens, Qwen3-4B hit `finish=length` on 6/9 items (`ckpt_only_2048`) and 8/9 (`reserve2048`) because multi-step Olympiad algebra/geometry/inequality chains did not converge within 1,536 tokens.
2. **Exact Finite Combinatorial / Number-Theory Counting Errors (3/9 items: `aime25-18`, `aime25-25`, `aime25-15`)**: Problems such as coloring 12 edges of a 2×2 grid (`2^12 = 4,096` states, gold `82`, model guessed `24/48/12`) or counting 8-person seatings in 16 chairs (`C(16,8) = 12,870` states, gold `907`, model guessed `270/1616`) fail pure neural CoT because 4B models cannot reliably enumerate thousands of constrained discrete states in prose — whereas symbolic/programmatic compilation solves exact discrete structures trivially if the IR supports >6 boolean/combinatorial variables or dynamic programming.

---

## 5. Hardware Verification Summary (`evidence/stage4b/contest/analysis.json`)

All three held-out GPU sessions passed exact token-by-token server-log and `nvidia-smi` verification at `8,192` context (`q8_0`, `37/37` CUDA offload):
- `nt-gpu`: 99 calls, 61,937 output tokens, 53.31 tok/s median, peak VRAM 3,588 MiB, peak 84 °C, SHA-256 `7652be7b...`.
- `unr-gpu`: 29 calls, 55,836 output tokens, 51.48 tok/s median, peak VRAM 3,555 MiB, peak 82 °C, SHA-256 `25709c92...`.
- `contest1536-gpu`: 116 calls, 211,671 output tokens, 50.67 tok/s median, peak VRAM 3,919 MiB (< 4,096 MiB), peak 85 °C, SHA-256 `237e1735...`.
