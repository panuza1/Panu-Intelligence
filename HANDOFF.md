# Panu Intelligence handoff

**Stage 1 Semantic Translation Study COMPLETE, 2026-12-29.** All 2,244 held-out decisions (`evidence/semantic/analysis.json`) and all 1,268 physical calls / 108,264 generated tokens across 5 GPU sessions (`evidence/semantic/hardware.json`, peak 3,054 MiB, 84 °C) are frozen, replay-verified, and documented in [Stage 1 report](docs/SEMANTIC_RESULTS.md) and [research log](RESEARCH_LOG.md). **Stage 2 (Cross-Modal Neuro-Symbolic Verification `CM-NSV` & Contest-Math PoT-CM-NSV) starting next on brand-new unseen splits.**

## Frozen evidence — keep intact

- **RTX campaign (`evidence/rtx/`)**: 2,699 physical calls, 46,325 output tokens, peak 2,956 MiB. Verify with `python -m panu.audit`, `python -m panu.transfer replay`, `python -m panu.telemetry`.
- **Semantic Stage 1 (`evidence/semantic/`)**: Frozen by `base-freeze.json` and `translate-freeze.json` (do NOT modify `semantics/data.py`, `field.py`, `run.py`, `gpu.py`, `solver.py`, `translator.py`, `docs/SEMANTIC_PROTOCOL.md`, `docs/TRANSLATION.md`!). Verify with `python -m semantics.measure` and `python -m semantics.account`.
- **Validated hardware config**: Windows 11, Python 3.13.14, llama.cpp `b13758` (`df263f8d2`), Qwen3-4B Q4_K_M (`../Panu-Algorithm-Lab/runs/llama/Qwen3-4B-Q4_K_M.gguf`, SHA-256 `7485fe6f...`), 37/37 CUDA layers, `-c 2048` (or higher only after preflight VRAM check), `-np 1 -b 256 -ub 128 -t 8 -tb 8 --fit off --no-context-shift`.

## Key Stage 1 findings carrying into Stage 2

1. **DP-NSV (`adaptive`) passed its pre-registered confirmatory GSM8K test**: **74.2% (89/120)** vs **56.7% (68/120)** for the prior equation calculator (**+17.50 pp**, 95% CI `[+8.33, +26.67]`, $p = 0.000753$), beating single-call `program` (+12.50 pp, $p = 0.000275$) and 1-step `diag_adaptive` (+10.00 pp, $p = 0.00183$).
2. **DP-NSV crushed natural-language CoT on Fresh structured constraints/inequalities**: **91.7% (44/48)** vs **68.8% (33/48)** for `direct256` (**+22.92 pp**, $p = 0.00342$, 29 fewer output tokens; `fresh2` `maxint` rides **8/8 vs 1/8**).
3. **Translation vs. Execution Bottleneck Dichotomy**: Concise `/no_think` CoT (`direct256`) beat pure-DSL DP-NSV on GSM8K (**88.3% vs 74.2%**) and MATH-500 (**27.8% vs 5.6%**, where 25/36 truncated and **10/10 = 100%** of untruncated answers were right!), and beat native `/think` `native1536` on the 24-item audit (**70.8% in 2.8s** vs **62.5% in 17.4s**).
4. **Cross-modal consensus precision**: `direct256 == adaptive` achieved **96.6% (84/87)** precision on GSM8K and **100.0% (32/32)** on Fresh, with oracle unions of **92.5%** (GSM8K) and **93.8%** (Fresh).

## Stage 2 plan (new module `stage2/`, brand-new unseen splits)

1. **Study 2A — Cross-Modal Neuro-Symbolic Verification (`CM-NSV`)**: Combine concise `/no_think` CoT with fast exact symbolic verification + targeted cross-modal adjudication on disagreements, compared fairly against **compute-matched CoT Self-Consistency (`SC@3`)** on fresh unseen GSM8K (excluding all 320 previously evaluated items) + fresh unseen constraint/algebra instances.
2. **Study 2B — Contest Math (MATH-500 Level 4–5)**: Unlock the 256-token truncation wall on brand-new unseen MATH-500 L4–5 items (excluding the 36 from Stage 1), comparing concise `/no_think` CoT (640–768 tok) vs `SC@3` vs native `/think` vs **Sandboxed Exact Python Program-of-Thought + Cross-Modal Verification (`PoT-CM-NSV`)**.
