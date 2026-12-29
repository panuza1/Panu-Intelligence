# Panu Intelligence handoff

**Stages 4B & 5A–5D Complete, Verified & Committed — 2026-12-29.** Across six cryptographically frozen, hardware-verified RTX 3050 campaigns (`8,192` ctx `q8_0`, `37/37` CUDA offload, peak VRAM `3,451–3,919 MiB` < 4,096 MiB), we built and validated the **Panu Adaptive Reasoning Compiler (`PARC`)**, **`PARC-Hybrid` (`Compile-or-Defer GBNF` + CEGAR Semantic Gate)**, **Zero-Shot OOD Generalization + HiGHS Industrial MILP cross-verification**, **Budgeted Native Thinking (`--reasoning-budget 1536`) 2×2 Factorial**, and **AIME 2025 `BT-CAS`**. Start with:
- [Stage 5A PARC Report](docs/STAGE5_PARC_REPORT.md) (`evidence/stage5/parc/`)
- [Stage 5B–5D Hybrid, OOD, HiGHS & AIME BT-CAS Report](docs/STAGE5_HYBRID_OOD_REPORT.md) (`evidence/stage5b/`, `evidence/stage5c/`, `evidence/stage5d/`)
- [Stage 4B Report](docs/STAGE4B_REPORT.md) (`evidence/stage4b/finite/`, `evidence/stage4b/contest/`)
- [Research Log](RESEARCH_LOG.md) and [Progress Log](PROGRESS.md).

## Stages 4B & 5 Validated Headline Findings (Frozen Qwen3-4B Q4_K_M, RTX 3050 4 GB)

1. **Stage 5A PARC — Validated Incumbent (`evidence/stage5/parc/`, n=60 unseen across 6 diverse families, 420 decisions)**:
   - Monotonic common-random-numbers ablation ladder: `reserve_think_2048` **5.0% (3/60)** | `direct1024` **8.3% (5/60)** | `fds_repair` (Stage 4B-2 incumbent) **45.0% (27/60)** | `parc_raw` **68.3% (41/60)** | `parc_gbnf` **78.3% (47/60)** | `parc_gbnf_cegar` **86.7% (52/60, +5/−0)** | **`parc_full` 98.3% (59/60, +3/−0, 68.6 tok, 1.45 s, 17.7 ms CPU)**.
   - `parc_full` vs `reserve_think_2048`: **+93.33 pp** (57W/1L, $p = 4.09 \times 10^{-16}$, 28.7× fewer tokens, 27.2× faster); vs `direct1024`: **+90.00 pp** ($p = 1.58 \times 10^{-15}$, 12.6× faster); vs `fds_repair`: **+53.33 pp** ($p = 4.66 \times 10^{-10}$); Experience Memory (`parc_full - parc_gbnf_cegar`): **+11.67 pp** ($p = 0.0391$, −7.0 tok). 50/50 exhaustive vs interval-pruned exact matches (2.08× mean node reduction).
2. **Stage 5B `PARC-Hybrid` — Zero-Regex Heterogeneous Routing (`evidence/stage5b/`)**:
   - Frozen `s5b_test` (`n=32`: 16 untouched MATH-500 L3–L5 + 16 paraphrased exact CSP/NT): **`parc_hybrid_fast`** **24/32 (75.0%)** at 386.4 tok / 7.76 s vs `direct2048` 14/32 (43.8%, **+31.25 pp**, $p = 0.0213$, 2.6× faster), `ckpt_think_2048` 13/32 (40.6%, **+34.38 pp**, $p = 0.0266$, 4.7× faster), `parc_only` 18/32 (56.2%, +18.75 pp). **16/16 (100%)** zero-regex paraphrased exact accuracy!
   - Generalizable semantic-gate guards (`stage5/hybrid_gates.py`, `literal_fidelity` + `zero_output_count`): **8/8** on `s5b_dev_v2` (0 regressions), **27/32 (84.4%)** post-hoc on frozen `s5b_test` (3/3 false-accepts caught, 0 routing losses), and **13/16 (81.2%)** on prospective fresh held-out `s5b_fresh` (`8/8 = 100%` exact + `5/8` freeform, 308.6 tok / 6.64 s, +31.25 pp vs `direct2048`).
3. **Stage 5C Zero-Shot OOD & Industrial HiGHS MILP (`evidence/stage5c/ood/`, n=30 unseen across 3 unseen families)**:
   - Strictly frozen PARC (zero OOD examples, zero memory cards, `UNIFIED_PARC_GBNF` only): `direct1024` **3/30 (10.0%)** → `parc_raw_ood` **22/30 (73.3%)** → `parc_gbnf_ood` **25/30 (83.3%, 3W/0L)** → **`parc_cegar_ood` 26/30 (86.7%)** (8/10 graph coloring, **10/10 precedence job scheduling**, 8/10 totient/divisor/Fibonacci NT; **+76.67 pp vs `direct1024`**, $p = 1.55 \times 10^{-6}$, 5.7× faster). Failures split 2/4 DSL/GBNF naming (`sigma` vs `sumdiv`) and 2/4 zero-shot semantic slips (`s5cood-0-05/07`).
   - **HiGHS MILP (`scipy.optimize.milp`) cross-benchmark**: **19/19 (100% exact match)** across `s5_test` `vendor_mincost` (9) + `s5c_ood` `job_scheduling` (10); `PARC B&B = 6.23 ms` vs `HiGHS = 3.40 ms`.
4. **Stage 4B-1 Budgeted Thinking 2×2 Factorial & Stage 5D AIME 2025 `BT-CAS` (`evidence/stage4b/contest/`, `evidence/stage5d/bt_cas/`)**:
   - Server-enforced `--reasoning-budget 1536` validated on 29 untouched contest items: `reserve2048` **18/29 (62.1%)** vs unrestricted `native2048` **9/29 (31.0%)** (**+31.03 pp**, 9W/0L, $p = 0.00391$, −55.5 tok); `ckpt_only_2048` **17/29 (58.6%)** (+27.59 pp, $p = 0.00781$, len stops 20→7).
   - **Honest negative findings**: `reserve2048` only tied `/no_think` `direct2048` (**18/29 = 62.1%** at 856 tok / 16.7 s, 2.2× cheaper); generic prose Experience Memory degraded competition thinking (−3.45 to −10.34 pp); all 7 pure-neural arms AND all 3 Stage 5D unconstrained Python/SymPy `BT-CAS` arms (`pot2048`, `bt_cas_1pass`, `bt_cas_repair`, `0` `%1000` hacks) scored **0/9** on the 9 untouched AIME 2025 problems vs verified **MathArena GPT-5.2 (high) 36/36 (100%)**.

## Exact Offline Replay Commands (Stages 4B & 5)
- `python -m stage4b.fds_repair audit`
- `python -m stage4b.contest audit --split contest --root evidence/stage4b/contest --verify-hw`
- `python -m stage5.parc audit --split test --verify-hw`
- `python -m stage5.hybrid audit --split test --verify-hw`
- `python -m stage5.hybrid_gates ablate-existing` & `python -m stage5.hybrid_gates audit-fresh --verify-hw`
- `python -m stage5.ood audit --verify-hw`
- `python -m stage5.bt_cas audit --split contest --verify-hw`
- `python -m unittest discover -s tests`

## Next Research Frontier (Stage 6)
1. **Expand PARC's Closed GBNF-Constrained IR for Olympiad Discrete Combinatorics**: Support >6 boolean/integer variables (e.g., 12-edge grid coloring / 16-chair DP or bitmask constraints via bounded array/sequence `VEC` syntax in `stage5/ir.py`) and standard mathematical aliases (`sigma`/`phi` alongside `sumdiv`/`totient`), testing whether grammar-constrained closed-IR compilation (rather than unconstrained Python) cracks exact combinatorial AIME items (`aime25-18`, `aime25-25`, `aime25-05`) without touching `exec()`.
2. **Neural-to-HiGHS Hybrid Scaling**: Route larger linear MILPs (>6 variables or wider domains where B&B exceeds `MAX_NODES`) directly from PARC-IR into `scipy.optimize.milp` (HiGHS), unlocking 20–100 variable industrial optimization on frozen 4B local models.

---

**Stage 4 underway from cd33c36.** Real near-7,000-token scheduling inputs fit at 8,192 context with 37/37 CUDA and 3,543 MiB peak. The completed native audit scored 1/6 at 2,048 output tokens and 1/4 at 6,144, with eight length stops across ten requests. Recursive decomposition and finite-model studies use new frozen splits in `data/stage4`. See [report](docs/STAGE4_REPORT.md), [replay](docs/STAGE4_REPLAY.md), [graph experiment](docs/STAGE4_SEARCH.md) and [resource search](docs/STAGE4_RESOURCE.md).

**Stage 3 complete, 2026-12-29.** The final campaign made 568 local requests and replayed 900 primary decisions. The 8,192-token preflight retained 37/37 CUDA offload at 3,540 MiB with q8_0 and 3,252 MiB with q4_0. Start with the [Stage 3 report](docs/STAGE3_REPORT.md), [replay guide](docs/STAGE3_REPLAY.md), [progress](PROGRESS.md) and [research log](RESEARCH_LOG.md).

**Stage 1 & Stage 2 Research Complete, Verified & Committed — 2026-12-29.** Across four frozen, independently replay- and hardware-verified local RTX 3050 campaigns (`5,409` physical calls, `445,870` generated tokens, `8,482.9 s`, peak `3,054 MiB` / 4,096 MiB, `37/37` CUDA layers), we developed and validated **Dual-Paradigm Neuro-Symbolic Verification (`DP-NSV`)** and **Zero-Judge Cross-Modal Neuro-Symbolic Verification (`CM-NSV` / `PoT-CM-NSV` with AST-Sandboxed SymPy CAS)**. Start with the [Stage 2 Comprehensive Report](docs/STAGE2_REPORT.md), [Stage 1 Report](docs/SEMANTIC_RESULTS.md), [RTX Report](docs/LOCAL_RESULTS.md), [Research Log](RESEARCH_LOG.md), and [Progress Log](PROGRESS.md).

## Keep all frozen evidence intact

- Stage 3 routing and contest studies completed. Static routing reached 60/72 at 123 tokens per item, matching the 0.88 gate at 183. Focused correction had no net gain. Contest direct solved 13/32, interactive 11/32 and tool withheld 12/32. The matched-cap thinking reserve produced one correct answer against zero for unrestricted native mode. At a matched 3,072-token ceiling direct solved 3/6 and native 2/6. The frontier trace audit verified 48/48 correct GPT-5.2 responses on the same twelve AIME items, where the best local arm solved 2/12. Replay with `python -m stage3.analyze`, `python -m stage3.online_audit` and `python -m stage3.reserve replay`.

All four campaigns are cryptographically hash-bound and pass offline verification with zero model calls:
1. **RTX baseline (`evidence/rtx/`)**: `python -m panu.audit`, `python -m panu.transfer replay`, `python -m panu.telemetry` (2,699 calls, 46,325 out tok, peak 2,956 MiB).
2. **Stage 1 Semantic Translation (`evidence/semantic/`)**: `python -m semantics.measure`, `python -m semantics.account` (1,268 calls, 108,264 out tok, 2,244 verified decisions, peak 3,054 MiB). Do NOT modify files hashed in `base-freeze.json` or `translate-freeze.json`.
3. **Stage 2A Cross-Modal vs SC@3 (`evidence/stage2a/`)**: `python -m stage2.audit --only 2a` (1,070 calls, 91,351 out tok, peak 3,044 MiB). Do NOT modify files hashed in `evidence/stage2a/freeze.json`.
4. **Stage 2B Contest Math MATH-500 L4–5 (`evidence/stage2b/`)**: `python -m stage2.audit --only 2b` (372 calls, 199,930 out tok, peak 3,044 MiB). Do NOT modify files hashed in `evidence/stage2b/freeze.json`.
5. **Unit tests**: `python -m unittest discover -s tests` (38/38 passing in ~3s).
6. **Hardware config**: Windows 11, Python 3.13.14, llama.cpp `b13758` (`df263f8d2`), Qwen3-4B Q4_K_M (`../Panu-Algorithm-Lab/runs/llama/Qwen3-4B-Q4_K_M.gguf`, SHA-256 `7485fe6f...`), `37/37` CUDA layers, `-c 2048 -np 1 -b 256 -ub 128 -t 8 -tb 8 --fit off --no-context-shift`. Zero servers left running.

## Headline validated findings

- **Universal Cross-Modal Consensus Precision:** Whenever `/no_think` CoT and independent exact symbolic/SymPy execution agreed on Pass 1, precision was **224/230 (97.4%)** across all held-out suites — including **86/86 (100.0%)** on Fresh constraints and MATH-500 Level 4–5!
- **Fresh 6-Family Constraint & Integer-Optimization Suites:**
  - Stage 1 (n=48): `dp_nsv` **91.7%** vs `direct256` 68.8% (**+22.92 pp**, $p = 0.00342$, 29 fewer tok) and `equation` 20.8% (**+70.83 pp**, $p = 1.08 \times 10^{-9}$).
  - Stage 2A (n=48 new): `dp_nsv` **93.8% (45/48, 141.7 tok)** beat **3-sample CoT `SC@3` (75.0%, 485.5 tok)** by **+18.75 pp** ($p = 0.0225$, **3.4× fewer tokens**).
- **GSM8K Word Problems:**
  - Stage 1 (n=120): `dp_nsv` **74.2%** beat prior calculator `equation` 56.7% (**+17.50 pp**, $p = 0.000753$); concise `/no_think` CoT `direct256` reached **88.3%**.
  - Stage 2A (n=168 combined = 120 new GSM8K + 48 new Fresh): **Zero-Judge Cross-Modal Voting (`cm_nsv_no_judge`)** achieved the highest combined score **86.9% (146/168)** — beating `direct256` (83.3%) and `sc3` (84.5%) with **−28.2% fewer tokens than `sc3`**. Adding a 4B DSL judge (`cm_judge`) hurt GSM8K by **−11.67 pp** ($p = 0.000519$) by overriding 2/2 agreeing CoTs (**rejected**).
- **Hard Contest Math — MATH-500 Level 4–5 (`evidence/stage2b/`, n=80 new: 40 L4 + 40 L5):**
  - Execution-feedback repair on AST-sandboxed SymPy/Python (`pot_repair` vs `pot1`): **+8.75 pp (7W/0L, $p = 0.0156$)** overall; **+15.0 pp (6W/0L, $p = 0.0312$)** on Level 4 (3.46 s/item).
  - **`pot_cm_nsv` (Zero-Judge SymPy-PoT + CoT-1024 Cross-Modal Verification)**: **68.8% (55/80)** overall — **87.5% on Level 4**, **50.0% on Level 5 (+10.0 pp over `cot_sc3`'s 40.0%)**, cutting invalid outputs to 5 while saving **14.1% tokens (−274 tok/item)** vs `cot_sc3`. Prealgebra **11/11 (100%)**, Precalculus **2/2 (100%)**, Algebra **20/22 (90.9%)**.
  - **20-item Native `/think` Audit (`s2b_audit`)**: Qwen3-4B's native `/think` (`native1536`) collapsed to **10.0% (2/20, 18/20 truncated, 1,500 tok, 27.8 s)** under 2,048-token edge context, whereas **`pot_cm_nsv` scored 70.0% (+60.0 pp, 12W/0L, $p = 0.000488$)** at matched compute, `cot_direct` scored **65.0% (+55.0 pp, 2.3× faster)**, and `pot_repair` scored **45.0% (+35.0 pp, 9.7× faster)**.

## Exact continuation plan (Stage 3 — new module `stage3/`, brand-new unseen splits)

Exclude the 440 prior GSM8K IDs (879 remain before deduplication in `data/public/gsm8k.jsonl`) or the 136 seen MATH-500 items (364 untouched remain in `data/public/math500.jsonl`).

1. **Interactive Step-Level REPL-in-the-Loop (`<<sympy>>` interleaved CoT) for Intermediate Algebra & AIME-level problems:** Study 2B's main remaining bottleneck was Intermediate Algebra (**2/14 = 14.3%**, where long algebraic derivations truncated at 1,024 tokens). Letting concise `/no_think` CoT call our sandboxed SymPy executor inline mid-derivation (stopping at `</exec>`, injecting exact output, continuing) should eliminate algebraic prose bloat and unlock AIME-class problems.
2. **4 GB VRAM KV-Cache Quantization Preflight (`-c 4096 -ctk q8_0 -ctv q8_0`):** Test whether quantized KV cache fits 4,096 context with 37/37 GPU offload under 4 GB VRAM, enabling fair comparison of longer `/think` (`native3072`) vs interleaved REPL CoT.
3. **Constraint-Complexity Adaptive Router:** Route explicitly constrained inequality/multi-equation tasks directly to `dp_nsv` priority while keeping `cm_nsv_no_judge` CoT-majority priority for open linguistic word problems, targeting >90% GSM8K and >95% Fresh simultaneously at ~180 mean tokens.

## Next study boundary

Use new held-out items for any confirmatory result. Compare constrained tool syntax on hard algebra against the original interleaving at a common cap. Measure long-context task accuracy separately from the 8,192-token memory preflight. The held-out comparison supports static routing for the tested question mixture, with confidence useful for reporting risk and no established benefit from extra routing calls.
