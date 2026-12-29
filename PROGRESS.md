# Progress

- 2026-12-28 — Started a standalone research framework. Reviewed literature on test-time compute, self-consistency, Reflexion, limitations of intrinsic self-correction, FunSearch and AlphaEvolve. Confirmed official Qwen3-4B-GGUF and llama.cpp API documentation. Proposed a bounded strategy/controller search with disjoint dev, validation and test splits.
- Environment: Python 3.12.16. No llama-server or nvidia-smi found. Real local LLM and frontier runs remain pending. Do not treat fixture runs as model results.
- Implemented public problem generators and verifiers (Countdown, subset sum, graph coloring, word math), numeric GSM8K import, local HTTP chat adapter, synthetic-only fixture backend, eight budgeted methods, bounded UCB controller, strategy genes, dev/validation policy evolution, row-level resume, frontier prompt export/import, paired bootstrap reports, deterministic CPU witness controls.
- 12 automated tests passed, including actual localhost HTTP mock transport and malformed/over-budget usage checks. No model weights or real remote frontier responses used.
- Completed CLI smoke for all 8 methods on 36 fixture tasks (288 task-method rows), resumed the completed run without duplicating rows, and completed 2 model-proposal fixture evolution rounds. Fixture scores and token counts are artificial.
- Actual deterministic CPU reference on 180 synthetic witness tasks (seed 8199): 179 correct, 1 Countdown timeout under the 2 s/task cap. Subset sum and graph coloring both 60/60; Countdown 59/60.
- Hardened final-answer parsing, numeric formatting and tested a simulated mid-run backend failure. Final suite: 13 passing tests. Added README, research protocol, literature links, evidence and continuation commands.
- Ready for real RTX 3050 pilot. Model weights, Windows execution, GPU memory/throughput and real frontier comparisons are still unverified.

## Local study, 2026-12-29 (Bangkok)

- Recovered the existing Algorithm Lab b13758 CUDA build and verified the 2,497,280,256-byte Q4_K_M against the pinned SHA-256. All 13 inherited tests passed under Windows and Python 3.13.14. Created calibration split seed 6029, one item per cell.
- Added the loopback launcher and 500 ms device sampling. The first startup stopped before inference because default logging omitted layer counts. Enabled the lab's log level 4 and retained the aborted startup record in evidence/rtx/pilot-gpu.
- All 37 layers offloaded, 2,950 MiB sampled peak in the six-problem pilot. Original prompts produced zero FINAL lines (19/24 length stops). A compact answer instruction restored some parseability. Both prompts scored zero on this calibration subset. The separate native-thinking long pilot exhausted 192 tokens six times.
- Pinned the Princeton Game of 24 data and two public GPT-4 logs. Used disjoint ranks 701–720 and 801–820 for three random and three Qwen policy trials. Both retained the default. The decompose hint rose from 0 to 3 solves on dev but fell from 3 to 1 on validation. Qwen repeated a proposal whose changes had no effect in these trials. Decided to test a bounded arithmetic repair with a matched CPU control.
- Frozen Game of 24 at 01:41:08 Bangkok, SHA-256 0aa9a425faaa7a6be883933a6f56f9a7b05267671e998e844efb4104d9aa6acd. Launched the test on the complete 100 puzzles with three paired seeds. Independent rescoring matched 10,500 archived GPT-4 verdicts. The released rerun solved 69 puzzles compared with 74 in the paper. Original classical solver solved 100/100 locally.
- Locked the AIME 2026 stress test at 01:42:58. Preflight of all 30 prompts via llama.cpp template and tokenizer gave a maximum of 431 tokens. A 640-token answer fits within context. Stored the observed MathArena GPT-5.2 (high) leaderboard extract. Offline tuning replay matched all evaluation and policy records, using 248 physical draws for 649 logical requests.
- Added a separate prospective transfer study after seeing the first Game of 24 seed and CPU ceiling. Locked 200 GSM8K items and the arithmetic ablation before GSM8K inference at 01:47:29. The calculator parses a restricted expression tree with exact rational arithmetic. It cannot run generated programs.
- All three Game of 24 seeds finished. Reconstructed 2,800 task-method rows offline and matched the server log's 1,968 draws, 24,818 completion tokens and 37/37 offload. Adaptive gained 1.0 pp over direct with a 0.0 to 2.33 pp interval. Three-group Qwen-guided repair lost 2.0 pp relative to its CPU-only control. Added eight tests, bringing the passing suite to 21.
- AIME 2026 complete. All 30 prompts matched the preflight lengths. Qwen returned 30 numeric answers, two out of the allowed range, zero correct, zero length stops. Replayed the results offline. Published a paired-effects figure and documented observed versus paper scores and budget caveats.

- GSM8K sample complete. Direct 27/200, model equation result 60/200, exact arithmetic on the same equation 111/200. Paired calculator gain 25.5 pp (95% bootstrap 19.5 to 31.5), 52 wins and one loss. All changes involved two parseable candidates.
- Corrected an offline summary comparison for numeric seed keys serialized as strings. Preserved transfer.py.txt and the original freeze. The replacement reader is hash-bound to both. Replayed all 600 logical rows with no new inference and identical serialized metrics.
- Final log audit matched all 2,699 calls and 46,325 completion tokens across seven sessions. Peak sampled memory 2,956 MiB, peak temperature 88 C. No llama-server or sampler left running. Completed docs/LOCAL_RESULTS.md, docs/REPLAY.md and the paired interval figure. No evidence of general frontier parity.

## Semantic translation study, 2026-12-29

- Confirmed the earlier ZIP digest and retained all frozen runtime modules and evidence. Selected unused GSM8K test IDs, harder numeric MATH-500 problems and new parameterized questions for the next study.
- Preflight at 2,048 context with the same GGUF, b13758, batch sizes and 37/37 GPU placement peaked at 3,054 MiB. An old GSM8K item returned separate native reasoning and visible text within 204 generated tokens. Only counts were retained. No evaluation item was used for preflight.

- Locked the public inputs, evaluation keys, audit subset and direct prompts in evidence/semantic/base-freeze.json at 02:07:02 Bangkok. Draws exclude the prior 200 GSM8K items. Added 36 hard numeric MATH-500 and 48 fresh problems across six families, with 144 private input substitutions.
- Built exact rational translation and verification in semantics/solver.py and translator.py. Ten new tests passed. On the earlier development pool, public checks flagged 39 wrong and 32 correct executable expressions, missed 34 wrong expressions and detected 16 unusable ones. A revision must reduce the penalty to displace the incumbent.
- Started the native thinking audit followed by the no-thinking direct and previous equation baselines. Wrote docs/SEMANTIC_PROTOCOL.md and docs/TRANSLATION.md. Scores on new questions stay out of prompt and controller design.

## Stage 1 completion: Dual-Paradigm Neuro-Symbolic Verification (DP-NSV), 2026-12-29

- Audited Codex's completed RTX evidence (`panu.audit`, `panu.transfer replay`, `panu.telemetry`, all 31 tests passing) and identified solver/verifier gaps in `semantics/` prior to freezing `translate-freeze.json`.
- Upgraded `semantics/solver.py` with RREF keeping optimization targets free (fixing intermediate-variable crashes in `minint`/`maxint`), strict inequalities (`<`, `>`), case-insensitive target names, implicit multiplication (`2x`, `2(x+1)`), currency/thousands cleanup, ratio cancellation, 1D exact rational/quadratic solving with constraint filtering, safe sequential SSA updates (`+=`/`-=`/`*=`/`/=`), `fact`/`gcd`/`lcm`, and dangling-variable detection.
- Upgraded `semantics/translator.py` diagnostics (cutting prior-GSM8K false positives from 28.8% to 9.0%, precision 61.0% → 79.2%) and ran strictly disjoint prior-GSM8K dev experiments:
  - Dev-A (n=24, `evidence/semantic/development.json` & `runs/dev_experiments/h1_h2_deva.json`): `old_calc` 54.2% → `program` 66.7% → `diag_adaptive` 75.0%; rejected same-paradigm `alt` (75.0%, 2× tokens) and rejected Execution-Trace Audit H2 (75.0%, sycophantic confirmations); validated Plan-then-Model H1 (79.2%).
  - Blind Dev-B (n=40): `old_calc` 40.0% → `Direct1` 60.0% / `H1+` 60.0% → Dual-Paradigm H3 **67.5%** (4/4 = 100% adjudication accuracy on recoverable disagreements).
  - Blind Dev-C (n=40, production Fast-First DP-NSV): `old_calc` 55.0% → `program` 65.0% → `take_revision` 62.5% → `diag_adaptive` 70.0% → **`adaptive` (DP-NSV) 75.0%** (152.0 mean tok <= 256).
- Locked `evidence/semantic/translate-freeze.json` with zero peeking at held-out inputs/labels and ran full held-out `semantics.run translate` (698 draws, 708.1 s, peak 3,046 MiB, 81 °C).
- Verified all 2,244 decisions offline (`semantics.measure --save`) and all 1,268 physical calls / 108,264 generated tokens across all 5 sessions (`semantics.account --save`, peak 3,054 MiB, 84 °C).
- Held-out results (`docs/SEMANTIC_RESULTS.md`):
  - **GSM8K (120)**: `compact96` 15.8%, `equation` 56.7%, `program` 61.7%, `diag_adaptive` 64.2%, `cascade` 65.0%, **`adaptive` (DP-NSV) 74.2%** (**+17.50 pp vs `equation`**, 95% CI `[+8.33, +26.67]`, $p = 0.000753$; **+10.00 pp vs `diag_adaptive`**, $p = 0.00183$), **`direct256` (concise CoT) 88.3%** (+14.17 pp over pure-DSL DP-NSV).
  - **Fresh 6-family (48, 144 probes)**: `equation` 20.8%, `direct256` 68.8%, `program` 70.8%, `diag_adaptive` 72.9%, **`adaptive` (DP-NSV) 91.7%** (44/48, 0 invalid, 70.8% 4-vector robust; **+22.92 pp over `direct256`**, $p = 0.00342$, 29 fewer output tokens; `fresh2` 8/8 vs 1/8).
  - **MATH-500 L4–5 (36)**: `adaptive` 5.6% vs `direct256` **27.8%** (25/36 hit 256-token cap; **10/10 = 100%** accuracy on untruncated answers!).
  - **Audit (24)**: `native256` 4.2%, `native1536` 62.5% (949.2 tok, 17.4s), `adaptive` 54.2% (152.0 tok, 3.0s), `direct256` **70.8%** (155.0 tok, 2.8s).
  - **Cross-modal consensus precision**: `direct256 == adaptive` was **96.6% (84/87)** on GSM8K and **100.0% (32/32)** on Fresh, with oracle unions of **92.5%** (GSM8K) and **93.8%** (Fresh).
- Proceeding to Stage 2: Cross-Modal Neuro-Symbolic Verification (`CM-NSV`) vs compute-matched Self-Consistency (`SC@k`), plus MATH-500 L4–5 reasoning-budget scaling + sandboxed exact Python Program-of-Thought verification on fresh unseen splits.

## Stage 2 completion: Cross-Modal Neuro-Symbolic Verification & Contest-Math SymPy-PoT, 2026-12-29

- Built new `stage2/` package (`sandbox.py`, `data.py`, `gpu.py`, `cm_nsv.py`, `pot_cm_nsv.py`, `audit.py`) and 6 new unit tests (`tests/test_stage2.py`, total 38 passing tests). Generated strictly disjoint Stage 2 splits in `data/stage2/`: `s2a` (120 brand-new GSM8K + 48 brand-new Fresh, seed 920631), `s2b_dev` (20 unseen MATH-500 L4–5), and `s2b_test` (80 brand-new unseen MATH-500 L4–5: 40 L4 + 40 L5 + 20-item stratified audit).
- Ran Pilot 2B v1 & v2 on `s2b_dev` (n=20): breaking the 256-token cap jumped `cot_direct` to 70.0%; upgraded sandbox to AST-whitelisted SymPy CAS execution (`-E` isolated subprocess, 4s timeout) and dropped echo-prone `pot_verify` override. Pilot 2B v2 achieved **85.0% (17/20; 10/10 MATH-4)** vs `cot_sc3` 80.0% (−461 tokens).
- Cryptographically froze `evidence/stage2a/freeze.json` and `evidence/stage2b/freeze.json` prior to held-out inference.
- Completed **Study 2A** (`evidence/stage2a/`, 168 unseen items, 1,070 calls, 91,351 output tokens, 1,719.5 s, peak 3,044 MiB, 82 °C):
  - Fresh (48): `dp_nsv` **93.8% (45/48, 141.7 tok)** beat `sc3` **75.0% (485.5 tok)** by **+18.75 pp** ($p = 0.0225$, 3.4× fewer tokens) and `direct256` (72.9%) by **+20.83 pp** ($p = 0.0129$).
  - GSM8K (120): `direct256` 87.5%, `sc3` 88.3%, `cm_nsv_no_judge` **87.5%**, while `cm_nsv` dropped to 75.8% (−11.67 pp, $p = 0.000519$) due to 4B DSL judge overriding 2/2 agreeing CoTs (rejected).
  - Combined (168): **`cm_nsv_no_judge` reached 86.9% (146/168)** — highest overall, beating `direct256` (83.3%) and `sc3` (84.5%) with **−28.2% fewer tokens than `sc3`**.
- Completed **Study 2B** (`evidence/stage2b/`, 80 unseen MATH-500 L4–5 + 20-item `native1536` audit, 372 calls, 199,930 output tokens, 3,734.9 s, peak 3,044 MiB, 82 °C):
  - Held-out ALL (80): `pot1` 30.0% → `pot_repair` **38.8% (+8.75 pp, 7W/0L, $p = 0.0156$)** → `cot_direct` (1024) 63.7% → `cot_sc3` 66.2% (1,943 tok) → **`pot_cm_nsv` 68.8% (55/80; 87.5% L4, 50.0% L5 [+10.0 pp over `cot_sc3`], 1,669 tok [−14.1% vs `cot_sc3`])**.
  - Cross-modal consensus `consensus_1` precision: **21/21 (100.0%)** on `s2b_test`; **224/230 (97.4%)** across all Stage 1 & 2 held-out suites (86/86 = **100.0%** on Fresh + MATH-500 L4–5).
  - 20-item `native1536` audit: `native1536` collapsed to **10.0% (2/20, 18/20 truncated, 1,500 tok, 27.8 s)** vs **`pot_cm_nsv` 70.0% (+60.0 pp, 12W/0L, $p = 0.000488$)**, `cot_direct` **65.0% (+55.0 pp, $p = 0.000977$, 2.3× faster)**, `pot_repair` **45.0% (+35.0 pp, $p = 0.0391$, 9.7× faster)**.
- Verified all 38 unit tests, all 4 frozen evidence directories (`evidence/rtx`, `evidence/semantic`, `evidence/stage2a`, `evidence/stage2b` — 5,409 total physical calls, 445,870 generated tokens), and wrote comprehensive report `docs/STAGE2_REPORT.md`. No background GPU servers left running.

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
