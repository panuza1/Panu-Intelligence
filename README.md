# Panu Intelligence

**Audited Local Neuro-Symbolic Inference on Consumer 4 GB Edge Hardware (`v1.0-stage6-audited`)**

Panu Intelligence investigates how far inference-time algorithms can push a **frozen 4-billion-parameter local model** (**Qwen3-4B Q4_K_M** running 100% locally on an **RTX 3050 Laptop 4 GB VRAM**, `37/37` CUDA offload, `8,192` context `q8_0` KV cache, `llama.cpp b13758`, zero fine-tuning, zero paid APIs) toward frontier exactness on mathematical, combinatorial, and heterogeneous reasoning benchmarks.

- **Unified Technical Paper**: [PAPER.md](PAPER.md)
- **Independent Adversarial Audit (Stage 6)**: [AUDIT_REPORT_STAGE6.md](AUDIT_REPORT_STAGE6.md)
- **Detailed Stage Reports**: [Stage 4B Report](docs/STAGE4B_REPORT.md) · [Stage 5A PARC Report](docs/STAGE5_PARC_REPORT.md) · [Stage 5B–5D Hybrid, OOD & AIME Report](docs/STAGE5_HYBRID_OOD_REPORT.md) · [Stage 1–3 History](HANDOFF.md)

---

## Core Findings (Independently Audited at Commit `09ded93`)

All numbers below are independently verified from raw compressed `llama-server` logs (`1,153` calls, `806,989` generated tokens across 13 GPU sessions, `0` external API calls, peak VRAM `3,451–3,919 MiB` < 4,096 MiB).

| Study & Evaluation Regime | Best Panu Method | Strongest Neural Baseline | Gain & Exact McNemar $p$ | Cost / Speed Ratio | Stage 6 Audit Verdict |
|---|---|---|---|---|---|
| **Stage 5C: Zero-Shot OOD** (`n=30`, 3 unseen families: graph coloring, precedence job scheduling, divisor/totient NT; `UNIFIED_PARC_GBNF` only, zero OOD examples, zero memory cards) | **`parc_cegar_ood` 26/30 (86.7%)** (8/10 graph, **10/10 scheduling**, 8/10 NT) | `direct1024` **3/30 (10.0%)** | **+76.67 pp** (24W/1L, $p = 1.55 \times 10^{-6}$) | **6.17× fewer tok**, **5.67× faster** (3.47 s vs 19.66 s) | **VERIFIED** |
| **Stage 5A: PARC In-Distribution** (`n=60`, 6 families × 10; specialized grammar + CEGAR + compiler Experience Memory) | **`parc_full` 59/60 (98.3%)** (5/6 families 10/10, `vendor_mincost` 9/10) | `reserve_think_2048` **3/60 (5.0%)**; `direct1024` **5/60 (8.3%)**; `fds_repair` **27/60 (45.0%)** | **+93.33 pp** vs thinking ($p = 4.09 \times 10^{-16}$); **+53.33 pp** vs `fds_repair` ($p = 4.66 \times 10^{-10}$) | **28.73× fewer tok**, **27.21× faster** (1.45 s vs 39.38 s) | **PARTIALLY VERIFIED** *(in-distribution `select_grammar` regexes + 0 UNSAT-core triggers)* |
| **Stage 5B: Unified Hybrid (`s5b_test`)** (`n=32`: 16 untouched MATH-500 L3–L5 + 16 paraphrased exact; `Compile-or-Defer GBNF`, no `select_grammar`) | **`parc_hybrid_fast` 24/32 (75.0%)** frozen; **27/32 (84.4%)** *post-hoc guarded* | `direct2048` **14/32 (43.8%)**; `ckpt_think_2048` **13/32 (40.6%)**; `parc_only` **18/32 (56.2%)** | **+31.25 pp** vs `direct2048` ($p = 0.0213$); **+34.38 pp** vs thinking ($p = 0.0266$) | **2.70× fewer tok** vs `direct2048`; **4.78× fewer tok** vs thinking (7.76 s) | **PARTIALLY VERIFIED** *(27/32 is post-hoc; general math memory cues active)* |
| **Stage 5B: Prospective Fresh Check (`s5b_fresh`)** (`n=16`: 8 untouched MATH-500 L3–L5 + 8 paraphrased exact) | **`hybrid_guarded` / `hybrid_base` 13/16 (81.2%)** (**8/8** exact + 5/8 freeform) | `direct2048` **8/16 (50.0%)**; `parc_only` **9/16 (56.2%)** | **+31.25 pp** vs `direct2048` ($p = 0.125$, 6W/1L) | **3.21× fewer tok**, **3.16× faster** (6.64 s vs 20.96 s) | **PARTIALLY VERIFIED** *(0 guard triggers prospectively; 0 regressions)* |
| **Industrial Solver Cross-Check (`HiGHS MILP`)** (`n=20` linear MILPs across `s5_test` + `s5c_ood`) | **PARC B&B == SciPy HiGHS on 20/20 (100%)** (`19/20` match gold) | `scipy.optimize.milp` (C++ HiGHS) | Exact optimal-value parity (`s5test-2-05` Footnote: both solve `=56` model to `80` vs gold `74`) | `6.23 ms` (PARC) vs `3.40 ms` (HiGHS) | **VERIFIED** |

### Explicitly Documented Negative Findings & Boundaries

Scientific honesty requires highlighting where inference-time methods **failed** on frozen Qwen3-4B:

1. **Stage 4B-1 Budgeted-Thinking Token Tax (`n=29` untouched contest items)**: Server-enforced `--reasoning-budget 1536` genuinely rescued native thinking (`reserve2048` **18/29 = 62.1%** vs unrestricted `native2048` **9/29 = 31.0%**, `+31.03 pp`, $p = 0.00391$), **but only tied `/no_think` `direct2048` (18/29 = 62.1%) at 2.18× the token cost** (`1,869.9` vs `856.2` tok, `37.20 s` vs `16.65 s`).
2. **Prose Experience Memory Degradation**: While formal compiler Experience Memory lifted Stage 5A PARC by **+11.67 pp** ($p = 0.0391$, `−7.0` tok), generic mathematical prose heuristics **hurt** competition thinking on Stage 4B-1 (`mem_only_2048` `−3.45 pp`, `mem_reserve2048` `−6.90` to `−10.34 pp`).
3. **AIME 2025 Frontier Gap & Stage 5D `BT-CAS` Failure (`0/9` vs GPT-5.2 `36/36`)**: On 9 untouched AIME 2025 items, **all 7 pure-neural arms** AND **all 3 Stage 5D unconstrained Python/SymPy `BT-CAS` arms** (`pot2048`, `bt_cas_1pass`, `bt_cas_repair`; AIME `[0, 999]` invariant, 4 s timeout, `0` `% 1000` hacks) scored **0/9 (0.0%)** versus **36/36 (100%)** by verified MathArena **GPT-5.2 (high)** ([aime-rescore.json](evidence/stage4b/contest/aime-rescore.json)).
4. **Stage 6 Audit Caveats**: (a) Stages 4B–5 were committed in one post-run commit (`09ded93`) and `data/` is `.gitignore`d (requiring seeded regeneration for clean-clone hash checks); (b) Stage 5A's `98.3%` uses specialized `select_grammar` regexes (mitigated by Stage 5C's zero-regex `86.7%` OOD result); (c) Stage 5B's `27/32 (84.4%)` guarded score is strictly post-hoc on `s5b_test`, distinct from frozen `24/32 (75.0%)` and prospective `s5b_fresh` `13/16 (81.2%)`.

---

## Architecture Overview

```mermaid
flowchart LR
    Q[Math / Optimization Problem] --> H[Stage 1: Compile-or-Defer GBNF\nQwen3-4B Q4_K_M /no_think]
    H -->|DEFER 1 token| N[Stage 2 Fallback:\ndirect2048 / Budgeted Thinking]
    H -->|MODEL: PARC-IR| V[Deterministic Closed-AST Verifier\nfinite_csp / linear_rref / nt_loop]
    V -->|Issues: syntax, domain, UNSAT, missing int| R[1-Step CEGAR Repair\nwithin 512-tok cap]
    R --> G{Semantic Gate\npenalty == 0 + literal & zero-count guards}
    V -->|Clean pass 1| G
    G -->|Pass| OUT[Exact Verified Answer\n~1.3-1.5 s, ~60-69 tok]
    G -->|Fail| N
    N --> OUT2[Neural Answer]
```

- **100% Closed-AST Execution in PARC ([stage5/ir.py](stage5/ir.py))**: Zero `exec()`, zero `eval()`, zero host filesystem/network access.
- **Native GPU GBNF Decoding ([stage5/grammar.py](stage5/grammar.py), [stage5/hybrid.py](stage5/hybrid.py))**: Enforces syntactic grammar at token sampling via `llama.cpp` per-request `"grammar"` (using hyphenated rule identifiers).

---

## Deterministic Verification & Reproduction

### Requirements
- Python 3.11+ (tested on Python 3.13.14), `numpy`, `scipy` (for HiGHS MILP cross-check), `sympy` (for Stage 2/5D sandbox replay).
- Local model (only required for live GPU re-runs, NOT for offline audit): `Qwen3-4B-Q4_K_M.gguf` (SHA-256 `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`) and `llama.cpp` build `b13758` (`df263f8d2`).

### 1. Zero-GPU Offline Stage 6 Audit & Unit Tests (Runs on Any Fresh Clone)

```sh
# Run all 63 unit tests (solvers, GBNF rule validation, CEGAR, UNSAT core, HTTP mock)
python -m unittest discover -s tests -v

# Run independent Stage 6 audit (freezes, all 13 server.log.gz + gpu.csv, raw stats, 20/20 HiGHS parity)
python scripts/verify_stage6_audit.py
```

### 2. Regenerating Seeded Synthetic Benchmarks & Verifying Freeze Hashes

`data/` is `.gitignore`d to avoid redistributing third-party benchmark corpora. Purely synthetic benchmarks regenerate bit-for-bit deterministically and match the committed SHA-256 digests in `freeze.json`:

```sh
# Regenerate Stage 5C OOD (30 unseen problems, zero external data required)
python -m stage5.ood build

# Regenerate Stage 5A PARC (12 dev + 60 test, zero external data required)
python -m stage5.data
```

For benchmarks incorporating public competition datasets (`data/public/math500.jsonl`, `data/public/gsm8k.jsonl`, and official AIME 2025 parquet), place those corpora under `data/public/` and run:

```sh
python -m stage4b.data
python -m stage5.hybrid_data
python -m stage5.hybrid_gates build-fresh
```

Once `data/` is populated (and uncompressed `server.log` extracted from `server.log.gz` if running `verify_session`), all 7 frozen offline replay audits execute with zero LLM calls:

```sh
python -m stage4b.fds_repair audit
python -m stage4b.contest audit --split contest --root evidence/stage4b/contest --verify-hw
python -m stage5.parc audit --split test --verify-hw
python -m stage5.hybrid audit --split test --verify-hw
python -m stage5.hybrid_gates ablate-existing
python -m stage5.hybrid_gates audit-fresh --verify-hw
python -m stage5.ood audit --verify-hw
python -m stage5.bt_cas audit --split contest --verify-hw
```

---

## Repository Layout

| Path | Description |
|---|---|
| `PAPER.md` | Unified v1.0 technical paper consolidating Stages 4B, 5A–5D, and Stage 6 audit |
| `AUDIT_REPORT_STAGE6.md` | Independent adversarial audit report with claim verdicts and `s5test-2-05` footnote |
| `scripts/verify_stage6_audit.py` | Standalone read-only verification script reproducing all Stage 6 checks |
| `stage5/` | Stage 5A PARC (`ir.py`, `grammar.py`, `parc.py`, `data.py`), 5B Hybrid (`hybrid.py`, `hybrid_data.py`, `hybrid_gates.py`), 5C OOD + HiGHS (`ood.py`), 5D AIME `BT-CAS` (`bt_cas.py`) |
| `stage4b/` | Stage 4B-1 budgeted thinking (`contest.py`, `memory.py`, `gpu.py`) & 4B-2 (`fds_repair.py`, `exact_engine.py`, `frontier.py`) |
| `stage2/`, `stage3/`, `stage4/`, `semantics/`, `panu/` | Preserved frozen codebases from earlier research stages |
| `evidence/` | Cryptographically frozen ledgers, `freeze.json` manifests, `gpu.csv`, compressed `server.log.gz`, and analysis JSONs |
| `tests/` | 63 automated unit and integration tests |
| `docs/` | Detailed stage-by-stage technical reports (`STAGE4B_REPORT.md`, `STAGE5_PARC_REPORT.md`, `STAGE5_HYBRID_OOD_REPORT.md`, etc.) |
