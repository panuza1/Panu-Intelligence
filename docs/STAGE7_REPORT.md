# Panu Intelligence | Stage 7 research report

**1 January 2027 · Frozen CPU study and exploratory inference replay**

A correct optimum can hide a bad translation. The archived compiler omitted a purchase constraint and admitted **253 assignments instead of 13** while still returning the correct minimum. On external optimization instances, a direct check of feasible assignments exposed **25** deliberately omitted constraints that an optimum comparison missed. These observations support checking the formulation before trusting a solver result.

[Protocol](../stage7/FREEZE.md) · [Initial results](../evidence/stage7/primary.json) · [Second run](../evidence/stage7/repeat.json) · [GitHub replication](../evidence/stage7/results.json) · [Provenance](STAGE7_RELEASE.md) · [Reproduction and handoff](STAGE7_HANDOFF.md)

## 1. Evidence boundary

All new experiments used CPU execution. They consumed **zero new model calls**. The neural responses are previously recorded Qwen3-4B Q4_K_M outputs from the RTX 3050 Laptop. The live Stage 7 pilot remains pending. No weights, v1.0 files, source prompts or historical scores were changed.

The [strict verification log](../evidence/stage7/audit.txt) covers 42 freeze entries across seven studies, 1,090 rescored decisions, 13 GPU sessions, 1,153 archived calls, 806,989 generated tokens and 20/20 legacy solver agreements. A fresh checkout lacked 12 distinct data files. The published builders, three hash-pinned source datasets and the original Windows CRLF serialization recovered all 12. Missing or modified files now fail strict verification. These checks establish reproducibility of archived evidence, with no independent attestation of the historical run dates.

The [release test log](../evidence/stage7/release-tests.txt) records 75 repository tests and two bounded counting tests, all passing. The [release audit](../evidence/stage7/release-audit.txt) reproduced the archived scores and reference comparison.

| Archived study | Recovered result | Interpretation |
| --- | --- | --- |
| Stage 4B contest | 18/29 reserved thinking and 18/29 direct | No accuracy gain over direct |
| Stage 5A | 59/60 PARC full | Specialized grammar and memory |
| Stage 5B test | 24/32 base, 27/32 guarded | Guarded result is post-hoc |
| Stage 5B fresh | 13/16 for each hybrid arm | No prospective guard advantage |
| Stage 5C | 26/30 | Existing synthetic OOD split |
| Stage 5D | 0/9 for each archived CAS arm | Four-second sandbox and fixed token caps |

Six historical audit commands passed directly after expanding their logs in a disposable clone. Stage 5D replay stopped on `aime25-30`. Its repair prompt copied the installation directory in a SymPy import exception. Linux and Windows produced different strings, changing the request ID. [The compatibility replay](../stage7b/legacy.py) checks the exception prefix, reuses the original recorded string only for matching import failures and still requires exact draw IDs and output fields. The rerun matched 25/25 requests and 27/27 decisions, with five path differences. The [legacy OOD audit](../stage5/ood.py) filters to 19 gold-correct cases for its solver comparison. The broader Stage 6 verifier includes the twentieth case.

## 2. Semantic checks on archived programs

[The checker](../stage7/semantic.py) builds independent constraints from three precisely defined question formats. It compares finite programs by variable declaration order, feasible tuple membership and objective value on every feasible tuple, up to 100,000 candidate points. A mismatch produces a concrete counterexample. This method assumes the reference parse and variable correspondence are correct.

| Split | Covered / total | Equivalent | Different | Invalid |
| --- | ---: | ---: | ---: | ---: |
| Stage 4B finite | 6/24 | 4 | 1 | 1 |
| Stage 5A | 10/60 | 8 | 2 | 0 |
| Stage 5C | 20/30 | 18 | 2 | 0 |

- In `s5test-2-00`, the model omitted the exact 11-batch total. Both optima were 54. The assignment (0, 4, 4, 5) uses 13 batches and reveals the error. The literal 11 also occurred as a coefficient, so a check for missing numbers could pass.
- In `s5test-2-05`, exact equality at 56 admitted 11 assignments. The intended lower bound admitted 266. The checker changed one comparison and required pointwise agreement before accepting the repair. The answer moved from 80 to 74. This turns 59/60 into **60/60 only on a retrospective replay**. The known error influenced the method.
- Two graph-coloring programs failed the semantic test. The restricted repair correctly abstained from changing unrelated constraints. The archived OOD score stayed 26/30.

## 3. External natural language

The [NL4Opt competition](https://proceedings.mlr.press/v220/ramamonjison23a.html) evaluates optimization problem understanding. Here the narrower task is to extract a multiset of numeric limits and directions from each raw document, preserving duplicates and percent signs. The evaluation used the [official generation test data](https://github.com/nl4opt/nl4opt-competition/tree/49f1e0d66b7fdcd33305a7f281c2a7c13f5620ea/generation_data). All 289 documents were eligible and contained 717 numeric limits. The parser saw no answer fields. Development used 99 separate documents.

| Rules | Precision | Recall | Micro F1 | Entire multiset correct |
| --- | ---: | ---: | ---: | ---: |
| Literal at least / at most | 94.00% | 54.67% | 69.14% | 72/289 |
| More explicit phrases | 94.38% | 58.58% | 72.29% | 80/289 |
| Add resource context | 93.94% | 71.41% | **81.14%** | **126/289** |

Context found 512 true pairs among 545 predictions. It missed 205 limits and made 33 extra predictions. Against literal rules it gained 54 exact documents and lost zero. The two-sided exact McNemar p-value was 1.11 × 10⁻¹⁶. Shared templates may weaken the independence assumption. The method met all three pre-set thresholds. Keep it for extracting signed limits. A correct multiset can still bind the wrong variables. This metric excludes coefficient recovery, objective construction and problem solving, so it cannot be compared with official full-formulation scores.

## 4. External optimization and counterexamples

The [OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/mknapinfo.html) study used all 46 eligible mknap2 instances and all 30 mknapcb1 instances. They have 20–100 binary variables and 2–30 resource constraints. Inputs are structured matrices. [The backend](../stage7/ir.py) dispatches single-resource problems within the work bound to exact 0/1 dynamic programming and the remaining packing instances to [SciPy HiGHS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html). It rejects unresolved solver status, fractional selections and inconsistent objectives or dual bounds. LCS and subset counting were checked against small enumerated cases only.

| Reference | Within the initial 15 s per solve | Separate 120 s follow-up |
| --- | ---: | ---: |
| mknap2 listed optima | 46/46 matched | No retry |
| mknapcb1 published best feasible values | 22/30 matched, 8 unresolved | 8/8 matched |

The [Chu–Beasley table](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/mkcbres.txt) gives best feasible values, so matching it alone cannot prove optimality. The [longer solves](../evidence/stage7b/longer.json) are post-hoc. Across both budgets, every first-row projection agreed between DP and HiGHS. Projections are simpler derived instances. An external solver accepting a model says nothing about how accurately a language model would have compiled it.

**Replication.** With the same 15-second cap per solve, the original, second and [public clone](../evidence/stage7/published-cpu.txt) runs completed 68, 67 and 68 of 76 cases respectively. Only `5.100-23` crossed the cutoff in the second run. All three agreed on every jointly completed objective, NL4Opt results and archived replays. The public clone reproduced every field of the initial result ledger except the freeze commit ID. Completion counts remain sensitive to wall time. See the [integer checks](../evidence/stage7/certificates.txt) for validation independent of those timeouts.

**Fault injection.** Remove the first constraint from each instance. The primary run completed all checks on 68/76 cases. In 67 cases a binary assignment satisfied the remaining rows and violated the removed row. Only 42 optima moved. The other 25 changes were invisible to an optimum comparison, or **37.3% of witnessed changes**. For example, SENTO1 kept an optimum of 7,772 even though a relaxed assignment exceeded the removed limit by 4,558 units. All 68 completed negative controls passed. These are injected faults, so the fraction does not estimate natural LLM error rates.

**Exploratory follow-up.** [Feasibility-first checking](../scripts/stage7_separation.py) found 68 witnesses greedily and another seven with a feasibility solve. All 76 negative controls held. [An independent integer verifier](../scripts/check_stage7_separation.py) confirmed the 75 witnesses. For WEISH17 the removed row was redundant. Multiplying the third row by 4/7 and accounting for positive residual coefficients gives an exact upper bound of 13,548/7, below the 2,091 units required for a violation. Across initial and longer runs, 50 optima changed and 25 tied among the 75 proven changes.

## 5. AIME execution failure

On the same nine AIME 2025 items, the ten historical local arms each scored 0/9. The [MathArena reference](https://matharena.ai/?comp=aime--aime_2025) for GPT-5.2 high scored 9/9 in each of four runs. The original pages and all 36 extracted answers matched the archived records. This comparison uses nine unique problems and different compute budgets.

A 117-token Qwen program for item 15 encoded the right count but exhausted its four seconds. [The exploratory counter](../stage7b/counting.py) accepts a limited family of complete counting loops and aggregates equal partial sums by multiplicity. It reads the emitted AST without consulting the problem label or executing the generated code. It accepted one of nine archived PoT proposals. The other eight kept their original outcomes.

The program represented 387,420,489 ordered triples. Dynamic programming used 873,561 weighted updates to obtain 885,735 matches and final answer **735**. A tiled enumeration of all triples confirmed the count. The optimized subprocess took about 149 ms on this CPU, including interpreter startup. That single timing excludes model inference and independent verification. The [paired replay](../evidence/stage7b/aime.json) therefore recovered one answer, **0/9 to 1/9 post-hoc**. The archive was inspected before designing the recognizer. Keep this as a diagnostic until a separate unseen set supports a broader claim.

## Research decision

Retain the signed-limit diagnostic and the use of concrete counterexamples. Keep the experimental repair and timeout recognizer outside the default hybrid route. The most important open test is whether the frozen local model helps bind constraints to variables on independently sourced text. No current evidence establishes self-improvement or general frontier parity.

Related work includes [PAL](https://proceedings.mlr.press/v202/gao23f) on delegating calculation to a runtime and [EquivaMap](https://proceedings.mlr.press/v267/zhai25a.html) on equivalence under variable mappings. Here positional alignment is given. The study does not claim a new general equivalence theorem.
