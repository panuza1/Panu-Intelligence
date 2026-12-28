# Translation, correction and diagnostic plan

Extension of [the direct-baseline protocol](SEMANTIC_PROTOCOL.md), locked before the new translator's test. Model development may use previously studied GSM8K items. All new baseline scores are withheld from controller selection. Primary method and GSM8K contrast remain unchanged.

## Language

Use a semicolon-separated set of named mathematical relations and one requested expression introduced by a question mark. For example, `x+y=20;3*x+7*y=92;?y` encodes two linear constraints with a single target. Only numeric literals, named references, arithmetic, a small set of mathematical functions and bounds are supported. There is no general-purpose code execution. No reference answer, historical response, problem ID or private variation enters a translation prompt. The number-only diagnostic is allocated by dataset membership independently.

The compiler performs exact rational substitution, solves remaining affine systems with Gaussian elimination and checks all constraints by substitution. For a single remaining integer objective it intersects upper and lower bounds using floor and ceiling. It rejects infeasibility, underdetermined systems, unsupported functions and unresolved nonlinearities. Arithmetic on known values is permitted, including small powers and exact square roots. A valid solution of an incorrectly translated system can still be wrong.

## Model and policy

One non-thinking call, up to 128 tokens, with a static prompt illustrating the language. Automatically select conceptual hints using public terms about transfers, percentages, time, totals, rates, differences and discrete limits. No answer labels, retrieved solutions or fitting. Measure the initial executable program. Separately evaluate projecting a fractional relaxation up or down for an explicit minimum or maximum number of objects.

Trigger at most one 128-token revision if execution fails, a bare answer omits the calculation, a count looks negative or fractional, an explicit input is missing, or a referenced quantity seems to cancel. For eligible quantities with one unambiguous mention, make two public numerical interventions (±10%) and check if the computed target remains unchanged in both. Skip discontinuous functions and long lists. Unused quantities can be legitimate. Diagnostics are fallible and included with the previous program in a request to correct the relations. No numeric gold or private probe enters revision. Rank lexicographically by execution failure, count/domain warnings, then missing or inactive quantities. Retain the first on ties. This is a one-step controller with no training.

### Planned ablations

- Compare raw program, discrete projection, always accepting the revision *when triggered*, and accepting only lower-penalty revisions. Reuse the same draws.
- Compare the older 96-token one-equation calculator with the model's own right side on the same draw.
- Simulate a cascade. Run the cheaper single equation first. Only if invalid or flagged, charge a separate first-pass translator call (96 + 128 maximum), accepting the new program if the public penalty is smaller. No extra model samples. Report as an offline routing simulation with shared latencies.
- Repeat the previous number-only direct instruction on the 120 new GSM8K items at seed 73 with 96 tokens. This separates response-format effects from allowing normal working. The original prompt and new sampling settings are recorded in source. No additional answer-only calls for other suites.
- Apply exact McNemar tests and 10,000 paired item resamples to the planned GSM8K contrast. Treat other contrasts as descriptive without multiplicity correction. Analyze the second-seed repeat on the same 24 items as the native audit. Also resample mean differences across the six fresh templates to illustrate dependence. No pooling seeds or counting counterfactuals as additional model trials.

## Representation test

In the 48-item fresh suite each explicit numeric literal is unique within a question. The generator chooses three further valid parameter settings with different correct answers per question. Rebind every literal matching a public quantity by its numerical value to the corresponding new value. Leave other literals fixed. Require an exact original answer and three correct parameter changes. This stricter outcome rewards reusable expressions. Constant folding, a value that coincides with an unrelated constant, implicit quantities and rescaling can all affect this proxy. It is not a proof of equivalent semantics. Direct answers have no executable expression to test.

Score the first selected expression only. Retain invalid, truncated and missing responses in denominators. Store public expression candidates, visible answer fields, reasoning presence and character counts, request hashes, caps, server usage and latency. No reasoning traces. Compute method latency from the sum of measured request times. Time local compilation and checking in a separate offline replay. CPU time for evaluation-only probes is excluded. Actual computation differs at equal maximum caps. Do not infer energy or FLOPs.
