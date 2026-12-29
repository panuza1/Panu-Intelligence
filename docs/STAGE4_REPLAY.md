# Stage 4 reproduction

Start from the project root in Windows PowerShell. Use the local Algorithm Lab weights and pinned llama.cpp build from Stage 3. Rebuild prior public splits with the earlier replay instructions when needed. The Stage 4 data builder uses the pinned local MATH-500 and AIME files. The AIME parquet import requires PyArrow. The other analysis code uses Python's standard library.

## Offline checks

```powershell
python -m stage4.data
python -m stage4.finite_study prepare
python -m unittest discover -s tests -q
python -m stage3.analyze
python -m stage4.audit
python -m stage4.finite_study score
python -m stage4.resource_study
python -m stage4.allocation
```

Input and strategy digests are checked before scoring. Model ledgers record request identity, return reasons, completion and cached prompt processing, and elapsed time. The graph steps require visible user-requested mathematical work. Hidden reasoning text is not stored. The numeric answer key is used only during scoring and development selection. Compressed server logs can reconstruct the ordered sequence of every physical prompt and decode token count. GPU samples are whole-device observations.

The optional frontier command fetches archived MathArena responses for the selected AIME items and independently compares the last boxed answer against the pinned numeric label. The saved records retain URLs and digests rather than copying published solutions. `python -m stage4.frontier` is the only routine check that needs third-party trace access once datasets are present.

## Fresh live runs

Use clean evidence destinations for each phase, and run one loopback GPU server at a time. The frozen configurations assume 8,192 context, q8_0 cache and 37/37 offload. The exact commands are also recorded in each session metadata file. Development selection reads only the four development items. Freeze the selected strategy before the test run.

```powershell
python -m stage3.gpu --ctx 8192 evidence/stage4/long-real-gpu stage4.stress
python -m stage3.gpu --ctx 8192 --thinking evidence/stage4/native-gpu stage4.baseline
python -m stage3.gpu --ctx 8192 evidence/stage4/dev-gpu stage4.experiment dev
python -m stage4.experiment select
python -m stage4.experiment freeze-test
python -m stage3.gpu --ctx 8192 evidence/stage4/test-gpu stage4.experiment test
python -m stage3.gpu --ctx 8192 evidence/stage4/finite-gpu stage4.finite_study run
python -m stage4.audit --archive
python -m stage4.finite_study score
```

Start with the committed initial and development configuration records. If live replay produces a different development winner, rerun the selection and test freeze in a separate copy. Completed physical draws replay by request hash. An interrupted phase may reuse the ledger with a fresh telemetry directory, while the split telemetry needs separate accounting. The default audit assumes a complete session per phase. No earlier Stage 1–3 replay is modified.
