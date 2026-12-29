# Stage 3 reproduction

Use the project root in Windows PowerShell, Python 3.13, and the adjacent Algorithm Lab files. The GPU launcher checks the pinned GGUF and server revision. Use separate session directories on reruns. Archived CPU verification can read gzipped server logs.

## Inputs

Prepare the earlier Stage 1 and Stage 2 splits using their existing replay instructions. Stage 3 uses their public questions to exclude duplicates by ID and normalized text. It uses the frozen Stage 2A scored file to calibrate the router. Download pinned source data using the Stage 1 data builder. The Stage 3 builder reads MathArena AIME 2025 from parquet using PyArrow and downloads the pinned parquet only when missing.

```powershell
python -m stage3.data
python -m stage3.freeze native
python -m stage3.freeze router
python -m stage3.freeze contest
python -m unittest discover -s tests -q
python -m stage3.cache_report
python -m stage3.calibration_audit
python -m stage3.analyze
```

The final command rebuilds logical decisions from recorded draws, checks the complete serial sequence of server-generated and prefetched tokens, then compares accuracy and cost results with the preserved evidence. It requires no model calls. Each public prompt is represented by its request hash. Verify the CSV GPU telemetry and maximum reserved context alongside token counts. Read stage3/client.py and stage3/data.py for imports, prompts and settings.

## Fresh live run

The commands below show the default output layout. Use a separate checkout for fresh live reruns so that the default directories are available. Each phase has an exclusive local server. The console prints counts and lengths without reading answer keys. Sampling and latencies can vary by driver, temperature and cache state.

```powershell
python -m stage3.gpu --ctx 4096 --cache f16 evidence/stage3/cache-f16 stage3.preflight evidence/stage3/cache-f16/draw.jsonl 4096
python -m stage3.gpu --ctx 4096 --cache q8_0 evidence/stage3/cache-q8_0 stage3.preflight evidence/stage3/cache-q8_0/draw.jsonl 4096
python -m stage3.gpu --ctx 4096 --cache q4_0 evidence/stage3/cache-q4_0 stage3.preflight evidence/stage3/cache-q4_0/draw.jsonl 4096
python -m stage3.gpu --thinking evidence/stage3/native-gpu stage3.native
python -m stage3.gpu evidence/stage3/contest-pilot-gpu stage3.contest pilot
python -m stage3.gpu evidence/stage3/contest-gpu stage3.contest
python -m stage3.gpu evidence/stage3/router-gpu stage3.router
python -m stage3.analyze --save
python -m stage3.archive
```

Freeze files in the tracked evidence are needed before inference. For an interrupted run, the draw cache reuses completed identities. Launch a fresh GPU telemetry folder and retain both sessions, since the one-session audit must then be reconciled across restarts.

The sampled AIME labels and public questions are regenerated locally. The archive includes a small observed leaderboard extract. For provenance checks, retrieve the competition table directly from MathArena. See [MathArena](https://matharena.ai/?comp=aime--aime_2025) and the [pinned exam dataset](https://huggingface.co/datasets/MathArena/aime_2025/tree/c94da77eb22bbd6439e62a323bec18493a421302).
