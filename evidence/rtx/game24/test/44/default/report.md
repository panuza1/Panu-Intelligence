# Benchmark report

Source: **local-llm**
Model: **qwen3-4b**
Dataset SHA256: `6f488b1cac43fc3621443268ea95e72b2560896652d98a658418317c42941945`

| Method | Accuracy | N | Output tokens/problem | Input tokens/problem | Calls/problem | Latency s/problem |
|---|---:|---:|---:|---:|---:|---:|
| long | 3.0% | 100 | 11.98 | 87.01 | 1.00 | 0.24 |
| direct | 3.0% | 100 | 11.98 | 87.01 | 1.00 | 0.24 |
| no_repair | 6.0% | 100 | 35.04 | 254.92 | 2.93 | 0.69 |
| verified | 6.0% | 100 | 36.07 | 261.03 | 3.00 | 0.71 |
| adaptive | 4.0% | 100 | 35.04 | 307.04 | 2.93 | 0.72 |
| no_verify | 3.0% | 100 | 26.92 | 214.19 | 2.26 | 0.56 |
| majority | 3.0% | 100 | 36.07 | 261.03 | 3.00 | 0.71 |

See summary.json for per-family, difficulty and latency metrics. Token caps are completion-token caps, and input tokens and runtime are measured separately.
