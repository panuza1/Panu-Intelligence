# Benchmark report

Source: **local-llm**
Model: **qwen3-4b**
Dataset SHA256: `6f488b1cac43fc3621443268ea95e72b2560896652d98a658418317c42941945`

| Method | Accuracy | N | Output tokens/problem | Input tokens/problem | Calls/problem | Latency s/problem |
|---|---:|---:|---:|---:|---:|---:|
| no_repair | 6.0% | 100 | 34.94 | 254.05 | 2.92 | 0.70 |
| adaptive | 5.0% | 100 | 35.00 | 306.39 | 2.93 | 0.74 |
| verified | 6.0% | 100 | 36.10 | 261.03 | 3.00 | 0.73 |
| long | 3.0% | 100 | 12.06 | 87.01 | 1.00 | 0.27 |
| no_verify | 3.0% | 100 | 26.97 | 214.23 | 2.26 | 0.58 |
| direct | 3.0% | 100 | 12.06 | 87.01 | 1.00 | 0.27 |
| majority | 2.0% | 100 | 36.10 | 261.03 | 3.00 | 0.73 |

See summary.json for per-family, difficulty and latency metrics. Token caps are completion-token caps, and input tokens and runtime are measured separately.
