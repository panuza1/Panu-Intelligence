# Benchmark report

Source: **local-llm**
Model: **qwen3-4b**
Dataset SHA256: `6f488b1cac43fc3621443268ea95e72b2560896652d98a658418317c42941945`

| Method | Accuracy | N | Output tokens/problem | Input tokens/problem | Calls/problem | Latency s/problem |
|---|---:|---:|---:|---:|---:|---:|
| adaptive | 3.0% | 100 | 35.05 | 308.50 | 2.94 | 0.75 |
| verified | 4.0% | 100 | 35.85 | 261.03 | 3.00 | 0.72 |
| majority | 3.0% | 100 | 35.85 | 261.03 | 3.00 | 0.72 |
| direct | 3.0% | 100 | 11.92 | 87.01 | 1.00 | 0.26 |
| no_repair | 4.0% | 100 | 34.82 | 254.93 | 2.93 | 0.70 |
| no_verify | 3.0% | 100 | 27.22 | 217.76 | 2.30 | 0.58 |
| long | 3.0% | 100 | 11.92 | 87.01 | 1.00 | 0.26 |

See summary.json for per-family, difficulty and latency metrics. Token caps are completion-token caps, and input tokens and runtime are measured separately.
