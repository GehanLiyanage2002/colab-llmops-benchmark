# Colab T4 LLMOps Quantization Benchmark Report

_Generated automatically on 2026-12-03 04:57:57 UTC (1 run(s))._

| Engine | Quantization | Model | Concurrency | Peak VRAM (GB) | Throughput (tok/s) | Avg TTFT (ms) | Avg ITL (ms) | SLA Gate |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vllm` | `fp16` | `Qwen/Qwen2.5-3B-Instruct` | 4 | 11.31 | **47.80** | 5660.1 | 48.55 | PASS |

## Winner Summary

- **Highest Throughput:** `vllm` / `fp16` (`Qwen/Qwen2.5-3B-Instruct`, c=4) at **47.80 tok/s** (Avg TTFT: 5660.1 ms).
- **Lowest Peak VRAM:** `vllm` / `fp16` (`Qwen/Qwen2.5-3B-Instruct`, c=4) using **11.31 GB** (11577 MiB of 15 GB T4 limit).
- **SLA Gate Pass Rate:** 1/1 runs passed configured thresholds.

![Benchmark Comparison Chart](benchmark_chart.png)
