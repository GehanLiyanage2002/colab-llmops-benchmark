# Colab T4 LLMOps Quantization Benchmark Report

_Generated automatically on 2026-12-03 02:04:42 UTC (1 run(s))._

| Engine | Quantization | Model | Concurrency | Peak VRAM (GB) | Throughput (tok/s) | Avg TTFT (ms) | Avg ITL (ms) | SLA Gate |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vllm` | `fp16` | `Qwen/Qwen2.5-3B-Instruct` | 4 | 12.01 | **76.88** | 255.1 | 50.45 | PASS |

## Winner Summary

- **Highest Throughput:** `vllm` / `fp16` (`Qwen/Qwen2.5-3B-Instruct`, c=4) at **76.88 tok/s** (Avg TTFT: 255.1 ms).
- **Lowest Peak VRAM:** `vllm` / `fp16` (`Qwen/Qwen2.5-3B-Instruct`, c=4) using **12.01 GB** (12293 MiB of 15 GB T4 limit).
- **SLA Gate Pass Rate:** 1/1 runs passed configured thresholds.

![Benchmark Comparison Chart](benchmark_chart.png)
