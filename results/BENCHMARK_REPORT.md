# Colab T4 LLMOps Quantization Benchmark Report

_Generated automatically on 2026-12-03 07:12:23 UTC (1 run(s))._

| Engine | Quantization | Model | Concurrency | Peak VRAM (GB) | Throughput (tok/s) | Avg TTFT (ms) | Avg ITL (ms) | SLA Gate |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vllm` | `fp16` | `Qwen/Qwen2.5-3B-Instruct` | 4 | 11.32 | **52.97** | 417.5 | 73.33 | PASS |

## Winner Summary

- **Highest Throughput:** `vllm` / `fp16` (`Qwen/Qwen2.5-3B-Instruct`, c=4) at **52.97 tok/s** (Avg TTFT: 417.5 ms).
- **Lowest Peak VRAM:** `vllm` / `fp16` (`Qwen/Qwen2.5-3B-Instruct`, c=4) using **11.32 GB** (11591 MiB of 15 GB T4 limit).
- **SLA Gate Pass Rate:** 1/1 runs passed configured thresholds.

![Benchmark Comparison Chart](benchmark_chart.png)
