<div align="center">

# Colab LLMOps Benchmark

**Production-grade LLMOps & Quantization Benchmarking Pipeline on Free Google Colab NVIDIA T4 GPUs**

Deploy **vLLM** and **SGLang** (`FP16`, `AWQ 4-bit`, `GPTQ 4-bit`, plus gated **Llama 3**) on ephemeral T4 (`sm75`) GPUs, expose inference and GPU telemetry over **Cloudflare Quick Tunnels**, and automate load testing, **SLA quality gates**, reporting, and **Prometheus + Grafana** observability via **GitHub Actions**.

[![Benchmark Workflow](https://github.com/GehanLiyanage2002/colab-llmops-benchmark/actions/workflows/llm-benchmark.yml/badge.svg)](https://github.com/GehanLiyanage2002/colab-llmops-benchmark/actions/workflows/llm-benchmark.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NVIDIA T4 sm75](https://img.shields.io/badge/GPU-NVIDIA%20T4%20(15GB%20%7C%20sm75)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![vLLM](https://img.shields.io/badge/Engine-vLLM-2563EB)](https://docs.vllm.ai/)
[![SGLang](https://img.shields.io/badge/Engine-SGLang-059669)](https://docs.sglang.ai/)
[![Prometheus & Grafana](https://img.shields.io/badge/Observability-Prometheus%20%2B%20Grafana-E6522C?logo=prometheus&logoColor=white)](monitoring/docker-compose.yml)

<br/>

[![Open vLLM Launcher in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GehanLiyanage2002/colab-llmops-benchmark/blob/main/colab/vllm_t4_launcher.ipynb)
&nbsp;&nbsp;
[![Open SGLang Launcher in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GehanLiyanage2002/colab-llmops-benchmark/blob/main/colab/sglang_t4_launcher.ipynb)

_Left: **vLLM** Launcher Notebook &nbsp;|&nbsp; Right: **SGLang** Launcher Notebook_

</div>

---

## Table of Contents

- [Overview & Key Capabilities](#overview--key-capabilities)
- [System Architecture](#system-architecture)
- [NVIDIA T4 (`sm75`) Compatibility Matrix](#nvidia-t4-sm75-compatibility-matrix)
- [Quick Start Guide](#quick-start-guide)
- [Benchmark Metrics & SLA Quality Gates](#benchmark-metrics--sla-quality-gates)
- [Observability Stack (Prometheus + Grafana)](#observability-stack-prometheus--grafana)
- [Using Gated Llama 3 Models (`HF_TOKEN`)](#using-gated-llama-3-models-hf_token)
- [CLI Reference](#cli-reference)
- [Local End-to-End Verification (No GPU Required)](#local-end-to-end-verification-no-gpu-required)
- [Repository Structure](#repository-structure)
- [Troubleshooting](#troubleshooting)

---

## Overview & Key Capabilities

Running production-style LLM inference benchmarks usually requires paid cloud GPUs and complex VPC networking. **`colab-llmops-benchmark`** brings enterprise LLMOps practices to free **Google Colab T4 GPUs** without compromising engineering rigor:

- **Strict Turing `sm75` Hardware Safety:** Pre-configured engine flags prevent silent `bfloat16`/`fp8` crashes and OOM failures on 15 GB T4 GPUs, with isolated launcher notebooks to avoid vLLM vs. SGLang PyTorch/CUDA dependency collisions.
- **Zero-Dependency GPU Telemetry Agent:** Pure Python standard-library HTTP service ([`colab/vram_agent.py`](colab/vram_agent.py)) exposes `/health`, `/vram`, and Prometheus `/metrics` directly from `nvidia-smi` with zero pip conflicts.
- **Zero-Config HTTPS Ingress:** Dual **Cloudflare Quick Tunnels (`cloudflared`)** expose both the OpenAI-compatible inference server and GPU telemetry over HTTPS without port forwarding or accounts.
- **CI/CD Quantization Benchmarking & SLA Quality Gates:** GitHub Actions ([`.github/workflows/llm-benchmark.yml`](.github/workflows/llm-benchmark.yml)) executes concurrent streaming benchmarks, polls live GPU VRAM, generates Markdown reports + dual-panel PNG charts, publishes to the Job Summary, commits results, and enforces `--strict-gate` thresholds.
- **Turnkey Local Observability:** Auto-provisioned **Prometheus + Grafana** Docker Compose stack ([`monitoring/`](monitoring/)) with a pre-built T4 LLMOps dashboard tracking VRAM ceiling, GPU utilization/temperature, vLLM KV-cache pressure, and SGLang token usage.
- **Offline Mock Verification Suite:** Full local mock HTTP test harness ([`benchmarks/test_pipeline_mock.py`](benchmarks/test_pipeline_mock.py)) validates streaming completions, telemetry polling, strict SLA failure exits, Markdown reporting, and chart plotting in seconds with no GPU.

---

## System Architecture

Because free Google Colab runs inside an unprivileged container where Docker cannot operate, responsibilities are decoupled across three tiers: **Colab** serves exclusively as the ephemeral GPU compute node, **GitHub Actions** drives reproducible CI/CD benchmarking, and an optional **local Docker host** runs Prometheus + Grafana.

```mermaid
flowchart LR
    subgraph COLAB["Google Colab Free Tier - NVIDIA T4 15 GB (sm75)"]
        ENG["vLLM (:8000) or SGLang (:30000) - OpenAI API + /metrics"]
        AGENT["colab/vram_agent.py (:9100) - nvidia-smi /vram + /metrics"]
        CF1["cloudflared Quick Tunnel #1"]
        CF2["cloudflared Quick Tunnel #2"]
        ENG --> CF1
        AGENT --> CF2
    end

    CF1 -->|"HTTPS: llm_url"| GHA
    CF2 -->|"HTTPS: vram_url"| GHA
    CF1 -.->|"HTTPS /metrics (5s scrape)"| PROM
    CF2 -.->|"HTTPS /metrics (5s scrape)"| PROM

    subgraph GHA["GitHub Actions (ubuntu-latest)"]
        BENCH["benchmarks/run_benchmark.py - Async Load + SLA Gate"]
        REP["benchmarks/generate_report.py - Markdown + PNG Chart"]
        REPO["Git Repo (results/) + Job Summary + Artifacts"]
        BENCH --> REP --> REPO
    end

    subgraph LOCAL["Optional Local Laptop / VM (Docker Compose)"]
        PROM["Prometheus (:9090)"]
        GRAF["Grafana (:3000) - Auto-Provisioned T4 Dashboard"]
        PROM --> GRAF
    end
```

---

## NVIDIA T4 (`sm75`) Compatibility Matrix

NVIDIA T4 GPUs (Turing architecture, compute capability `7.5`) do **not** support native `bfloat16` or `fp8` Tensor Core operations. Every launcher enforces `--dtype half` and memory safety bounds tailored to the 15,360 MiB VRAM ceiling.

| Component | Notebook / Script | Port | Supported Presets | Enforced T4 (`sm75`) Flags | Blocked on T4 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **vLLM** | [`colab/vllm_t4_launcher.ipynb`](colab/vllm_t4_launcher.ipynb) | `8000` | `FP16`, `AWQ 4-bit`, `GPTQ 4-bit` | `--dtype half --gpu-memory-utilization 0.85 --max-model-len 4096 --enforce-eager` | `bfloat16`, `fp8` |
| **SGLang** | [`colab/sglang_t4_launcher.ipynb`](colab/sglang_t4_launcher.ipynb) | `30000` | `FP16`, `AWQ 4-bit`, `GPTQ 4-bit` | `--dtype half --attention-backend triton --mem-fraction-static 0.75 --context-length 4096 --disable-cuda-graph --enable-metrics` | `bfloat16`, `fp8`, FA3 |
| **VRAM Agent** | [`colab/vram_agent.py`](colab/vram_agent.py) | `9100` | Stdlib HTTP + Prometheus | `python3 colab/vram_agent.py --host 0.0.0.0 --port 9100` | None |

### Built-in Model & Quantization Presets

| Preset | Hugging Face Model ID | Quantization Flag | Quant Label | Typical T4 Peak VRAM |
| :--- | :--- | :--- | :---: | :---: |
| **FP16 (Baseline)** | `Qwen/Qwen2.5-3B-Instruct` | *(none)* | `fp16` | ~11–13 GB |
| **AWQ 4-bit** | `Qwen/Qwen2.5-3B-Instruct-AWQ` | `--quantization awq` | `awq-4bit` | ~6–9 GB |
| **GPTQ 4-bit** | `Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4` | `--quantization gptq` | `gptq-4bit` | ~6–9 GB |
| **Llama 3 (Gated)** | `meta-llama/Llama-3.2-3B-Instruct` | *(none, requires `HF_TOKEN`)* | `fp16` | ~11–13 GB |

> [!WARNING]
> **Never install vLLM and SGLang in the same Colab runtime.** They pin conflicting PyTorch and CUDA wheel versions. When switching engines, always click **Runtime -> Disconnect and delete runtime** first.

---

## Quick Start Guide

### Step 1 — Launch the GPU Node in Google Colab

1. Open either the [**vLLM Launcher**](https://colab.research.google.com/github/GehanLiyanage2002/colab-llmops-benchmark/blob/main/colab/vllm_t4_launcher.ipynb) or [**SGLang Launcher**](https://colab.research.google.com/github/GehanLiyanage2002/colab-llmops-benchmark/blob/main/colab/sglang_t4_launcher.ipynb) in Google Colab.
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. **Cell 1:** Set `REPO_URL` to `https://github.com/GehanLiyanage2002/colab-llmops-benchmark.git` (or your fork) and run to verify `nvidia-smi` and clone the repository.
4. **Cell 2:** Install the inference engine and download the Linux `amd64` `cloudflared` binary to `/usr/local/bin/cloudflared`.
5. **Cell 3:** Uncomment the desired quantization preset (`fp16`, `awq-4bit`, or `gptq-4bit`).
6. **Cell 4:** Start `colab/vram_agent.py` and the inference engine, wait for `/health` HTTP 200, and copy the two printed Cloudflare Quick Tunnel URLs:
   ```text
   engine       : vllm
   model_id     : Qwen/Qwen2.5-3B-Instruct
   quantization : fp16
   llm_url      : https://<random-a>.trycloudflare.com
   vram_url     : https://<random-b>.trycloudflare.com
   ```
7. **Cell 5 (Optional):** Inspect `/v1/models`, `/vram`, public tunnel connectivity, and server log tails.

### Step 2 — Run Automated Benchmarks & SLA Gates in GitHub Actions

1. Ensure repository workflow write permissions are enabled: **Settings -> Actions -> General -> Workflow permissions -> Read and write permissions**.
2. Navigate to **Actions -> Colab T4 LLM Quantization Benchmark -> Run workflow**.
3. Fill in the `workflow_dispatch` inputs:

| Input | Required | Default | Description |
| :--- | :---: | :--- | :--- |
| `llm_url` | Yes | — | Public `https://*.trycloudflare.com` URL for vLLM or SGLang |
| `vram_url` | No | `""` | Public `https://*.trycloudflare.com` URL for `vram_agent.py` |
| `engine` | Yes | `vllm` | Inference engine (`vllm` or `sglang`) |
| `model_id` | Yes | `Qwen/Qwen2.5-3B-Instruct` | Model identifier served by the engine |
| `quantization` | Yes | `fp16` | Quantization profile (`fp16`, `awq-4bit`, `gptq-4bit`) |
| `concurrency` | Yes | `4` | Number of concurrent streaming requests |
| `min_tps` | Yes | `25` | SLA Gate: minimum aggregate throughput (`tok/s`) |
| `max_vram_mb` | Yes | `14800` | SLA Gate: maximum peak GPU VRAM (`MiB`) |

4. Once complete, inspect:
   - **GitHub Job Summary:** Live rendered Markdown comparison table and winner summary.
   - **Workflow Artifacts:** Downloadable 30-day bundle of `results/`.
   - **Committed `results/` Directory:** Structured JSONs, `results/BENCHMARK_REPORT.md`, and `results/benchmark_chart.png`.

> [!IMPORTANT]
> When `--strict-gate` detects an SLA violation (`throughput_tps < min_tps` or `peak_vram_mb > max_vram_mb`), the workflow still generates the report, uploads artifacts, and commits the JSON data before failing the final **Enforce SLA quality gate** step so failure diagnostics are never lost.

---

## Benchmark Metrics & SLA Quality Gates

Every run performs a `/health` pre-flight check, executes a **16-token warm-up** (excluded from timing), then dispatches parallel streaming chat completions (`temperature=0.0`, `stream=True`, `stream_options={"include_usage": True}`) across **8 deterministic systems-engineering prompts** while sampling `<vram_url>/vram` every `0.5s`.

| Metric Field | Unit | Definition |
| :--- | :---: | :--- |
| `throughput_tps` | `tok/s` | Aggregate completion throughput (`total_tokens / wall_time_s`) |
| `avg_ttft_ms` | `ms` | Mean Time-To-First-Token across all streaming requests |
| `p95_ttft_ms` | `ms` | 95th percentile Time-To-First-Token (tail latency) |
| `avg_itl_ms` | `ms` | Mean Inter-Token Latency between consecutive streamed tokens |
| `peak_vram_mb` / `peak_vram_gb` | `MiB` / `GB` | Peak GPU memory observed during active load |
| `avg_gpu_util_pct` | `%` | Mean GPU SM compute utilization across telemetry samples |
| `sla_passed` | `bool` | `true` iff `throughput_tps >= min_tps` and `peak_vram_mb <= max_vram_mb` |

Results are saved to:
```text
results/<engine>_<quantization>_<safe_model>_c<concurrency>.json
```

---

## Observability Stack (Prometheus + Grafana)

Run the optional Docker Compose monitoring stack on your **local machine or VM** (outside Colab) to observe live T4 metrics while benchmarks execute:

1. Edit [`monitoring/prometheus.yml`](monitoring/prometheus.yml) and replace both `REPLACE-WITH-*.trycloudflare.com` hostnames (**hostname only**, without `https://`) with your active Colab tunnel hostnames.
2. Start Prometheus and Grafana:
   ```bash
   cd monitoring
   docker compose up -d
   ```
3. Open the dashboards:
   - **Grafana:** [http://localhost:3000](http://localhost:3000) (`admin` / `admin`) — opens the auto-provisioned **Colab T4 LLMOps Telemetry** dashboard.
   - **Prometheus Targets:** [http://localhost:9090/targets](http://localhost:9090/targets) — verify both `colab_llm_engine` and `colab_gpu_vram` are `UP`.

### Auto-Provisioned Dashboard Panels
- **GPU VRAM Used (`colab_gpu_vram_used_mb`)** with red `15,360 MiB` T4 ceiling threshold
- **GPU Utilization (`colab_gpu_utilization_pct`) & Temperature (`colab_gpu_temperature_c`)** dual-axis timeseries
- **vLLM KV Cache Usage (`vllm:gpu_cache_usage_perc * 100`)**
- **vLLM Scheduler Queue (`vllm:num_requests_running` & `vllm:num_requests_waiting`)**
- **SGLang RadixAttention Pool (`sglang:token_usage`)**

---

## Using Gated Llama 3 Models (`HF_TOKEN`)

Public `Qwen2.5` checkpoints require no authentication. To benchmark gated Hugging Face models such as `meta-llama/Llama-3.2-3B-Instruct`:

1. Accept the model license on Hugging Face and create a **Read** token.
2. In Google Colab, add a Secret named `HF_TOKEN` via the left sidebar **Secrets** panel (enable **Notebook access**), or paste the token into `MANUAL_HF_TOKEN` in Cell 1.
3. Uncomment the Llama 3 preset in Cell 3 of the launcher notebook:
   ```python
   MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
   QUANT_FLAG = ""
   QUANT_LABEL = "fp16"
   ```
4. Pass `model_id: meta-llama/Llama-3.2-3B-Instruct` when dispatching the GitHub Actions workflow.

---

## CLI Reference

You can also invoke all benchmark scripts directly from your local workstation:

```bash
# 1. Run a benchmark against active Colab tunnel URLs
python benchmarks/run_benchmark.py \
  --llm-url https://<llm-tunnel>.trycloudflare.com \
  --vram-url https://<vram-tunnel>.trycloudflare.com \
  --engine vllm \
  --model-id Qwen/Qwen2.5-3B-Instruct-AWQ \
  --quantization awq-4bit \
  --concurrency 4 \
  --max-tokens 160 \
  --min-tps 25 \
  --max-vram-mb 14800 \
  --output-dir results \
  --strict-gate

# 2. Regenerate Markdown report and dual-panel PNG comparison chart
python benchmarks/generate_report.py --results-dir results

# 3. Run the GPU telemetry agent standalone (on any NVIDIA GPU host)
python colab/vram_agent.py --host 0.0.0.0 --port 9100
```

---

## Local End-to-End Verification (No GPU Required)

Validate the entire benchmarking, telemetry polling, strict SLA gating, Markdown report, and matplotlib chart pipeline locally using the built-in mock HTTP server harness:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

pip install -r benchmarks/requirements.txt
python benchmarks/test_pipeline_mock.py
```

Expected output:
```text
[PASS] Mock pipeline verified successfully: 3 JSON results, BENCHMARK_REPORT.md (... bytes), benchmark_chart.png (... bytes), strict-gate exit verified.
```

---

## Repository Structure

```text
colab-llmops-benchmark/
├── .github/
│   └── workflows/
│       └── llm-benchmark.yml                # workflow_dispatch CI/CD benchmark + SLA gate
├── benchmarks/
│   ├── requirements.txt                     # openai, httpx, matplotlib
│   ├── run_benchmark.py                     # Async OpenAI streaming load + VRAM poller
│   ├── generate_report.py                   # Markdown table + high-DPI dual-panel PNG chart
│   └── test_pipeline_mock.py                # Self-contained mock server end-to-end test
├── colab/
│   ├── vram_agent.py                        # Zero-dep stdlib HTTP GPU telemetry agent
│   ├── vllm_t4_launcher.ipynb               # Dedicated Colab T4 launcher for vLLM
│   └── sglang_t4_launcher.ipynb             # Dedicated Colab T4 launcher for SGLang
├── monitoring/
│   ├── docker-compose.yml                   # Local Prometheus (:9090) + Grafana (:3000)
│   ├── prometheus.yml                       # 5s HTTPS scrape config for Cloudflare tunnels
│   └── grafana/provisioning/
│       ├── datasources/prometheus.yml       # Auto-provisioned Prometheus datasource
│       └── dashboards/
│           ├── dashboard.yml                # Dashboard provider configuration
│           └── llmops_t4_dashboard.json     # Pre-built Colab T4 LLMOps Grafana dashboard
├── results/
│   └── .gitkeep                             # Persisted JSON runs, report MD, and PNG chart
├── .gitignore
└── README.md
```

---

## Troubleshooting

| Issue | Cause | Resolution |
| :--- | :--- | :--- |
| `refusing to allow an OAuth App to create or update workflow` on `git push` | GitHub HTTPS token lacks the `workflow` OAuth scope | Run `gh auth refresh -h github.com -s workflow`, use a PAT with `repo` + `workflow` scopes, or switch your remote to SSH. |
| `CUDA error` / `bfloat16 not supported` in Colab | T4 Turing (`sm75`) does not support `bfloat16` or `fp8` | Keep `--dtype half` enabled in both launcher notebooks. |
| Dependency conflict when switching vLLM <-> SGLang | Conflicting PyTorch / CUDA wheel pins in shared runtime | Click **Runtime -> Disconnect and delete runtime** before opening the other notebook. |
| `power.draw` returns `[N/A]` on Colab T4 | Virtualized Colab T4 GPUs occasionally hide power telemetry | Handled automatically by `colab/vram_agent.py` (safely defaults to `0.0`). |
| Cloudflare Quick Tunnel returns `502` or times out | Colab session idled or tunnel process restarted | Re-run Cell 4 in Colab and copy the newly generated `*.trycloudflare.com` URLs. |
