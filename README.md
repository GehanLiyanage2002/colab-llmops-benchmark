# Colab LLMOps Benchmark (`colab-llmops-benchmark`)

Production-ready DevOps / LLMOps pipeline for deploying open-weight LLMs (`Qwen/Qwen2.5-3B-Instruct` in **FP16**, **AWQ 4-bit**, and **GPTQ 4-bit**, plus optional gated **Llama 3** models via `HF_TOKEN`) on a free **Google Colab NVIDIA T4 GPU (15 GB VRAM, Turing `sm75`)** using **vLLM** and **SGLang**, exposing both inference and GPU telemetry endpoints over **Cloudflare Quick Tunnels (`cloudflared`)**, and automating quantization benchmarking, SLA quality gates, and reporting via **GitHub Actions** plus an optional local **Prometheus + Grafana** observability stack.

---

## Architecture

Free Google Colab runs inside an unprivileged container where Docker cannot run. This architecture splits responsibilities cleanly: **Colab** is the ephemeral GPU compute node, **Cloudflare Quick Tunnels** bridge HTTPS ingress without opening firewall ports, **GitHub Actions** executes reproducible load tests and SLA quality gates, and an optional local **Docker Compose** stack handles live Prometheus + Grafana telemetry.

```mermaid
flowchart LR
    subgraph COLAB["Google Colab Free Tier (NVIDIA T4 15 GB / sm75)"]
        ENG["vLLM (:8000) or SGLang (:30000)<br/>OpenAI API + /metrics"]
        AGENT["colab/vram_agent.py (:9100)<br/>nvidia-smi -> /vram & /metrics"]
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
        BENCH["benchmarks/run_benchmark.py<br/>Async Streaming Load + SLA Gate"]
        REP["benchmarks/generate_report.py<br/>Markdown Table + Dual-Panel PNG"]
        REPO["Git Repository<br/>results/ + Job Summary + Artifacts"]
        BENCH --> REP --> REPO
    end

    subgraph LOCAL["Optional Local Laptop / VM (Docker Compose)"]
        PROM["Prometheus (:9090)"]
        GRAF["Grafana (:3000)<br/>Auto-Provisioned T4 Dashboard"]
        PROM --> GRAF
    end
```

---

## NVIDIA T4 (`sm75`) Compatibility Matrix

Turing `sm75` GPUs lack native `bfloat16` and `fp8` Tensor Core instructions. Always force `--dtype half` and use separate Colab runtimes for vLLM and SGLang due to conflicting PyTorch/CUDA version pins.

| Engine | Notebook | Port | Quantization Presets | Required T4 (`sm75`) Flags | Unsupported on T4 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **vLLM** | `colab/vllm_t4_launcher.ipynb` | `8000` | `FP16`, `AWQ 4-bit`, `GPTQ 4-bit` | `--dtype half --gpu-memory-utilization 0.85 --max-model-len 4096 --enforce-eager` | `bfloat16`, `fp8` |
| **SGLang** | `colab/sglang_t4_launcher.ipynb` | `30000` | `FP16`, `AWQ 4-bit`, `GPTQ 4-bit` | `--dtype half --attention-backend triton --mem-fraction-static 0.75 --context-length 4096 --disable-cuda-graph --enable-metrics` | `bfloat16`, `fp8`, FlashInfer FA3 |
| **VRAM Agent** | Both notebooks | `9100` | N/A (Zero-dependency stdlib) | `python3 colab/vram_agent.py --host 0.0.0.0 --port 9100` | None |

### Built-in Model Presets

| Preset | Hugging Face Model ID | CLI Quant Flag | Expected T4 VRAM Footprint |
| :--- | :--- | :--- | :---: |
| **FP16** | `Qwen/Qwen2.5-3B-Instruct` | *(none)* | ~11–13 GB (weights + KV cache) |
| **AWQ 4-bit** | `Qwen/Qwen2.5-3B-Instruct-AWQ` | `--quantization awq` | ~6–9 GB (weights + KV cache) |
| **GPTQ 4-bit** | `Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4` | `--quantization gptq` | ~6–9 GB (weights + KV cache) |

---

## Repository Structure

```text
colab-llmops-benchmark/
├── .gitignore
├── README.md
├── colab/
│   ├── vram_agent.py                # Stdlib HTTP GPU telemetry (/health, /vram, /metrics)
│   ├── vllm_t4_launcher.ipynb       # Dedicated Colab T4 launcher for vLLM
│   └── sglang_t4_launcher.ipynb     # Dedicated Colab T4 launcher for SGLang
├── benchmarks/
│   ├── requirements.txt             # openai, httpx, matplotlib
│   ├── run_benchmark.py             # Async streaming benchmark + VRAM poller + SLA gate
│   ├── generate_report.py           # Builds results/BENCHMARK_REPORT.md & benchmark_chart.png
│   └── test_pipeline_mock.py        # Self-contained local mock server end-to-end test
├── monitoring/
│   ├── docker-compose.yml           # Local Prometheus (:9090) + Grafana (:3000)
│   ├── prometheus.yml               # HTTPS scrape targets for Cloudflare tunnel URLs
│   └── grafana/provisioning/        # Auto-provisioned datasource & T4 LLMOps dashboard
├── results/
│   └── .gitkeep                     # Committed benchmark JSONs, report Markdown, PNG chart
└── .github/
    └── workflows/
        └── llm-benchmark.yml        # workflow_dispatch CI/CD benchmark + SLA quality gate
```

---

## Step-by-Step Setup Guide

### 1. Push This Repository to GitHub
Create a new GitHub repository named `colab-llmops-benchmark` and push this codebase. Ensure **Settings -> Actions -> General -> Workflow permissions** allows **Read and write permissions** (the workflow also declares `permissions: contents: write`).

### 2. Launch an Inference Engine on Google Colab (T4 GPU)
1. Open either `colab/vllm_t4_launcher.ipynb` or `colab/sglang_t4_launcher.ipynb` in Google Colab.
2. Go to **Runtime -> Change runtime type -> T4 GPU**.
3. In **Step 1**, replace `REPO_URL` with your GitHub repository URL and run the cell to verify `nvidia-smi` and clone the repo.
4. Run **Step 2** to install the engine (`vllm` or `sglang[all]`) and download the Linux `amd64` `cloudflared` binary.
5. In **Step 3**, uncomment the quantization preset you want to benchmark (`FP16`, `AWQ 4-bit`, or `GPTQ 4-bit`).
6. Run **Step 4** to start `colab/vram_agent.py`, launch the engine with T4-safe flags, wait for `/health` HTTP 200, and print your two public Cloudflare Quick Tunnel URLs:
   - `llm_url`: `https://<random-a>.trycloudflare.com`
   - `vram_url`: `https://<random-b>.trycloudflare.com`
7. Optionally run **Step 5** to inspect `/v1/models`, `/vram`, and the live server logs.

> **Switching between vLLM and SGLang:** Click **Runtime -> Disconnect and delete runtime** before opening the other launcher notebook so PyTorch/CUDA packages never collide.

### 3. Run Automated Benchmarking & SLA Gates in GitHub Actions
1. In GitHub, open **Actions -> Colab T4 LLM Quantization Benchmark -> Run workflow**.
2. Paste the `llm_url` and `vram_url` printed by Colab, select `engine`, `model_id`, `quantization`, `concurrency`, `min_tps`, and `max_vram_mb`.
3. Click **Run workflow**. GitHub Actions will:
   - Verify `<llm_url>/health`, send a 16-token warm-up request, and run concurrent streaming completions while polling `<vram_url>/vram` every 0.5s.
   - Save the JSON result under `results/`.
   - Regenerate `results/BENCHMARK_REPORT.md` and `results/benchmark_chart.png`.
   - Render the comparison table directly in the **GitHub Job Summary**, upload `results/` as a 30-day artifact, and commit the updated results back to your branch.
   - Fail the final workflow step if `--strict-gate` detected an SLA breach (while still preserving all reports and artifacts).

### 4. Optional: Local Prometheus + Grafana Live Monitoring
Run this on your local laptop or VM (not inside Colab) while your Colab tunnels are live:

1. Edit `monitoring/prometheus.yml` and replace the two placeholder `*.trycloudflare.com` hostnames (without `https://`) with the active tunnel hostnames printed in Colab Step 4.
2. Start the stack:
   ```bash
   cd monitoring
   docker compose up -d
   ```
3. Open **Grafana** at `http://localhost:3000` (login: `admin` / `admin`) and open the auto-provisioned **Colab T4 LLMOps Telemetry** dashboard.
4. Open **Prometheus** at `http://localhost:9090/targets` to confirm both `colab_llm_engine` and `colab_gpu_vram` jobs show `UP`.

---

## Swapping in Gated Llama 3 Models (`HF_TOKEN`)

Public `Qwen2.5` models work without authentication. To benchmark gated Hugging Face models such as `meta-llama/Llama-3.2-3B-Instruct`:

1. Accept the model license on Hugging Face and create a **Read** access token.
2. In Google Colab, open the **Secrets** sidebar (key icon) and add a secret named `HF_TOKEN` (toggle **Notebook access** ON), **or** paste it into `MANUAL_HF_TOKEN` in Step 1 of the notebook.
3. In Step 3 of the notebook, uncomment the Llama 3 preset:
   ```python
   MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
   QUANT_FLAG = ""
   QUANT_LABEL = "fp16"
   ```
4. Pass `model_id: meta-llama/Llama-3.2-3B-Instruct` when triggering the GitHub Actions workflow.

---

## Local End-to-End Verification (No GPU Required)

You can test the benchmark runner, VRAM polling, strict SLA gating, Markdown report generation, and PNG chart plotting locally using the built-in mock server suite:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
pip install -r benchmarks/requirements.txt
python benchmarks/test_pipeline_mock.py
```
