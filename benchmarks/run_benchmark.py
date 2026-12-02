#!/usr/bin/env python3
"""Async LLMOps quantization benchmark runner with SLA quality gates.

Benchmarks an OpenAI-compatible vLLM or SGLang endpoint over HTTP/HTTPS while
optionally polling the Colab VRAM telemetry agent, computes latency and
throughput metrics, saves a structured JSON report, and optionally enforces
SLA pass/fail thresholds.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI

BENCHMARK_PROMPTS: list[str] = [
    "Explain how PagedAttention in vLLM reduces KV-cache memory fragmentation compared to contiguous allocation. Include key tradeoffs.",
    "Describe the architectural differences between AWQ 4-bit and GPTQ 4-bit post-training quantization for transformer linear layers.",
    "Write a concise Python async producer-consumer pipeline using asyncio.Queue with graceful shutdown handling.",
    "Explain why NVIDIA Turing GPUs (sm75, such as the T4) do not support native bfloat16 Tensor Core operations and what happens when forcing FP16.",
    "Design a Kubernetes HorizontalPodAutoscaler strategy for an LLM inference deployment based on waiting queue depth and KV-cache utilization.",
    "Compare RadixAttention prefix caching in SGLang with standard KV-cache reuse in multi-turn chat workloads.",
    "Summarize best practices for measuring Time-To-First-Token (TTFT) and Inter-Token Latency (ITL) under concurrent streaming load.",
    "Explain how continuous batching improves GPU compute utilization over static batching when request output lengths vary widely.",
]


def safe_filename_part(value: str) -> str:
    """Convert a model ID or label into a filesystem-safe token."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip())
    return cleaned.strip("_") or "unknown"


def percentile(values: list[float], pct: float) -> float:
    """Compute a percentile (0-100) using linear interpolation."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * weight


async def check_health(llm_url: str, timeout_s: float = 15.0) -> None:
    """Verify the LLM inference endpoint responds HTTP 200 on /health."""
    health_url = f"{llm_url}/health"
    async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
        resp = await client.get(health_url)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Health check failed for {health_url}: HTTP {resp.status_code} - {resp.text[:300]}"
            )


async def run_warmup(client: AsyncOpenAI, model_id: str) -> None:
    """Execute a 16-token warm-up request excluded from benchmark timing."""
    stream = await client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": "Say 'ready' in one short sentence."}],
        max_tokens=16,
        temperature=0.0,
        stream=True,
    )
    async for _ in stream:
        pass


async def poll_vram(
    vram_url: str,
    samples: list[dict[str, Any]],
    stop_event: asyncio.Event,
    interval_s: float = 0.5,
) -> None:
    """Continuously poll <vram_url>/vram until stop_event is set."""
    endpoint = f"{vram_url}/vram"
    async with httpx.AsyncClient(timeout=5.0, follow_redirects=True) as client:
        while not stop_event.is_set():
            try:
                resp = await client.get(endpoint)
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict) and "vram_used_mb" in data:
                        samples.append(data)
            except Exception:
                # Transient tunnel/network hiccups should not abort the benchmark.
                pass
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_s)
            except asyncio.TimeoutError:
                continue


async def run_single_request(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    model_id: str,
    prompt: str,
    max_tokens: int,
) -> dict[str, Any]:
    """Send one streaming chat completion and measure TTFT, ITL, and token count."""
    async with semaphore:
        start_t = time.perf_counter()
        first_token_t: float | None = None
        last_token_t: float | None = None
        chunk_count = 0
        usage_completion_tokens: int | None = None

        stream = await client.chat.completions.create(
            model=model_id,
            messages=[
                {
                    "role": "system",
                    "content": "You are a concise, technically accurate systems engineering assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
            stream=True,
            stream_options={"include_usage": True},
        )

        async for chunk in stream:
            now = time.perf_counter()
            if getattr(chunk, "usage", None) is not None:
                comp_tokens = getattr(chunk.usage, "completion_tokens", None)
                if isinstance(comp_tokens, int) and comp_tokens > 0:
                    usage_completion_tokens = comp_tokens

            choices = getattr(chunk, "choices", None) or []
            if choices:
                delta = getattr(choices[0], "delta", None)
                content = getattr(delta, "content", None) if delta is not None else None
                if content:
                    if first_token_t is None:
                        first_token_t = now
                    last_token_t = now
                    chunk_count += 1

        end_t = time.perf_counter()
        tokens = usage_completion_tokens if usage_completion_tokens is not None else chunk_count
        ttft_ms = ((first_token_t - start_t) * 1000.0) if first_token_t is not None else ((end_t - start_t) * 1000.0)

        if first_token_t is not None and last_token_t is not None and tokens > 1:
            itl_ms = ((last_token_t - first_token_t) / (tokens - 1)) * 1000.0
        else:
            itl_ms = 0.0

        return {
            "tokens": tokens,
            "ttft_ms": ttft_ms,
            "itl_ms": itl_ms,
            "latency_s": end_t - start_t,
        }


async def execute_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Orchestrate health check, warmup, VRAM polling, parallel load, and aggregation."""
    llm_url = args.llm_url.rstrip("/")
    vram_url = args.vram_url.rstrip("/") if args.vram_url else ""

    await check_health(llm_url)

    http_client = httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=30.0), follow_redirects=True)
    client = AsyncOpenAI(
        api_key="EMPTY",
        base_url=f"{llm_url}/v1",
        http_client=http_client,
    )

    vram_samples: list[dict[str, Any]] = []
    stop_event = asyncio.Event()
    vram_task: asyncio.Task[None] | None = None

    try:
        # 16-token warm-up excluded from benchmark metrics
        await run_warmup(client, args.model_id)

        if vram_url:
            vram_task = asyncio.create_task(poll_vram(vram_url, vram_samples, stop_event, interval_s=0.5))
            # Allow one initial baseline sample before firing load
            await asyncio.sleep(0.25)

        num_requests = max(len(BENCHMARK_PROMPTS), args.concurrency)
        prompts = [BENCHMARK_PROMPTS[i % len(BENCHMARK_PROMPTS)] for i in range(num_requests)]
        semaphore = asyncio.Semaphore(args.concurrency)

        wall_start = time.perf_counter()
        results = await asyncio.gather(
            *(
                run_single_request(client, semaphore, args.model_id, prompt, args.max_tokens)
                for prompt in prompts
            )
        )
        wall_time_s = max(time.perf_counter() - wall_start, 1e-6)
    finally:
        stop_event.set()
        if vram_task is not None:
            try:
                await asyncio.wait_for(vram_task, timeout=5.0)
            except asyncio.TimeoutError:
                vram_task.cancel()
        await client.close()

    total_tokens = sum(r["tokens"] for r in results)
    throughput_tps = total_tokens / wall_time_s
    ttft_values = [r["ttft_ms"] for r in results]
    itl_values = [r["itl_ms"] for r in results if r["tokens"] > 1]

    avg_ttft_ms = sum(ttft_values) / len(ttft_values) if ttft_values else 0.0
    p95_ttft_ms = percentile(ttft_values, 95.0)
    avg_itl_ms = sum(itl_values) / len(itl_values) if itl_values else 0.0

    if vram_samples:
        peak_vram_mb = max(float(s.get("vram_used_mb", 0.0)) for s in vram_samples)
        total_vram_mb = max(float(s.get("vram_total_mb", 0.0)) for s in vram_samples)
        gpu_utils = [float(s.get("gpu_util_pct", 0.0)) for s in vram_samples]
        avg_gpu_util_pct = sum(gpu_utils) / len(gpu_utils)
        gpu_name = str(vram_samples[-1].get("gpu_name", "Unknown GPU"))
    else:
        peak_vram_mb = 0.0
        total_vram_mb = 0.0
        avg_gpu_util_pct = 0.0
        gpu_name = "Unavailable (no --vram-url)"

    peak_vram_gb = peak_vram_mb / 1024.0
    total_vram_gb = total_vram_mb / 1024.0

    tps_ok = throughput_tps >= args.min_tps
    vram_ok = (peak_vram_mb <= args.max_vram_mb) if vram_samples else True
    sla_passed = bool(tps_ok and vram_ok)

    summary: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "engine": args.engine,
        "model_id": args.model_id,
        "quantization": args.quantization,
        "concurrency": args.concurrency,
        "num_requests": len(results),
        "max_tokens": args.max_tokens,
        "gpu_name": gpu_name,
        "vram_samples": len(vram_samples),
        "total_tokens": total_tokens,
        "wall_time_s": round(wall_time_s, 3),
        "throughput_tps": round(throughput_tps, 2),
        "avg_ttft_ms": round(avg_ttft_ms, 2),
        "p95_ttft_ms": round(p95_ttft_ms, 2),
        "avg_itl_ms": round(avg_itl_ms, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "total_vram_gb": round(total_vram_gb, 3),
        "avg_gpu_util_pct": round(avg_gpu_util_pct, 2),
        "thresholds": {
            "min_tps": args.min_tps,
            "max_vram_mb": args.max_vram_mb,
        },
        "sla_passed": sla_passed,
    }
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run streaming LLM quantization benchmark with optional VRAM telemetry and SLA gates."
    )
    parser.add_argument("--llm-url", required=True, help="Base URL of the vLLM/SGLang server (e.g. https://xxx.trycloudflare.com)")
    parser.add_argument("--vram-url", default="", help="Optional base URL of the VRAM telemetry agent")
    parser.add_argument("--engine", required=True, choices=["vllm", "sglang"], help="Inference engine under test")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-3B-Instruct", help="Hugging Face model identifier")
    parser.add_argument("--quantization", default="fp16", help="Quantization label (e.g. fp16, awq-4bit, gptq-4bit)")
    parser.add_argument("--concurrency", type=int, default=4, help="Parallel streaming requests (default: 4)")
    parser.add_argument("--max-tokens", type=int, default=160, help="Max completion tokens per request (default: 160)")
    parser.add_argument("--min-tps", type=float, default=20.0, help="Minimum aggregate throughput tok/s SLA (default: 20.0)")
    parser.add_argument("--max-vram-mb", type=float, default=14800.0, help="Maximum peak VRAM MiB SLA (default: 14800.0)")
    parser.add_argument("--output-dir", default="results", help="Directory to store JSON output (default: results)")
    parser.add_argument(
        "--strict-gate",
        action="store_true",
        help="Exit with code 1 if sla_passed is False",
    )
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = asyncio.run(execute_benchmark(args))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_model = safe_filename_part(args.model_id)
    safe_quant = safe_filename_part(args.quantization)
    out_file = output_dir / f"{args.engine}_{safe_quant}_{safe_model}_c{args.concurrency}.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Saved benchmark result to {out_file}", file=sys.stderr)

    if args.strict_gate and not summary["sla_passed"]:
        print(
            f"[SLA GATE FAILED] throughput_tps={summary['throughput_tps']} (min {args.min_tps}), "
            f"peak_vram_mb={summary['peak_vram_mb']} (max {args.max_vram_mb})",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
