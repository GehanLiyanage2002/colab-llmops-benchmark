#!/usr/bin/env python3
"""End-to-end local mock test for the LLMOps benchmark and reporting pipeline.

Spins up lightweight local HTTP servers mimicking:
  1. An OpenAI-compatible streaming /v1/chat/completions + /health endpoint
  2. The Colab VRAM telemetry agent (/health, /vram)

Executes benchmarks/run_benchmark.py and benchmarks/generate_report.py against
a temporary directory, validates all outputs and strict SLA gating, and cleans
up automatically.
"""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_BENCHMARK = REPO_ROOT / "benchmarks" / "run_benchmark.py"
GENERATE_REPORT = REPO_ROOT / "benchmarks" / "generate_report.py"

MOCK_VRAM_VALUES = itertools.cycle([6840.0, 7120.5, 7380.2, 7250.0])


class MockLLMHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible streaming chat server for local verification."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            payload = b'{"status":"ok"}\n'
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path == "/v1/models":
            payload = json.dumps(
                {
                    "object": "list",
                    "data": [{"id": "Qwen/Qwen2.5-3B-Instruct", "object": "model"}],
                }
            ).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_response(HTTPStatus.NOT_FOUND)
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_response(HTTPStatus.NOT_FOUND)
            self.end_headers()
            return

        content_len = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_len)
        req_body = json.loads(raw_body.decode("utf-8"))
        model = req_body.get("model", "Qwen/Qwen2.5-3B-Instruct")
        max_tokens = min(int(req_body.get("max_tokens", 32)), 32)
        include_usage = bool((req_body.get("stream_options") or {}).get("include_usage", False))

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        created = int(time.time())
        for idx in range(max_tokens):
            token_text = f"tok{idx} "
            chunk = {
                "id": "chatcmpl-mock-001",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": token_text} if idx == 0 else {"content": token_text},
                        "finish_reason": None,
                    }
                ],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.flush()
            time.sleep(0.004)

        final_chunk: dict[str, Any] = {
            "id": "chatcmpl-mock-001",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
        }
        if include_usage:
            final_chunk["usage"] = {
                "prompt_tokens": 24,
                "completion_tokens": max_tokens,
                "total_tokens": 24 + max_tokens,
            }
        self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class MockVRAMHandler(BaseHTTPRequestHandler):
    """Mock Colab VRAM telemetry server returning T4-like metrics."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            payload = b'{"status":"ok"}\n'
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path == "/vram":
            vram_used = next(MOCK_VRAM_VALUES)
            payload = json.dumps(
                {
                    "gpu_name": "Tesla T4 (Mock)",
                    "vram_used_mb": vram_used,
                    "vram_total_mb": 15360.0,
                    "gpu_util_pct": 87.5,
                    "temp_c": 63.0,
                    "power_w": 59.4,
                }
            ).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_response(HTTPStatus.NOT_FOUND)
        self.end_headers()


def start_mock_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://{host}:{port}"


def main() -> int:
    llm_server, llm_thread, llm_url = start_mock_server(MockLLMHandler)
    vram_server, vram_thread, vram_url = start_mock_server(MockVRAMHandler)

    try:
        with tempfile.TemporaryDirectory(prefix="llmops_mock_") as tmp_dir:
            out_dir = Path(tmp_dir)

            # 1. Run vLLM FP16 mock benchmark
            cmd_vllm = [
                sys.executable,
                str(RUN_BENCHMARK),
                "--llm-url", llm_url,
                "--vram-url", vram_url,
                "--engine", "vllm",
                "--model-id", "Qwen/Qwen2.5-3B-Instruct",
                "--quantization", "fp16",
                "--concurrency", "4",
                "--max-tokens", "24",
                "--min-tps", "10.0",
                "--max-vram-mb", "14800.0",
                "--output-dir", str(out_dir),
                "--strict-gate",
            ]
            proc1 = subprocess.run(cmd_vllm, text=True, capture_output=True, check=False)
            assert proc1.returncode == 0, f"vLLM mock run failed:\nSTDOUT:\n{proc1.stdout}\nSTDERR:\n{proc1.stderr}"
            summary1 = json.loads(proc1.stdout)
            assert summary1["sla_passed"] is True, f"Expected sla_passed=True, got {summary1}"
            assert summary1["throughput_tps"] > 0, "Expected positive throughput_tps"
            assert summary1["peak_vram_mb"] > 0, "Expected positive peak_vram_mb from mock VRAM server"
            assert summary1["avg_ttft_ms"] > 0, "Expected positive avg_ttft_ms"

            # 2. Run SGLang AWQ mock benchmark so the report/chart compares 2 entries
            cmd_sglang = [
                sys.executable,
                str(RUN_BENCHMARK),
                "--llm-url", llm_url,
                "--vram-url", vram_url,
                "--engine", "sglang",
                "--model-id", "Qwen/Qwen2.5-3B-Instruct-AWQ",
                "--quantization", "awq-4bit",
                "--concurrency", "4",
                "--max-tokens", "24",
                "--min-tps", "10.0",
                "--max-vram-mb", "14800.0",
                "--output-dir", str(out_dir),
                "--strict-gate",
            ]
            proc2 = subprocess.run(cmd_sglang, text=True, capture_output=True, check=False)
            assert proc2.returncode == 0, f"SGLang mock run failed:\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"

            # 3. Verify strict-gate failure path exits with code 1
            cmd_fail_gate = [
                sys.executable,
                str(RUN_BENCHMARK),
                "--llm-url", llm_url,
                "--vram-url", vram_url,
                "--engine", "vllm",
                "--model-id", "Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4",
                "--quantization", "gptq-4bit",
                "--concurrency", "2",
                "--max-tokens", "16",
                "--min-tps", "999999.0",
                "--max-vram-mb", "14800.0",
                "--output-dir", str(out_dir),
                "--strict-gate",
            ]
            proc_fail = subprocess.run(cmd_fail_gate, text=True, capture_output=True, check=False)
            assert proc_fail.returncode == 1, f"Expected strict-gate failure exit code 1, got {proc_fail.returncode}"
            fail_summary = json.loads(proc_fail.stdout)
            assert fail_summary["sla_passed"] is False, "Expected sla_passed=False for impossible min-tps"

            # 4. Run report generator
            proc_rep = subprocess.run(
                [sys.executable, str(GENERATE_REPORT), "--results-dir", str(out_dir)],
                text=True,
                capture_output=True,
                check=False,
            )
            assert proc_rep.returncode == 0, f"Report generation failed:\n{proc_rep.stdout}\n{proc_rep.stderr}"

            json_files = list(out_dir.glob("*.json"))
            report_md = out_dir / "BENCHMARK_REPORT.md"
            chart_png = out_dir / "benchmark_chart.png"

            assert len(json_files) == 3, f"Expected 3 JSON files, found {len(json_files)}"
            assert report_md.exists(), "BENCHMARK_REPORT.md was not created"
            assert chart_png.exists(), "benchmark_chart.png was not created"

            md_text = report_md.read_text(encoding="utf-8")
            assert "| `vllm` | `fp16` |" in md_text, "Missing vLLM FP16 row in Markdown report"
            assert "| `sglang` | `awq-4bit` |" in md_text, "Missing SGLang AWQ row in Markdown report"
            assert "## Winner Summary" in md_text, "Missing Winner Summary section"
            assert "| FAIL |" in md_text and "| PASS |" in md_text, "Missing PASS/FAIL SLA gate indicators"

            png_bytes = chart_png.read_bytes()
            assert len(png_bytes) > 5000, f"Chart PNG unexpectedly small ({len(png_bytes)} bytes)"
            assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n"), "Chart file is not a valid PNG"

            print(
                f"[PASS] Mock pipeline verified successfully: "
                f"{len(json_files)} JSON results, BENCHMARK_REPORT.md ({len(md_text)} bytes), "
                f"benchmark_chart.png ({len(png_bytes)} bytes), strict-gate exit verified."
            )
    finally:
        llm_server.shutdown()
        llm_server.server_close()
        vram_server.shutdown()
        vram_server.server_close()
        llm_thread.join(timeout=2)
        vram_thread.join(timeout=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
