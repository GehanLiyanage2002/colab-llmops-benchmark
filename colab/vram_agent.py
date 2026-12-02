#!/usr/bin/env python3
"""Lightweight GPU telemetry HTTP agent for Google Colab NVIDIA T4 nodes.

Uses only the Python standard library so it can run inside Colab without
conflicting with vLLM or SGLang dependencies. Exposes:
  - GET /health  -> JSON health check
  - GET /vram    -> JSON snapshot of nvidia-smi GPU metrics
  - GET /metrics -> Prometheus exposition format (text/plain; version=0.0.4)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

NVIDIA_SMI_CMD = [
    "nvidia-smi",
    "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
    "--format=csv,noheader,nounits",
]

NA_TOKENS = {"", "n/a", "[n/a]", "[not supported]", "not supported", "none"}


def _parse_float(raw: str, default: float = 0.0) -> float:
    """Safely parse a numeric string from nvidia-smi, handling N/A values."""
    cleaned = raw.strip()
    if cleaned.lower() in NA_TOKENS:
        return default
    try:
        return float(cleaned)
    except ValueError:
        return default


def _escape_prom_label(value: str) -> str:
    """Escape a Prometheus label value according to the text exposition spec."""
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def query_gpu_metrics() -> dict[str, Any]:
    """Run nvidia-smi and parse telemetry for the first visible GPU."""
    proc = subprocess.run(
        NVIDIA_SMI_CMD,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "nvidia-smi failed").strip()
        raise RuntimeError(f"nvidia-smi exited with code {proc.returncode}: {err}")

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("nvidia-smi returned no GPU rows")

    fields = [part.strip() for part in lines[0].split(",")]
    if len(fields) < 6:
        raise RuntimeError(f"Unexpected nvidia-smi output format: {lines[0]!r}")

    gpu_name = fields[0] or "Unknown GPU"
    vram_used_mb = _parse_float(fields[1], default=0.0)
    vram_total_mb = _parse_float(fields[2], default=0.0)
    gpu_util_pct = _parse_float(fields[3], default=0.0)
    temp_c = _parse_float(fields[4], default=0.0)
    power_w = _parse_float(fields[5], default=0.0)

    return {
        "gpu_name": gpu_name,
        "vram_used_mb": round(vram_used_mb, 2),
        "vram_total_mb": round(vram_total_mb, 2),
        "gpu_util_pct": round(gpu_util_pct, 2),
        "temp_c": round(temp_c, 2),
        "power_w": round(power_w, 2),
    }


def format_prometheus_metrics(data: dict[str, Any]) -> str:
    """Render GPU metrics in Prometheus 0.0.4 text exposition format."""
    gpu_label = _escape_prom_label(str(data["gpu_name"]))
    lines = [
        "# HELP colab_gpu_vram_used_mb GPU VRAM currently allocated in MiB.",
        "# TYPE colab_gpu_vram_used_mb gauge",
        f'colab_gpu_vram_used_mb{{gpu="{gpu_label}"}} {data["vram_used_mb"]}',
        "# HELP colab_gpu_vram_total_mb Total GPU VRAM capacity in MiB.",
        "# TYPE colab_gpu_vram_total_mb gauge",
        f'colab_gpu_vram_total_mb{{gpu="{gpu_label}"}} {data["vram_total_mb"]}',
        "# HELP colab_gpu_utilization_pct GPU compute utilization percentage.",
        "# TYPE colab_gpu_utilization_pct gauge",
        f'colab_gpu_utilization_pct{{gpu="{gpu_label}"}} {data["gpu_util_pct"]}',
        "# HELP colab_gpu_temperature_c GPU core temperature in degrees Celsius.",
        "# TYPE colab_gpu_temperature_c gauge",
        f'colab_gpu_temperature_c{{gpu="{gpu_label}"}} {data["temp_c"]}',
        "# HELP colab_gpu_power_watts GPU power draw in watts (0.0 if unavailable).",
        "# TYPE colab_gpu_power_watts gauge",
        f'colab_gpu_power_watts{{gpu="{gpu_label}"}} {data["power_w"]}',
        "",
    ]
    return "\n".join(lines)


class VRAMRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving /health, /vram, and /metrics endpoints."""

    server_version = "ColabVRAMAgent/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Suppress noisy per-request access logs."""
        return

    def _send_bytes(
        self,
        payload: bytes,
        status: HTTPStatus = HTTPStatus.OK,
        content_type: str = "application/json; charset=utf-8",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, obj: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = (json.dumps(obj) + "\n").encode("utf-8")
        self._send_bytes(body, status=status, content_type="application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]

        if path == "/health":
            self._send_json({"status": "ok"})
            return

        if path == "/vram":
            try:
                metrics = query_gpu_metrics()
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json(metrics)
            return

        if path == "/metrics":
            try:
                metrics = query_gpu_metrics()
            except Exception as exc:  # noqa: BLE001
                payload = f"# ERROR: {exc}\n".encode("utf-8")
                self._send_bytes(
                    payload,
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                    content_type="text/plain; charset=utf-8",
                )
                return
            payload = format_prometheus_metrics(metrics).encode("utf-8")
            self._send_bytes(
                payload,
                status=HTTPStatus.OK,
                content_type="text/plain; version=0.0.4; charset=utf-8",
            )
            return

        self._send_json(
            {"error": "Not found", "endpoints": ["/health", "/vram", "/metrics"]},
            status=HTTPStatus.NOT_FOUND,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Colab NVIDIA GPU VRAM & Prometheus telemetry agent.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=9100, help="Listen port (default: 9100)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    server = ThreadingHTTPServer((args.host, args.port), VRAMRequestHandler)
    print(f"[vram_agent] Listening on http://{args.host}:{args.port} (/health, /vram, /metrics)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[vram_agent] Shutting down cleanly.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
