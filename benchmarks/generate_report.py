#!/usr/bin/env python3
"""Aggregate benchmark JSON results into a Markdown report and dual-panel PNG chart."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REQUIRED_KEYS = {"engine", "quantization", "model_id", "concurrency", "throughput_tps"}
T4_VRAM_LIMIT_GB = 15.0


def load_results(results_dir: Path) -> list[dict[str, Any]]:
    """Load and sort all valid benchmark result JSON files in results_dir."""
    records: list[dict[str, Any]] = []
    if not results_dir.exists():
        return records

    for json_path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] Skipping unreadable JSON {json_path.name}: {exc}", file=sys.stderr)
            continue
        if isinstance(data, dict) and REQUIRED_KEYS.issubset(data.keys()):
            records.append(data)

    records.sort(
        key=lambda r: (
            str(r.get("engine", "")).lower(),
            str(r.get("quantization", "")).lower(),
            int(r.get("concurrency", 0)),
            str(r.get("model_id", "")),
        )
    )
    return records


def build_markdown_report(records: list[dict[str, Any]]) -> str:
    """Render results into a clean GitHub-Flavored Markdown comparison report."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = [
        "# Colab T4 LLMOps Quantization Benchmark Report",
        "",
        f"_Generated automatically on {generated_at} ({len(records)} run(s))._",
        "",
    ]

    if not records:
        lines.append("No benchmark JSON results found in `results/`. Run `benchmarks/run_benchmark.py` first.")
        lines.append("")
        return "\n".join(lines)

    lines.extend(
        [
            "| Engine | Quantization | Model | Concurrency | Peak VRAM (GB) | Throughput (tok/s) | Avg TTFT (ms) | Avg ITL (ms) | SLA Gate |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for rec in records:
        engine = str(rec.get("engine", "unknown"))
        quant = str(rec.get("quantization", "unknown"))
        model = str(rec.get("model_id", "unknown"))
        conc = int(rec.get("concurrency", 0))
        peak_vram_gb = float(rec.get("peak_vram_gb", 0.0))
        tps = float(rec.get("throughput_tps", 0.0))
        ttft = float(rec.get("avg_ttft_ms", 0.0))
        itl = float(rec.get("avg_itl_ms", 0.0))
        sla = "PASS" if rec.get("sla_passed", False) else "FAIL"

        vram_display = f"{peak_vram_gb:.2f}" if peak_vram_gb > 0 else "N/A"
        lines.append(
            f"| `{engine}` | `{quant}` | `{model}` | {conc} | {vram_display} | **{tps:.2f}** | {ttft:.1f} | {itl:.2f} | {sla} |"
        )

    best_tps = max(records, key=lambda r: float(r.get("throughput_tps", 0.0)))
    vram_records = [r for r in records if float(r.get("peak_vram_gb", 0.0)) > 0.0]
    best_vram = min(vram_records, key=lambda r: float(r.get("peak_vram_gb", 0.0))) if vram_records else None
    passed_count = sum(1 for r in records if r.get("sla_passed", False))

    lines.extend(
        [
            "",
            "## Winner Summary",
            "",
            (
                f"- **Highest Throughput:** `{best_tps['engine']}` / `{best_tps['quantization']}` "
                f"(`{best_tps['model_id']}`, c={best_tps['concurrency']}) at "
                f"**{float(best_tps['throughput_tps']):.2f} tok/s** "
                f"(Avg TTFT: {float(best_tps.get('avg_ttft_ms', 0.0)):.1f} ms)."
            ),
        ]
    )

    if best_vram is not None:
        lines.append(
            f"- **Lowest Peak VRAM:** `{best_vram['engine']}` / `{best_vram['quantization']}` "
            f"(`{best_vram['model_id']}`, c={best_vram['concurrency']}) using "
            f"**{float(best_vram['peak_vram_gb']):.2f} GB** "
            f"({float(best_vram.get('peak_vram_mb', 0.0)):.0f} MiB of 15 GB T4 limit)."
        )
    else:
        lines.append("- **Lowest Peak VRAM:** Telemetry unavailable (no runs included `--vram-url`).")

    lines.extend(
        [
            f"- **SLA Gate Pass Rate:** {passed_count}/{len(records)} runs passed configured thresholds.",
            "",
            "![Benchmark Comparison Chart](benchmark_chart.png)",
            "",
        ]
    )
    return "\n".join(lines)


def generate_chart(records: list[dict[str, Any]], output_path: Path) -> None:
    """Generate a high-DPI dual-panel PNG chart for Peak VRAM and Aggregate Throughput."""
    if not records:
        return

    labels = [
        f"{r['engine']}\n{r['quantization']}\nc={r['concurrency']}"
        for r in records
    ]
    vram_gb = [float(r.get("peak_vram_gb", 0.0)) for r in records]
    tps_vals = [float(r.get("throughput_tps", 0.0)) for r in records]
    colors = ["#2563eb" if str(r.get("engine")).lower() == "vllm" else "#059669" for r in records]

    fig_width = max(12.0, len(records) * 1.6 + 4.0)
    fig, (ax_vram, ax_tps) = plt.subplots(1, 2, figsize=(fig_width, 5.6), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    x_pos = list(range(len(records)))

    # Left panel: Peak VRAM (GB)
    bars_vram = ax_vram.bar(x_pos, vram_gb, color=colors, edgecolor="#1e293b", linewidth=0.8, width=0.58)
    ax_vram.axhline(
        T4_VRAM_LIMIT_GB,
        color="#dc2626",
        linestyle="--",
        linewidth=1.6,
        label="NVIDIA T4 15 GB VRAM Limit",
    )
    ax_vram.set_title("Peak GPU VRAM Usage (GB)", fontsize=12, fontweight="bold", pad=12)
    ax_vram.set_ylabel("Peak VRAM (GB)", fontsize=10)
    ax_vram.set_xticks(x_pos)
    ax_vram.set_xticklabels(labels, fontsize=9)
    max_vram_y = max(max(vram_gb, default=0.0) * 1.18, T4_VRAM_LIMIT_GB * 1.12)
    ax_vram.set_ylim(0, max_vram_y)
    ax_vram.grid(axis="y", linestyle=":", alpha=0.6)
    ax_vram.legend(loc="upper right", fontsize=8.5)

    for bar, val in zip(bars_vram, vram_gb):
        label_text = f"{val:.2f} GB" if val > 0 else "N/A"
        ax_vram.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_vram_y * 0.015,
            label_text,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Right panel: Aggregate Throughput (tok/s)
    bars_tps = ax_tps.bar(x_pos, tps_vals, color=colors, edgecolor="#1e293b", linewidth=0.8, width=0.58)
    ax_tps.set_title("Aggregate Throughput (tokens/sec)", fontsize=12, fontweight="bold", pad=12)
    ax_tps.set_ylabel("Throughput (tok/s)", fontsize=10)
    ax_tps.set_xticks(x_pos)
    ax_tps.set_xticklabels(labels, fontsize=9)
    max_tps_y = max(max(tps_vals, default=1.0) * 1.2, 10.0)
    ax_tps.set_ylim(0, max_tps_y)
    ax_tps.grid(axis="y", linestyle=":", alpha=0.6)

    for bar, val in zip(bars_tps, tps_vals):
        ax_tps.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_tps_y * 0.015,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Engine color legend at figure level
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#2563eb", edgecolor="#1e293b", label="vLLM"),
        Patch(facecolor="#059669", edgecolor="#1e293b", label="SGLang"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle("Colab T4 LLMOps Benchmark — VRAM vs. Throughput", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Markdown report and PNG chart from benchmark JSON files.")
    parser.add_argument("--results-dir", default="results", help="Directory containing benchmark JSON files (default: results)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    records = load_results(results_dir)
    report_md = build_markdown_report(records)
    report_path = results_dir / "BENCHMARK_REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"Wrote Markdown report: {report_path} ({len(records)} benchmark record(s))")

    if records:
        chart_path = results_dir / "benchmark_chart.png"
        generate_chart(records, chart_path)
        print(f"Wrote chart image: {chart_path}")
    else:
        print("Skipped chart generation because no benchmark JSON files were found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
