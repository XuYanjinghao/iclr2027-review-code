#!/usr/bin/env python3
"""Aggregate independently measured EgoDex hand benchmark runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", help="Benchmark results.json files")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def metric_range(rows: list[dict[str, Any]], key: str) -> list[float] | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return [min(values), max(values)] if values else None


def main() -> None:
    args = parse_args()
    payloads = [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.results]
    methods = [row["method"] for row in payloads[0]["results"]]
    aggregate = []
    for method in methods:
        rows = [
            next(row for row in payload["results"] if row["method"] == method)
            for payload in payloads
        ]
        total_frames = sum(int(row["frames"]) for row in rows)
        total_seconds = sum(float(row["run_seconds"]) for row in rows)
        aggregate.append(
            {
                "method": method,
                "canonical_d324_compatible": rows[0]["canonical_d324_compatible"],
                "runs": len(rows),
                "episodes": sum(int(row["episodes"]) for row in rows),
                "frames": total_frames,
                "run_seconds": total_seconds,
                "frames_per_second": total_frames / total_seconds,
                "valid_frame_rate_weighted": sum(
                    float(row["valid_frame_rate"]) * int(row["frames"]) for row in rows
                ) / total_frames,
                "fit_rmse_median_mm_range": metric_range(rows, "fit_rmse_median_mm"),
                "fit_rmse_p95_mm_range": metric_range(rows, "fit_rmse_p95_mm"),
                "rotation_error_vs_full_median_deg_range": metric_range(
                    rows, "rotation_error_vs_full_median_deg"
                ),
                "rotation_error_vs_full_p95_deg_range": metric_range(
                    rows, "rotation_error_vs_full_p95_deg"
                ),
                "mano_fk_consistency_rmse_median_mm_range": metric_range(
                    rows, "mano_fk_consistency_rmse_median_mm"
                ),
                "mano_fk_consistency_rmse_p95_mm_range": metric_range(
                    rows, "mano_fk_consistency_rmse_p95_mm"
                ),
                "joint_temporal_jitter_median_mm_per_frame2_range": metric_range(
                    rows, "joint_temporal_jitter_median_mm_per_frame2"
                ),
            }
        )
    baseline_fps = aggregate[0]["frames_per_second"]
    for row in aggregate:
        row["speedup_vs_full"] = row["frames_per_second"] / baseline_fps

    output = {
        "source_results": args.results,
        "runs": len(payloads),
        "total_unique_benchmark_episodes": sum(
            len(payload["samples"]) for payload in payloads
        ),
        "total_benchmark_frames": sum(
            sum(int(sample["benchmark_frames"]) for sample in payload["samples"])
            for payload in payloads
        ),
        "aggregation_note": (
            "FPS uses total frames / total measured runtime. Valid rate is frame-weighted. "
            "Quantiles are reported as the range of independently measured run quantiles; "
            "they are not fabricated pooled quantiles."
        ),
        "results": aggregate,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    def show_range(value: list[float] | None, digits: int = 2) -> str:
        if value is None:
            return "N/A"
        return f"{value[0]:.{digits}f}–{value[1]:.{digits}f}"

    lines = [
        "# EgoDex hand-representation benchmark: two-run aggregate",
        "",
        f"- Runs: {output['runs']}",
        f"- Episodes: {output['total_unique_benchmark_episodes']}",
        f"- Frames: {output['total_benchmark_frames']}",
        "- FPS is measured hand-representation conversion only; video and SHA256 are excluded.",
        "- Quantile cells show the range across the two independent stratified samples.",
        "",
        "| Method | D324 | FPS | Speedup | RMSE median (mm) | Valid rate | "
        "Rotation Δ median (deg) | FK consistency median (mm) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregate:
        lines.append(
            f"| {row['method']} | {row['canonical_d324_compatible']} | "
            f"{row['frames_per_second']:.2f} | {row['speedup_vs_full']:.2f}× | "
            f"{show_range(row['fit_rmse_median_mm_range'])} | "
            f"{100 * row['valid_frame_rate_weighted']:.2f}% | "
            f"{show_range(row['rotation_error_vs_full_median_deg_range'])} | "
            f"{show_range(row['mano_fk_consistency_rmse_median_mm_range'])} |"
        )
    output_path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
