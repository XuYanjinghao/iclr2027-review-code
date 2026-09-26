"""Run a bounded EgoDex conversion benchmark before a full five-part job."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.converter.egodex_converter import EgoDexConverter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/data/archive/anonymous/egodex")
    parser.add_argument("--output", required=True)
    parser.add_argument("--mano-model-path", default="../weights/MANO")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-videos", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output).expanduser().resolve()
    converter = EgoDexConverter(
        input_path=args.input,
        output_path=str(output),
        mano_model_path=args.mano_model_path,
        target_image_size=384,
        fps=30,
        num_workers=1,
        worker_device=args.device,
        parallel_mode="serial",
        resume=True,
        require_all_parts=False,
        skip_videos=args.skip_videos,
        min_free_gb=1,
    )
    all_tasks = converter.identify_tasks()
    selected: dict[str, list[dict]] = defaultdict(list)
    remaining = max(1, int(args.episodes))
    for task_id, episodes in all_tasks.items():
        take = min(remaining, len(episodes))
        selected[task_id].extend(episodes[:take])
        remaining -= take
        if remaining == 0:
            break
    selected_count = sum(len(items) for items in selected.values())
    if selected_count == 0:
        raise SystemExit("No paired EgoDex episodes found")

    before = shutil.disk_usage(output).free
    started = time.perf_counter()
    summaries = [
        converter._convert_task(task_id, episodes)
        for task_id, episodes in selected.items()
    ]
    elapsed = time.perf_counter() - started
    used = max(0, before - shutil.disk_usage(output).free)
    total_available = sum(len(items) for items in all_tasks.values())
    report = {
        "sample_episodes": selected_count,
        "elapsed_seconds": elapsed,
        "episodes_per_hour": selected_count / max(elapsed, 1e-6) * 3600,
        "sample_output_bytes": used,
        "bytes_per_episode": used / selected_count,
        "full_episode_count": total_available,
        "estimated_full_hours": elapsed / selected_count * total_available / 3600,
        "estimated_full_output_bytes": used / selected_count * total_available,
        "tasks": summaries,
    }
    report_path = output / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved: {report_path}")


if __name__ == "__main__":
    main()
