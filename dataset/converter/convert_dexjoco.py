"""
Convert DexJoCo LeRobot Allegro datasets to the project D324 format.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dataset.converter.dexjoco_converter import (  # noqa: E402
    SOURCE_SUBSETS,
    DexJoCoConverter,
    convert_one_episode_for_smoke,
    default_allegro_model_path,
    download_allegro_model,
    smoke_check_output,
    validate_allegro_model,
)


def parse_args():
    project_root = Path(__file__).resolve().parent.parent.parent
    data_root = project_root.parent / "data" / "DexJoCo-Datasets-LeRobot"
    output_root = project_root / "processed_data" / "DexJoCo-Datasets-LeRobot-converted"

    parser = argparse.ArgumentParser(description="转换 DexJoCo Allegro LeRobot 数据集")
    parser.add_argument("--input_path", type=str, default=str(data_root), help="DexJoCo-Datasets-LeRobot 根目录")
    parser.add_argument("--output_path", type=str, default=str(output_root), help="转换输出目录")
    parser.add_argument(
        "--allegro_model_path",
        type=str,
        default=str(default_allegro_model_path()),
        help="官方 MuJoCo Menagerie wonik_allegro 模型目录",
    )
    parser.add_argument(
        "--download_allegro_model",
        action="store_true",
        help="下载官方 MuJoCo Menagerie Allegro MJCF 和 assets 到 allegro_model_path",
    )
    parser.add_argument("--overwrite_model", action="store_true", help="重新下载并覆盖已有 Allegro 模型文件")
    parser.add_argument(
        "--subsets",
        type=str,
        nargs="+",
        default=SOURCE_SUBSETS,
        help="要读取的源子集",
    )
    parser.add_argument("--task", action="append", default=None, help="只转换指定任务，可重复传入")
    parser.add_argument("--num_workers", type=int, default=4, help="多进程 worker 数量")
    parser.add_argument(
        "--parallel_mode",
        type=str,
        default="auto",
        choices=["auto", "global", "task", "serial"],
        help="并行调度模式",
    )
    parser.add_argument("--start_from_task", type=str, default=None, help="从指定 task_id 开始转换")
    parser.add_argument("--resume", action="store_true", help="跳过已完成任务，未完成任务自动重跑")
    parser.add_argument("--target_image_size", type=int, default=224, help="输出视频帧尺寸")
    parser.add_argument("--fps", type=float, default=30.0, help="输出视频 FPS")
    parser.add_argument("--max_episodes_per_task", type=int, default=None, help="每个任务最多转换多少 episode")
    parser.add_argument("--max_frames_per_episode", type=int, default=None, help="每个 episode 最多转换多少帧")
    parser.add_argument(
        "--parquet_cache_size",
        type=int,
        default=2,
        help="每个 worker 缓存多少个源 task parquet 表；0 表示关闭缓存",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="只转换每个指定任务的 1 个 episode，并运行格式校验",
    )
    parser.add_argument(
        "--skip_videos",
        action="store_true",
        help="仅用于 FK/parquet 调试：写入黑色视频占位，不读取源 AV1 视频",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.allegro_model_path)

    print("=" * 80)
    print("开始转换 DexJoCo Allegro 数据集")
    print("=" * 80)
    print(f"输入路径: {args.input_path}")
    print(f"输出路径: {args.output_path}")
    print(f"Allegro 模型: {model_path}")
    print(f"源子集: {args.subsets}")
    print(f"任务过滤: {args.task}")
    print(f"num_workers: {args.num_workers}")
    print(f"parallel_mode: {args.parallel_mode}")
    print(f"resume: {args.resume}")
    print(f"skip_videos: {args.skip_videos}")

    if args.download_allegro_model:
        download_allegro_model(model_path, overwrite=args.overwrite_model)
    validate_allegro_model(model_path)

    converter = DexJoCoConverter(
        input_path=args.input_path,
        output_path=args.output_path,
        allegro_model_path=str(model_path),
        subsets=args.subsets,
        task_filter=args.task,
        target_image_size=args.target_image_size,
        fps=args.fps,
        num_workers=args.num_workers,
        parallel_mode=args.parallel_mode,
        start_from_task=args.start_from_task,
        resume=args.resume,
        max_episodes_per_task=1 if args.smoke else args.max_episodes_per_task,
        max_frames_per_episode=args.max_frames_per_episode,
        parquet_cache_size=args.parquet_cache_size,
        skip_videos=args.skip_videos,
        apply_camera_alignment=False,
        apply_augmentation=False,
    )

    if args.smoke:
        tasks = args.task or ["pick_bucket", "bimanual_assembly"]
        for task_id in tasks:
            task_output = convert_one_episode_for_smoke(converter, task_id)
            report = smoke_check_output(task_output)
            print(f"✅ smoke ok: {task_id} -> {report}")
        converter.save_dataset_meta(converter.identify_tasks())
        return 0

    converter.convert_dataset()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
