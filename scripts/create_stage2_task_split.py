#!/usr/bin/env python
# coding=utf-8
"""
Stage-2 任务级别数据集划分脚本

功能：
- 按数据集级别划分任务（而非每个任务内部划分episodes）
- 随机选择指定比例的任务作为验证集
- 保存划分结果到 dataset_task_split.json

使用方法:
    python scripts/create_stage2_task_split.py \
        --dataset_paths /path/to/H2O /path/to/ARCTIC ... \
        --val_ratio 0.1 \
        --seed 42 \
        --output_dir /path/to/splits
"""

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Set


def _tasks_from_dataset_meta(dataset_path: Path) -> List[str]:
    """Read task ids from dataset_meta.json when task directories do not use task_* names."""
    meta_path = dataset_path / "dataset_meta.json"
    if not meta_path.exists():
        return []

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as exc:
        print(f"  ⚠️  无法读取 dataset_meta.json: {exc}")
        return []

    tasks = []
    for item in meta.get("task_list", []):
        task_id = item.get("task_id") if isinstance(item, dict) else None
        if not task_id:
            continue
        task_dir = dataset_path / task_id
        if task_dir.is_dir():
            tasks.append(task_id)
        else:
            print(f"  ⚠️  dataset_meta 中的任务目录不存在: {task_dir}")
    return sorted(tasks)


def scan_dataset_tasks(dataset_path: str) -> List[str]:
    """扫描数据集下的所有任务目录
    
    Args:
        dataset_path: 数据集根目录路径
        
    Returns:
        任务ID列表（任务目录名）
    """
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        return []
    
    tasks = [
        d.name for d in dataset_path.iterdir()
        if d.is_dir() and d.name.startswith('task_')
    ]
    if tasks:
        return sorted(tasks)

    tasks = _tasks_from_dataset_meta(dataset_path)
    if tasks:
        return tasks

    tasks = [
        d.name for d in dataset_path.iterdir()
        if d.is_dir() and (d / "meta" / "episodes.jsonl").exists()
    ]
    return sorted(tasks)


def create_task_split(
    all_tasks: List[str],
    val_ratio: float,
    seed: int,
    dataset_name: str
) -> Dict:
    """创建任务级别划分
    
    Args:
        all_tasks: 所有任务ID列表
        val_ratio: 验证集任务比例
        seed: 随机种子
        dataset_name: 数据集名称（用于日志）
        
    Returns:
        划分结果字典
    """
    if not all_tasks:
        return {
            "dataset_name": dataset_name,
            "total_tasks": 0,
            "train_tasks": [],
            "val_tasks": [],
            "val_ratio": val_ratio,
            "seed": seed,
        }
    
    # 设置随机种子
    random.seed(seed)
    
    # 打乱任务顺序
    shuffled_tasks = all_tasks.copy()
    random.shuffle(shuffled_tasks)
    
    # 计算验证集任务数（向上取整，至少1个，但不能全部）
    val_size = math.ceil(len(shuffled_tasks) * val_ratio)
    val_size = max(1, min(val_size, len(shuffled_tasks) - 1))
    
    val_tasks = shuffled_tasks[:val_size]
    train_tasks = shuffled_tasks[val_size:]
    
    result = {
        "dataset_name": dataset_name,
        "total_tasks": len(all_tasks),
        "train_tasks": train_tasks,
        "val_tasks": val_tasks,
        "train_task_count": len(train_tasks),
        "val_task_count": len(val_tasks),
        "val_ratio": val_ratio,
        "seed": seed,
    }
    
    return result


def save_split_file(split_result: Dict, output_path: str):
    """保存划分结果到文件
    
    Args:
        split_result: 划分结果字典
        output_path: 输出文件路径
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(split_result, f, indent=2, ensure_ascii=False)
    
    print(f"  ✅ 划分文件已保存: {output_path}")


def create_stage2_task_splits(args):
    """主函数：创建Stage-2任务级别划分"""
    
    print("=" * 60)
    print("Stage-2 任务级别数据集划分")
    print("=" * 60)
    print(f"验证集比例: {args.val_ratio}")
    print(f"随机种子: {args.seed}")
    print(f"输出目录: {args.output_dir}")
    print("")
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 汇总统计
    total_stats = {
        "total_datasets": 0,
        "total_tasks": 0,
        "total_train_tasks": 0,
        "total_val_tasks": 0,
    }
    
    all_splits = {}
    
    for dataset_path in args.dataset_paths:
        dataset_path = Path(dataset_path)
        dataset_name = dataset_path.name
        
        print(f"处理数据集: {dataset_name}")
        
        if not dataset_path.exists():
            print(f"  ⚠️  路径不存在，跳过: {dataset_path}")
            continue
        
        # 扫描任务
        tasks = scan_dataset_tasks(str(dataset_path))
        print(f"  发现 {len(tasks)} 个任务")
        
        if not tasks:
            print(f"  ⚠️  没有任务，跳过")
            continue
        
        # 创建划分
        split_result = create_task_split(
            tasks,
            args.val_ratio,
            args.seed,
            dataset_name
        )
        
        # 保存划分文件（每个数据集一个文件）
        split_file = output_dir / f"{dataset_name}_task_split.json"
        save_split_file(split_result, str(split_file))
        
        # 保存到汇总
        all_splits[dataset_name] = split_result
        
        # 更新统计
        total_stats["total_datasets"] += 1
        total_stats["total_tasks"] += split_result["total_tasks"]
        total_stats["total_train_tasks"] += split_result["train_task_count"]
        total_stats["total_val_tasks"] += split_result["val_task_count"]
        
        print(f"  训练任务: {split_result['train_task_count']}")
        print(f"  验证任务: {split_result['val_task_count']}")
        print("")
    
    # 保存汇总文件
    summary = {
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "datasets": all_splits,
        "statistics": total_stats,
    }
    
    summary_file = output_dir / "stage2_task_split_summary.json"
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print("=" * 60)
    print("划分完成！")
    print("=" * 60)
    print(f"数据集总数: {total_stats['total_datasets']}")
    print(f"任务总数: {total_stats['total_tasks']}")
    print(f"  - 训练任务: {total_stats['total_train_tasks']}")
    print(f"  - 验证任务: {total_stats['total_val_tasks']}")
    print("")
    print(f"划分文件位置: {output_dir}")
    print(f"  - 各数据集划分: {output_dir}/*_task_split.json")
    print(f"  - 汇总文件: {summary_file}")
    print("")
    print("使用方式:")
    print("  1. 在配置文件中设置: task_split_file: /path/to/splits")
    print("  2. 启用任务级别划分: split_by_task: true")
    print("=" * 60)


def parse_args():
    parser = argparse.ArgumentParser(
        description="创建Stage-2任务级别数据集划分"
    )
    parser.add_argument(
        "--dataset_paths",
        nargs="+",
        required=True,
        help="数据集路径列表"
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.1,
        help="验证集任务比例 (默认: 0.1)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子 (默认: 42)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/path/to/workspace/Dex/splits",
        help="划分文件输出目录"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    create_stage2_task_splits(args)
