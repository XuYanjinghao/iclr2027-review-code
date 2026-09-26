#!/usr/bin/env python
# coding=utf-8
"""
为任务级LeRobot数据集创建训练/验证集划分

数据组织结构:
dataset_root/
├── task_P0001_xxxx/
│   ├── meta/episodes.jsonl
│   └── ...
├── task_P0002_yyyy/
│   └── ...
└── dataset_meta.json

为每个任务子目录生成 train_val_split.json 文件
"""

import argparse
import json
import math
import numpy as np
from pathlib import Path
import sys


def discover_task_dirs(dataset_path: Path):
    """发现数据集下的任务目录，兼容 task_* 和 dataset_meta.task_list 两种格式。"""
    # 旧格式：任务目录统一以 task_ 开头。
    task_dirs = sorted([
        d for d in dataset_path.iterdir()
        if d.is_dir() and d.name.startswith('task_')
    ])
    if task_dirs:
        return task_dirs

    # 新/转换格式：任务名可能不带 task_ 前缀，例如 DexJoCo 的 bimanual_assembly。
    dataset_meta = dataset_path / "dataset_meta.json"
    if dataset_meta.exists():
        try:
            with open(dataset_meta, "r", encoding="utf-8") as f:
                meta = json.load(f)
            dirs = []
            for item in meta.get("task_list", []):
                task_id = item.get("task_id") if isinstance(item, dict) else None
                if not task_id:
                    continue
                task_dir = dataset_path / task_id
                if task_dir.is_dir():
                    dirs.append(task_dir)
                else:
                    print(f"  ⚠️  dataset_meta 中的任务目录不存在: {task_dir}")
            if dirs:
                return sorted(dirs)
        except Exception as e:
            print(f"  ⚠️  无法读取 dataset_meta.json: {e}")

    # 兜底：只要子目录里有 meta/episodes.jsonl，就认为是任务目录。
    return sorted([
        d for d in dataset_path.iterdir()
        if d.is_dir() and (d / "meta" / "episodes.jsonl").exists()
    ])


def create_task_split(task_path: Path, train_ratio: float = 0.9, seed: int = 42):
    """为单个任务目录创建划分
    
    Args:
        task_path: 任务目录路径 (如 /path/to/dataset/task_P0001_xxxx)
        train_ratio: 训练集比例
        seed: 随机种子
    """
    # 读取episodes.jsonl获取总episode数
    episodes_file = task_path / "meta" / "episodes.jsonl"
    if not episodes_file.exists():
        print(f"  ⚠️  跳过: 未找到episodes文件 {episodes_file}")
        return None
    
    # 读取所有episodes
    episodes = []
    try:
        with open(episodes_file, 'r') as f:
            for line in f:
                episodes.append(json.loads(line))
    except Exception as e:
        print(f"  ⚠️  跳过: 无法读取episodes文件: {e}")
        return None
    
    total_episodes = len(episodes)
    if total_episodes == 0:
        print(f"  ⚠️  跳过: 无有效episodes")
        return None
    
    # 提取实际的 episode_index（而不是假设从0开始的序号）
    episode_indices = [ep['episode_index'] for ep in episodes]
    
    # 生成随机打乱的序号（用于打乱episodes列表）
    np.random.seed(seed)
    shuffled_positions = np.arange(total_episodes)
    np.random.shuffle(shuffled_positions)
    
    # 划分：使用向上取整确保至少有1个训练样本（当total_episodes > 0时）
    train_size = math.ceil(total_episodes * train_ratio)
    # 确保至少有1个训练样本和至少1个验证样本（如果总数>=2）
    if total_episodes == 1:
        # 只有1个episode：全部作为训练集
        train_size = 1
    elif train_size == total_episodes:
        # 防止验证集为空：至少留1个给验证集
        train_size = total_episodes - 1
    
    # 使用实际的 episode_index 而不是序号
    train_indices = sorted([episode_indices[i] for i in shuffled_positions[:train_size]])
    val_indices = sorted([episode_indices[i] for i in shuffled_positions[train_size:]])
    
    # 统计帧数（使用打乱后的位置索引）
    train_frames = sum(episodes[i].get('num_frames', episodes[i].get('length', 0)) for i in shuffled_positions[:train_size])
    val_frames = sum(episodes[i].get('num_frames', episodes[i].get('length', 0)) for i in shuffled_positions[train_size:])
    
    # 保存划分文件
    split_info = {
        'task_path': str(task_path),
        'task_name': task_path.name,
        'total_episodes': total_episodes,
        'train_size': len(train_indices),
        'val_size': len(val_indices),
        'train_ratio': train_ratio,
        'seed': seed,
        'train_indices': train_indices,
        'val_indices': val_indices,
        'train_frames': train_frames,
        'val_frames': val_frames,
    }
    
    split_file = task_path / 'train_val_split.json'
    with open(split_file, 'w') as f:
        json.dump(split_info, f, indent=2)
    
    print(f"  ✅ {task_path.name}: {total_episodes} episodes → 训练{len(train_indices)} / 验证{len(val_indices)}")
    
    return split_info


def create_dataset_task_splits(dataset_path: Path, train_ratio: float = 0.9, seed: int = 42):
    """为数据集下的所有任务目录创建划分
    
    Args:
        dataset_path: 数据集根目录 (如 /path/to/ARCTIC)
        train_ratio: 训练集比例
        seed: 随机种子
    """
    print(f"\n{'='*70}")
    print(f"数据集: {dataset_path.name}")
    print(f"{'='*70}")
    
    # 扫描所有任务子目录
    task_dirs = discover_task_dirs(dataset_path)
    
    if not task_dirs:
        print(f"⚠️  未找到任务子目录")
        return
    
    print(f"找到 {len(task_dirs)} 个任务目录")
    
    # 为每个任务创建划分
    success_count = 0
    total_train_episodes = 0
    total_val_episodes = 0
    total_train_frames = 0
    total_val_frames = 0
    
    for task_dir in task_dirs:
        split_info = create_task_split(task_dir, train_ratio, seed)
        if split_info:
            success_count += 1
            total_train_episodes += split_info['train_size']
            total_val_episodes += split_info['val_size']
            total_train_frames += split_info['train_frames']
            total_val_frames += split_info['val_frames']
    
    print(f"\n{'='*70}")
    print(f"✅ 完成: {success_count}/{len(task_dirs)} 个任务")
    print(f"   总训练episodes: {total_train_episodes} ({total_train_frames} 帧)")
    print(f"   总验证episodes: {total_val_episodes} ({total_val_frames} 帧)")
    print(f"{'='*70}")


def create_multi_dataset_task_splits(dataset_paths: list, train_ratio: float = 0.9, seed: int = 42):
    """为多个数据集创建任务级划分
    
    Args:
        dataset_paths: 数据集根目录列表
        train_ratio: 训练集比例
        seed: 随机种子
    """
    print(f"\n{'#'*70}")
    print(f"为 {len(dataset_paths)} 个数据集创建任务级训练/验证集划分")
    print(f"训练集比例: {train_ratio}")
    print(f"随机种子: {seed}")
    print(f"{'#'*70}")
    
    all_stats = []
    
    for dataset_path in dataset_paths:
        dataset_path = Path(dataset_path)
        
        if not dataset_path.exists():
            print(f"\n⚠️  跳过不存在的路径: {dataset_path}")
            continue
        
        create_dataset_task_splits(dataset_path, train_ratio, seed)
    
    print(f"\n{'#'*70}")
    print(f"✅ 所有数据集划分完成!")
    print(f"{'#'*70}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='为任务级LeRobot数据集创建训练/验证集划分')
    parser.add_argument('--dataset_path', type=str, help='单个数据集路径')
    parser.add_argument('--dataset_paths', type=str, nargs='+', help='多个数据集路径')
    parser.add_argument('--train_ratio', type=float, default=0.9, help='训练集比例 (默认0.9)')
    parser.add_argument('--seed', type=int, default=42, help='随机种子 (默认42)')
    
    args = parser.parse_args()
    
    if args.dataset_paths:
        # 处理多个数据集
        create_multi_dataset_task_splits(
            dataset_paths=args.dataset_paths,
            train_ratio=args.train_ratio,
            seed=args.seed
        )
    elif args.dataset_path:
        # 处理单个数据集
        create_dataset_task_splits(
            dataset_path=Path(args.dataset_path),
            train_ratio=args.train_ratio,
            seed=args.seed
        )
    else:
        parser.error("必须提供 --dataset_path 或 --dataset_paths")
