#!/usr/bin/env python
# coding=utf-8
"""
为VITRA数据集创建训练/验证集划分索引文件

使用方法:
    python scripts/create_vitra_split.py --train_ratio 0.9 --seed 42
"""

import argparse
import json
import numpy as np
from pathlib import Path
import sys

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def create_vitra_split(annotation_file: str, train_ratio: float = 0.9, 
                       output_dir: str = None, seed: int = 42):
    """为VITRA数据集创建训练/验证集划分
    
    Args:
        annotation_file: episode_frame_index.npz文件路径
        train_ratio: 训练集比例（默认0.9）
        output_dir: 索引文件保存目录（默认与annotation_file同级）
        seed: 随机种子
    
    Returns:
        train_indices, val_indices: 训练集和验证集的episode索引列表
    """
    annotation_file = Path(annotation_file)
    
    if not annotation_file.exists():
        raise FileNotFoundError(f"未找到标注文件: {annotation_file}")
    
    # 加载VITRA的episode索引
    data = np.load(annotation_file, allow_pickle=True)
    
    # 获取所有唯一的episode_id
    index_to_episode_id = data['index_to_episode_id']
    unique_episodes = sorted(set(index_to_episode_id))
    total_episodes = len(unique_episodes)
    
    print(f"VITRA数据集划分")
    print(f"标注文件: {annotation_file}")
    print(f"总Episodes数: {total_episodes}")
    
    # 生成随机索引
    np.random.seed(seed)
    episode_indices = np.arange(total_episodes)
    np.random.shuffle(episode_indices)
    
    # 划分
    train_size = int(total_episodes * train_ratio)
    train_episode_ids = [unique_episodes[i] for i in episode_indices[:train_size]]
    val_episode_ids = [unique_episodes[i] for i in episode_indices[train_size:]]
    
    # 统计每个episode包含的帧数
    train_frames = 0
    val_frames = 0
    
    # 创建episode到帧数的映射
    episode_frame_count = {}
    for idx, ep_id in enumerate(index_to_episode_id):
        if ep_id not in episode_frame_count:
            episode_frame_count[ep_id] = 0
        episode_frame_count[ep_id] += 1
    
    for ep_id in train_episode_ids:
        train_frames += episode_frame_count.get(ep_id, 0)
    
    for ep_id in val_episode_ids:
        val_frames += episode_frame_count.get(ep_id, 0)
    
    print(f"训练集Episodes数: {len(train_episode_ids)}")
    print(f"验证集Episodes数: {len(val_episode_ids)}")
    print(f"划分比例: {len(train_episode_ids)/total_episodes:.2%} / {len(val_episode_ids)/total_episodes:.2%}")
    print(f"训练集总帧数: {train_frames}")
    print(f"验证集总帧数: {val_frames}")
    
    # 保存索引文件
    if output_dir is None:
        output_dir = annotation_file.parent
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    split_info = {
        'annotation_file': str(annotation_file),
        'total_episodes': total_episodes,
        'train_size': len(train_episode_ids),
        'val_size': len(val_episode_ids),
        'train_ratio': train_ratio,
        'seed': seed,
        'train_episode_ids': train_episode_ids,
        'val_episode_ids': val_episode_ids,
        'train_frames': int(train_frames),
        'val_frames': int(val_frames)
    }
    
    split_file = output_dir / 'vitra_train_val_split.json'
    with open(split_file, 'w') as f:
        json.dump(split_info, f, indent=2)
    
    print(f"\n索引文件已保存到: {split_file}")
    
    return train_episode_ids, val_episode_ids


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='为VITRA数据集创建训练/验证集划分')
    parser.add_argument('--annotation_file', type=str, 
                       default='/path/to/workspace/data/VITRA/Annotation/ssv2/episode_frame_index.npz',
                       help='episode_frame_index.npz文件路径')
    parser.add_argument('--train_ratio', type=float, default=0.9, help='训练集比例')
    parser.add_argument('--output_dir', type=str, default=None, 
                       help='索引文件保存目录（默认与annotation_file同级）')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    
    args = parser.parse_args()
    
    create_vitra_split(
        annotation_file=args.annotation_file,
        train_ratio=args.train_ratio,
        output_dir=args.output_dir,
        seed=args.seed
    )
