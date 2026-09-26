"""
数据集划分工具：使用索引文件方法划分训练集和验证集（LeRobot格式）
"""
import numpy as np
from pathlib import Path
import json


def _load_episodes(dataset_path: Path) -> list[dict]:
    """从数据集目录加载episodes信息，支持两种格式：
    1. meta/episodes.jsonl (LeRobot标准格式)
    2. dataset_meta.json (自定义格式，task_list包含num_episodes)
    """
    episodes_file = dataset_path / "meta" / "episodes.jsonl"
    if episodes_file.exists():
        episodes = []
        with open(episodes_file, 'r') as f:
            for line in f:
                episodes.append(json.loads(line))
        return episodes

    meta_file = dataset_path / "dataset_meta.json"
    if meta_file.exists():
        with open(meta_file, 'r') as f:
            meta = json.load(f)
        total = meta.get('total_episodes', 0)
        if total > 0:
            return [{'length': 0} for _ in range(total)]
        task_list: list[dict] = meta.get('task_list', [])
        episodes = []
        for task in task_list:
            num = task.get('num_episodes', 0)
            for _ in range(num):
                episodes.append({'length': 0})
        return episodes

    raise FileNotFoundError(
        f"未找到episodes文件: {episodes_file} 或 {meta_file}"
    )


def create_train_val_split(dataset_path: str, train_ratio: float = 0.9, 
                           output_dir: str = None, seed: int = 42):
    """创建训练集/验证集划分索引文件（LeRobot格式）
    
    Args:
        dataset_path: LeRobot数据集路径（如 /path/to/TACO）
        train_ratio: 训练集比例（默认0.9）
        output_dir: 索引文件保存目录（默认与dataset_path同级）
        seed: 随机种子
    
    Returns:
        train_indices, val_indices: 训练集和验证集的episode索引列表
    """
    dataset_path = Path(dataset_path)
    
    episodes = _load_episodes(dataset_path)
    total_episodes = len(episodes)
    print(f"数据集: {dataset_path.name}")
    print(f"总Episodes数: {total_episodes}")
    
    # 生成随机索引
    np.random.seed(seed)
    all_indices = np.arange(total_episodes)
    np.random.shuffle(all_indices)
    
    # 划分
    train_size = int(total_episodes * train_ratio)
    train_indices = sorted(all_indices[:train_size].tolist())
    val_indices = sorted(all_indices[train_size:].tolist())
    
    print(f"训练集Episodes数: {len(train_indices)}")
    print(f"验证集Episodes数: {len(val_indices)}")
    print(f"划分比例: {len(train_indices)/total_episodes:.2%} / {len(val_indices)/total_episodes:.2%}")
    
    # 保存索引文件
    if output_dir is None:
        output_dir = dataset_path
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    split_info = {
        'dataset_path': str(dataset_path),
        'dataset_name': dataset_path.name,
        'total_episodes': total_episodes,
        'train_size': len(train_indices),
        'val_size': len(val_indices),
        'train_ratio': train_ratio,
        'seed': seed,
        'train_indices': train_indices,
        'val_indices': val_indices
    }
    
    split_file = output_dir / 'train_val_split.json'
    with open(split_file, 'w') as f:
        json.dump(split_info, f, indent=2)
    
    print(f"\n索引文件已保存到: {split_file}")
    
    # 统计每个集合的总帧数（仅在有length信息时）
    train_frames = sum(episodes[idx].get('length', 0) for idx in train_indices)
    val_frames = sum(episodes[idx].get('length', 0) for idx in val_indices)
    
    if train_frames > 0 or val_frames > 0:
        print(f"\n训练集总帧数: {train_frames}")
        print(f"验证集总帧数: {val_frames}")
    
    return train_indices, val_indices


def create_multi_dataset_split(dataset_paths: list, train_ratio: float = 0.9, 
                               output_dir: str = None, seed: int = 42):
    """为多个数据集创建划分索引文件
    
    Args:
        dataset_paths: 数据集路径列表
        train_ratio: 训练集比例（默认0.9）
        output_dir: 索引文件保存目录
        seed: 随机种子
    """
    all_splits = {}
    
    for dataset_path in dataset_paths:
        dataset_path = Path(dataset_path)
        dataset_name = dataset_path.name
        
        print(f"\n{'='*60}")
        print(f"处理数据集: {dataset_name}")
        print(f"{'='*60}")
        
        train_indices, val_indices = create_train_val_split(
            dataset_path=str(dataset_path),
            train_ratio=train_ratio,
            output_dir=None,  # 保存在各自数据集目录下
            seed=seed
        )
        
        all_splits[dataset_name] = {
            'dataset_path': str(dataset_path),
            'train_indices': train_indices,
            'val_indices': val_indices
        }
    
    # 保存汇总信息
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        summary_file = output_dir / 'all_datasets_split_summary.json'
        with open(summary_file, 'w') as f:
            json.dump({
                'train_ratio': train_ratio,
                'seed': seed,
                'datasets': all_splits
            }, f, indent=2)
        
        print(f"\n{'='*60}")
        print(f"汇总信息已保存到: {summary_file}")
        print(f"{'='*60}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='划分LeRobot数据集')
    parser.add_argument('--dataset_path', type=str, help='单个数据集路径')
    parser.add_argument('--dataset_paths', type=str, nargs='+', help='多个数据集路径')
    parser.add_argument('--train_ratio', type=float, default=0.9, help='训练集比例')
    parser.add_argument('--output_dir', type=str, default=None, help='索引文件保存目录')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    
    args = parser.parse_args()
    
    if args.dataset_paths:
        # 处理多个数据集
        create_multi_dataset_split(
            dataset_paths=args.dataset_paths,
            train_ratio=args.train_ratio,
            output_dir=args.output_dir,
            seed=args.seed
        )
    elif args.dataset_path:
        # 处理单个数据集
        create_train_val_split(
            dataset_path=args.dataset_path,
            train_ratio=args.train_ratio,
            output_dir=args.output_dir,
            seed=args.seed
        )
    else:
        parser.error("必须提供 --dataset_path 或 --dataset_paths")
