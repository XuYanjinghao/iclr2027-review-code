"""
转换HOI4D数据集到LeRobot格式
"""

import argparse
import sys
from pathlib import Path

project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from dataset.converter.hoi4d_converter import HOI4DConverter


def main():
    parser = argparse.ArgumentParser(description='转换HOI4D数据集')
    parser.add_argument('--num_workers', type=int, default=4, help='多进程 worker 数量')
    parser.add_argument(
        '--parallel_mode',
        type=str,
        default='auto',
        choices=['auto', 'global', 'task', 'serial'],
        help='并行调度模式',
    )
    parser.add_argument('--start_from_task', type=str, default=None, help='从指定 task_id 开始转换')
    parser.add_argument('--resume', action='store_true', help='跳过已完成任务，未完成任务自动重跑')
    args = parser.parse_args()

    print("="*80)
    print("开始转换HOI4D数据集")
    print("="*80)

    # 获取项目根目录（无论从哪里运行脚本）
    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root.parent / "data"
    weights_dir = project_root.parent / "weights"
    output_root = project_root.parent / "processed_data"

    input_path = str(data_dir / "HOI4D")
    output_path = str(output_root / "HOI4D")
    mano_model_path = str(weights_dir / "MANO")

    print(f"\n输入路径: {input_path}")
    print(f"输出路径: {output_path}")
    print(f"MANO模型: {mano_model_path}")
    print(f"num_workers: {args.num_workers}")
    print(f"parallel_mode: {args.parallel_mode}")
    print(f"start_from_task: {args.start_from_task}")
    print(f"resume: {args.resume}")

    print("\n初始化转换器...")
    converter = HOI4DConverter(
        input_path=input_path,
        output_path=output_path,
        apply_camera_alignment=False,
        apply_augmentation=False,
        mano_model_path=mano_model_path,
        fps=30.0,
        num_workers=args.num_workers,
        parallel_mode=args.parallel_mode,
        start_from_task=args.start_from_task,
        resume=args.resume,
    )
    
    # 识别任务
    print("\n识别任务...")
    tasks = converter.identify_tasks()
    
    if not tasks:
        print("❌ 未识别到任何任务！")
        return 1
    
    print(f"\n✓ 识别到 {len(tasks)} 个任务")
    total_episodes = sum(len(eps) for eps in tasks.values())
    print(f"✓ 总共 {total_episodes} 个episodes")
    print(f"  (任务ID格式: task_C{{物体类别}}_T{{任务类型}}, 同一C+T的所有episodes归为同一任务)")
    
    # 显示前5个任务
    print("\n任务列表（前5个）:")
    for i, (task_id, episodes) in enumerate(sorted(tasks.items())):
        if i < 5:
            print(f"  {task_id}: {len(episodes)} episodes")
    if len(tasks) > 5:
        print(f"  ... 还有 {len(tasks) - 5} 个任务")
    
    # 开始转换
    print("\n" + "="*80)
    print("开始转换数据...")
    print("="*80)
    
    try:
        converter.convert_dataset()
        print("\n" + "="*80)
        print("✅ HOI4D数据集转换完成！")
        print("="*80)
        print(f"\n转换后的数据保存在: {output_path}")
        
    except Exception as e:
        print(f"\n❌ 转换过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
