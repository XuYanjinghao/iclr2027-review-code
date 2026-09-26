"""
生成数据集统计报告
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from dataset.converter.taco_converter import TACOConverter
from dataset.converter.arctic_converter import ARCTICConverter
from dataset.converter.dexybc_converter import DexYCBConverter
from dataset.converter.hoi4d_converter import HOI4DConverter
from dataset.converter.h2o_converter import H2OConverter
from dataset.converter.hot3d_converter import HOT3DConverter
from dataset.converter.base_converter import get_default_mano_model_path


def main():
    base_input = "/path/to/workspace/data"
    base_output = "/tmp/test_output"
    
    converters = [
        ('TACO', TACOConverter, f'{base_input}/TACO', f'{base_output}/TACO'),
        ('ARCTIC', ARCTICConverter, f'{base_input}/ARCTIC', f'{base_output}/ARCTIC'),
        ('DexYCB', DexYCBConverter, f'{base_input}/DexYCB', f'{base_output}/DexYCB'),
        ('HOI4D', HOI4DConverter, f'{base_input}/HOI4D', f'{base_output}/HOI4D'),
        ('H2O', H2OConverter, f'{base_input}/H2O/H2O', f'{base_output}/H2O'),
        ('HOT3D_Aria', HOT3DConverter, f'{base_input}/HOT3D_Aria', f'{base_output}/HOT3D_Aria'),
    ]
    
    print('='*90)
    print('数据集统计报告 - 多视角数据识别')
    print('='*90)
    print(f"{'数据集':<15} {'任务数':<10} {'Episodes':<12} {'每任务Eps':<12} {'说明':<30}")
    print('-'*90)
    
    total_tasks = 0
    total_episodes = 0
    
    for name, converter_class, input_path, output_path in converters:
        try:
            converter = converter_class(
                input_path=input_path,
                output_path=output_path,
                apply_camera_alignment=True,
                apply_augmentation=False,
                mano_model_path=get_default_mano_model_path()
            )
            tasks = converter.identify_tasks()
            num_tasks = len(tasks)
            num_episodes = sum(len(eps) for eps in tasks.values())
            avg_eps = num_episodes / num_tasks if num_tasks > 0 else 0
            
            # 生成说明
            if num_tasks > 0:
                sample_eps = list(tasks.values())[0]
                if len(sample_eps) > 1:
                    desc = f"{len(sample_eps)}个视角/序列"
                else:
                    desc = "单视角"
            else:
                desc = "无数据"
            
            print(f"{name:<15} {num_tasks:<10} {num_episodes:<12} {avg_eps:<12.1f} {desc:<30}")
            
            total_tasks += num_tasks
            total_episodes += num_episodes
        except Exception as e:
            print(f"{name:<15} {'ERROR':<10} {str(e)[:40]:<12}")
    
    print('-'*90)
    print(f"{'总计':<15} {total_tasks:<10} {total_episodes:<12}")
    print('='*90)
    
    print("\n说明:")
    print("- 任务数: 按序列或动作类别分组的任务数量")
    print("- Episodes: 总的数据条数（包含所有视角）")
    print("- 每任务Eps: 每个任务平均的episode数（通常对应视角数）")


if __name__ == '__main__':
    main()
