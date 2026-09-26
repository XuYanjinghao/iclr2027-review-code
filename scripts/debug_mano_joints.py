#!/usr/bin/env python3
"""
调试 MANO 关节点输出
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np

# 导入默认路径获取函数
from dataset.converter.base_converter import get_default_mano_model_path

try:
    import smplx
    
    print("=" * 80)
    print("MANO 关节点输出测试")
    print("=" * 80)
    
    # 创建 MANO 模型
    mano_model_path = get_default_mano_model_path()
    print(f"MANO 模型路径: {mano_model_path}")
    mano_layer_right = smplx.create(
        model_path=mano_model_path,
        model_type='mano',
        is_rhand=True,
        use_pca=False,
        flat_hand_mean=False
    )
    
    # 测试前向传播
    batch_size = 1
    global_orient = torch.zeros(batch_size, 3)
    hand_pose = torch.zeros(batch_size, 45)  # 15个关节 × 3
    transl = torch.zeros(batch_size, 3)
    
    with torch.no_grad():
        output = mano_layer_right(
            global_orient=global_orient,
            hand_pose=hand_pose,
            transl=transl
        )
    
    joints = output.joints.squeeze(0).numpy()
    
    print(f"\nMANO 输出:")
    print(f"  joints 形状: {joints.shape}")
    print(f"  joints 维度: {joints.shape[0]} 个关节点")
    print(f"  展平后维度: {joints.reshape(-1).shape[0]} 维")
    
    # 检查标准 MANO 关节顺序
    print(f"\n标准 MANO 关节顺序 (21个关节点):")
    joint_names = [
        "Wrist",           # 0
        "Thumb_1", "Thumb_2", "Thumb_3", "Thumb_Tip",  # 1-4
        "Index_1", "Index_2", "Index_3", "Index_Tip",  # 5-8
        "Middle_1", "Middle_2", "Middle_3", "Middle_Tip",  # 9-12
        "Ring_1", "Ring_2", "Ring_3", "Ring_Tip",  # 13-16
        "Pinky_1", "Pinky_2", "Pinky_3", "Pinky_Tip"   # 17-20
    ]
    
    for i, name in enumerate(joint_names):
        if i < joints.shape[0]:
            print(f"  {i:2d}: {name:15s} - {joints[i]}")
        else:
            print(f"  {i:2d}: {name:15s} - MISSING!")
    
    # 检查是否有指尖
    if joints.shape[0] >= 21:
        print(f"\n✓ 包含所有 21 个关节点（包括 5 个指尖）")
        print(f"  指尖索引: [4, 8, 12, 16, 20]")
    else:
        print(f"\n✗ 只有 {joints.shape[0]} 个关节点，缺少指尖！")
        print(f"  缺少: {21 - joints.shape[0]} 个关节点")
    
    # 构建 D162
    print(f"\n构建 MANO-D162:")
    hand_pose_6d = np.zeros(90)  # 模拟
    global_orient_6d = np.zeros(6)  # 模拟
    transl_vec = np.zeros(3)  # 模拟
    
    d162 = np.concatenate([
        hand_pose_6d,      # [90]
        global_orient_6d,  # [6]
        transl_vec,        # [3]
        joints.reshape(-1) # [?]
    ])
    
    print(f"  Finger Pose (6D):    90 维")
    print(f"  Global Rotation (6D): 6 维")
    print(f"  Global Translation:   3 维")
    print(f"  Joint Positions:      {joints.reshape(-1).shape[0]} 维 ({joints.shape[0]} 个关节点 × 3)")
    print(f"  总维度:               {d162.shape[0]} 维")
    
    if d162.shape[0] == 162:
        print(f"\n✓ D162 维度正确！")
    else:
        print(f"\n✗ D162 维度错误！期望 162，实际 {d162.shape[0]}")
        print(f"  差异: {162 - d162.shape[0]} 维")

except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()
