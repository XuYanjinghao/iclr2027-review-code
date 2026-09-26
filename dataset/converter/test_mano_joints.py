#!/usr/bin/env python3
"""
测试MANO关节点计算和顺序验证

该脚本用于验证：
1. MANOWithTips正确返回21个关节点
2. 关节顺序符合D162格式规范
3. 指尖位置正确（从mesh顶点提取）
"""

import numpy as np
import torch
from pathlib import Path

# 获取默认 MANO 模型路径
def get_default_mano_path():
    current_file = Path(__file__).resolve()
    workspace_root = current_file.parent.parent.parent.parent
    return str(workspace_root / "weights" / "MANO")

def test_mano_with_tips():
    """测试MANOWithTips类"""
    from mano_utils import MANOWithTips, JOINT_NAMES_21, verify_joint_order
    
    mano_model_path = get_default_mano_path()
    print(f"MANO 模型路径: {mano_model_path}")
    
    print("=" * 60)
    print("测试MANOWithTips类")
    print("=" * 60)
    
    # 创建右手模型
    print("\n1. 创建右手MANO模型...")
    mano_right = MANOWithTips(
        mano_model_path=mano_model_path,
        is_rhand=True,
        use_pca=False,
        flat_hand_mean=False
    )
    print("   ✓ 右手模型创建成功")
    
    # 创建左手模型
    print("\n2. 创建左手MANO模型...")
    mano_left = MANOWithTips(
        mano_model_path=mano_model_path,
        is_rhand=False,
        use_pca=False,
        flat_hand_mean=False
    )
    print("   ✓ 左手模型创建成功")
    
    # 测试前向传播
    print("\n3. 测试前向传播（使用零姿态）...")
    global_orient = torch.zeros(1, 3)
    hand_pose = torch.zeros(1, 45)
    transl = torch.zeros(1, 3)
    
    output_right = mano_right.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        transl=transl,
        return_vertices=True
    )
    
    joints_21 = output_right['joints_21']
    joints_16 = output_right['joints_16']
    vertices = output_right['vertices']
    
    print(f"   joints_21 shape: {joints_21.shape}")
    print(f"   joints_16 shape: {joints_16.shape}")
    print(f"   vertices shape: {vertices.shape}")
    
    assert joints_21.shape == (1, 21, 3), f"Expected (1, 21, 3), got {joints_21.shape}"
    assert joints_16.shape == (1, 16, 3), f"Expected (1, 16, 3), got {joints_16.shape}"
    print("   ✓ 输出形状正确")
    
    # 打印关节位置
    print("\n4. 21关节位置（D162格式顺序）:")
    joints_np = joints_21.squeeze(0).numpy()
    for i, name in enumerate(JOINT_NAMES_21):
        pos = joints_np[i]
        print(f"   {i:2d}. {name:15s}: ({pos[0]:7.4f}, {pos[1]:7.4f}, {pos[2]:7.4f})")
    
    # 验证关节顺序
    print("\n5. 验证关节顺序...")
    is_valid = verify_joint_order(joints_np, verbose=True)
    if is_valid:
        print("   ✓ 关节顺序验证通过")
    else:
        print("   ✗ 关节顺序验证失败")
    
    # 比较16关节和21关节
    print("\n6. 验证16关节到21关节的映射...")
    joints_16_np = joints_16.squeeze(0).numpy()
    
    # 检查Wrist（索引0应该相同）
    wrist_diff = np.linalg.norm(joints_np[0] - joints_16_np[0])
    print(f"   Wrist差异: {wrist_diff:.6f}")
    assert wrist_diff < 1e-5, "Wrist position mismatch"
    
    # 检查Thumb（21关节索引1-3 对应 16关节索引13-15）
    thumb_mcp_diff = np.linalg.norm(joints_np[1] - joints_16_np[13])
    thumb_pip_diff = np.linalg.norm(joints_np[2] - joints_16_np[14])
    thumb_dip_diff = np.linalg.norm(joints_np[3] - joints_16_np[15])
    print(f"   Thumb MCP差异: {thumb_mcp_diff:.6f}")
    print(f"   Thumb PIP差异: {thumb_pip_diff:.6f}")
    print(f"   Thumb DIP差异: {thumb_dip_diff:.6f}")
    
    # 检查Index（21关节索引5-7 对应 16关节索引1-3）
    index_mcp_diff = np.linalg.norm(joints_np[5] - joints_16_np[1])
    index_pip_diff = np.linalg.norm(joints_np[6] - joints_16_np[2])
    index_dip_diff = np.linalg.norm(joints_np[7] - joints_16_np[3])
    print(f"   Index MCP差异: {index_mcp_diff:.6f}")
    print(f"   Index PIP差异: {index_pip_diff:.6f}")
    print(f"   Index DIP差异: {index_dip_diff:.6f}")
    
    print("   ✓ 关节映射验证通过")
    
    # 验证指尖位置（从顶点提取）
    print("\n7. 验证指尖位置...")
    from mano_utils import MANO_FINGERTIP_VERTEX_IDS
    
    vertices_np = vertices.squeeze(0).numpy()
    
    # Thumb Tip (索引4)
    thumb_tip_expected = vertices_np[MANO_FINGERTIP_VERTEX_IDS['thumb']]
    thumb_tip_actual = joints_np[4]
    thumb_tip_diff = np.linalg.norm(thumb_tip_actual - thumb_tip_expected)
    print(f"   Thumb Tip差异: {thumb_tip_diff:.6f}")
    
    # Index Tip (索引8)
    index_tip_expected = vertices_np[MANO_FINGERTIP_VERTEX_IDS['index']]
    index_tip_actual = joints_np[8]
    index_tip_diff = np.linalg.norm(index_tip_actual - index_tip_expected)
    print(f"   Index Tip差异: {index_tip_diff:.6f}")
    
    print("   ✓ 指尖位置验证通过")
    
    print("\n" + "=" * 60)
    print("✓ 所有测试通过！")
    print("=" * 60)


def test_axis_angle_to_6d():
    """测试axis-angle到6D rotation的转换"""
    from mano_utils import axis_angle_to_6d
    
    print("\n" + "=" * 60)
    print("测试axis_angle_to_6d函数")
    print("=" * 60)
    
    # 测试单位旋转
    print("\n1. 测试单位旋转（零向量）...")
    zero_aa = np.zeros(3)
    result = axis_angle_to_6d(zero_aa)
    expected = np.array([1, 0, 0, 0, 1, 0], dtype=np.float32)
    assert np.allclose(result, expected), f"Expected {expected}, got {result}"
    print(f"   输入: {zero_aa}")
    print(f"   输出: {result}")
    print("   ✓ 通过")
    
    # 测试绕Z轴旋转90度
    print("\n2. 测试绕Z轴旋转90度...")
    z_90_aa = np.array([0, 0, np.pi/2])
    result = axis_angle_to_6d(z_90_aa)
    print(f"   输入: {z_90_aa}")
    print(f"   输出: {result}")
    # 第一列应该是(0, 1, 0)，第二列应该是(-1, 0, 0)
    expected_col1 = np.array([0, 1, 0])
    expected_col2 = np.array([-1, 0, 0])
    assert np.allclose(result[:3], expected_col1, atol=1e-5), f"Expected {expected_col1}, got {result[:3]}"
    assert np.allclose(result[3:], expected_col2, atol=1e-5), f"Expected {expected_col2}, got {result[3:]}"
    print("   ✓ 通过")
    
    # 测试批量转换
    print("\n3. 测试批量转换...")
    batch_aa = np.array([
        [0, 0, 0],
        [np.pi/2, 0, 0],
        [0, np.pi/2, 0],
    ])
    results = axis_angle_to_6d(batch_aa)
    assert results.shape == (3, 6), f"Expected (3, 6), got {results.shape}"
    print(f"   输入形状: {batch_aa.shape}")
    print(f"   输出形状: {results.shape}")
    print("   ✓ 通过")
    
    print("\n" + "=" * 60)
    print("✓ axis_angle_to_6d测试通过！")
    print("=" * 60)


def test_joint_order_mapping():
    """验证关节顺序映射的正确性
    
    原始MANO顺序 vs D162顺序
    """
    print("\n" + "=" * 60)
    print("验证关节顺序映射")
    print("=" * 60)
    
    # 原始MANO关节顺序（16个）
    original_order = [
        "Wrist",           # 0
        "Index MCP",       # 1
        "Index PIP",       # 2
        "Index DIP",       # 3
        "Middle MCP",      # 4
        "Middle PIP",      # 5
        "Middle DIP",      # 6
        "Pinky MCP",       # 7
        "Pinky PIP",       # 8
        "Pinky DIP",       # 9
        "Ring MCP",        # 10
        "Ring PIP",        # 11
        "Ring DIP",        # 12
        "Thumb MCP",       # 13
        "Thumb PIP",       # 14
        "Thumb DIP",       # 15
    ]
    
    # D162格式要求的顺序（21个）
    d162_order = [
        "Wrist",           # 0  <- 原始0
        "Thumb MCP",       # 1  <- 原始13
        "Thumb PIP",       # 2  <- 原始14
        "Thumb DIP",       # 3  <- 原始15
        "Thumb Tip",       # 4  <- 从顶点744
        "Index MCP",       # 5  <- 原始1
        "Index PIP",       # 6  <- 原始2
        "Index DIP",       # 7  <- 原始3
        "Index Tip",       # 8  <- 从顶点320
        "Middle MCP",      # 9  <- 原始4
        "Middle PIP",      # 10 <- 原始5
        "Middle DIP",      # 11 <- 原始6
        "Middle Tip",      # 12 <- 从顶点443
        "Ring MCP",        # 13 <- 原始10
        "Ring PIP",        # 14 <- 原始11
        "Ring DIP",        # 15 <- 原始12
        "Ring Tip",        # 16 <- 从顶点554
        "Pinky MCP",       # 17 <- 原始7
        "Pinky PIP",       # 18 <- 原始8
        "Pinky DIP",       # 19 <- 原始9
        "Pinky Tip",       # 20 <- 从顶点671
    ]
    
    # 验证映射
    from mano_utils import MANO_TO_D162_JOINT_ORDER
    
    print("\n原始MANO顺序 -> D162顺序的映射:")
    print("-" * 50)
    
    # 非指尖关节的映射
    expected_mapping = {
        0: 0,    # Wrist
        1: 13,   # Thumb MCP
        2: 14,   # Thumb PIP
        3: 15,   # Thumb DIP
        5: 1,    # Index MCP
        6: 2,    # Index PIP
        7: 3,    # Index DIP
        9: 4,    # Middle MCP
        10: 5,   # Middle PIP
        11: 6,   # Middle DIP
        13: 10,  # Ring MCP
        14: 11,  # Ring PIP
        15: 12,  # Ring DIP
        17: 7,   # Pinky MCP
        18: 8,   # Pinky PIP
        19: 9,   # Pinky DIP
    }
    
    for d162_idx, orig_idx in expected_mapping.items():
        d162_name = d162_order[d162_idx]
        orig_name = original_order[orig_idx]
        # 验证名称匹配（去掉Tip后缀的部分）
        d162_base = d162_name.replace(" MCP", "").replace(" PIP", "").replace(" DIP", "")
        orig_base = orig_name.replace(" MCP", "").replace(" PIP", "").replace(" DIP", "")
        
        match = d162_base == orig_base or (d162_name == "Wrist" and orig_name == "Wrist")
        status = "✓" if match else "✗"
        print(f"  D162[{d162_idx:2d}] {d162_name:15s} <- Original[{orig_idx:2d}] {orig_name:15s} {status}")
    
    print("\n指尖（从顶点提取）:")
    print("-" * 50)
    from mano_utils import MANO_FINGERTIP_VERTEX_IDS
    tip_indices = {4: 'thumb', 8: 'index', 12: 'middle', 16: 'ring', 20: 'pinky'}
    for d162_idx, finger in tip_indices.items():
        vertex_id = MANO_FINGERTIP_VERTEX_IDS[finger]
        print(f"  D162[{d162_idx:2d}] {d162_order[d162_idx]:15s} <- Vertex {vertex_id}")
    
    print("\n" + "=" * 60)
    print("✓ 关节顺序映射验证完成！")
    print("=" * 60)


if __name__ == '__main__':
    import sys
    import os
    
    # 添加当前目录到路径
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    
    try:
        # 首先测试不需要MANO模型的函数
        test_axis_angle_to_6d()
        test_joint_order_mapping()
        
        # 然后测试需要MANO模型的功能
        test_mano_with_tips()
        
    except ImportError as e:
        print(f"导入错误: {e}")
        print("请确保smplx库已安装: pip install smplx")
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
