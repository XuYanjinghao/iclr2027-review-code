"""
D162 格式到 MANO 参数的适配器

功能：将模型输出的 MANO-D162 格式转换为 MANO Layer 可接受的标准参数格式

PRD规范：
- D162 格式 (每只手 162 维):
  - [0-90]: Joint Rotations (15 joints × 6D rotation)
  - [90-96]: Global Orientation (wrist rotation, 6D)
  - [96-99]: Absolute Wrist Position (3D)
  - [99-162]: Joint Positions (21 joints × 3, wrist-relative, 可选)

- 双手 D324 格式 (324 维):
  - [0-162]: 右手 D162
  - [162-324]: 左手 D162
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple, Union
import numpy as np
from pathlib import Path
from manotorch.manolayer import ManoLayer

from .mano_utils import rot6d_to_rotmat, rot6d_to_aa


def _get_default_mano_assets_root() -> str:
    """获取默认的 MANO 资源路径"""
    current_file = Path(__file__).resolve()
    workspace_root = current_file.parent.parent.parent
    return str(workspace_root / "weights" / "MANO" / "mano")


def rot6d_to_axis_angle(rot6d: torch.Tensor) -> torch.Tensor:
    """
    将 6D 旋转表示转换为轴角表示
    
    Args:
        rot6d: [..., 6] 6D旋转表示
    Returns:
        axis_angle: [..., 3] 轴角表示
    """
    original_shape = rot6d.shape[:-1]
    rot6d_flat = rot6d.reshape(-1, 6)
    axis_angle = rot6d_to_aa(rot6d_flat)
    return axis_angle.reshape(*original_shape, 3)


class D162Adapter:
    """
    D162 格式数据适配器
    
    将 MANO-D162 格式的预测数据转换为 MANO Layer 可用的参数格式。

    注意：D162 的 [96:99] 存的是 absolute wrist position，
    这里会结合 pose/beta 先恢复 MANO transl，再喂给 MANO Layer。
    """
    
    # D162 格式各部分的索引范围
    POSE_6D_START = 0
    POSE_6D_END = 90  # 15 joints × 6D = 90
    GLOBAL_6D_START = 90
    GLOBAL_6D_END = 96  # 1 joint × 6D = 6
    TRANS_START = 96
    TRANS_END = 99  # 3D translation
    JOINTS_START = 99
    JOINTS_END = 162  # 21 joints × 3 = 63 (可选，用于监督)
    
    # 每只手的维度
    DIM_PER_HAND = 162
    _MANO_LAYERS: Dict[str, ManoLayer] = {}
    _MANO_ASSETS_ROOT = _get_default_mano_assets_root()

    @classmethod
    def _get_mano_layer(cls, side: str, device: torch.device) -> ManoLayer:
        """获取用于从 absolute wrist 恢复 MANO transl 的缓存 MANO 层。"""
        if side not in cls._MANO_LAYERS:
            cls._MANO_LAYERS[side] = ManoLayer(
                side=side,
                use_pca=False,
                ncomps=15,
                center_idx=None,
                mano_assets_root=cls._MANO_ASSETS_ROOT,
            )
        return cls._MANO_LAYERS[side].to(device)
    
    @staticmethod
    def split_bimanual(d324_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        将双手 D324 格式分割为单手 D162 格式
        
        Args:
            d324_tensor: [..., 324] 双手动作数据
        Returns:
            right_hand: [..., 162] 右手数据
            left_hand: [..., 162] 左手数据
        """
        right_hand = d324_tensor[..., :162]
        left_hand = d324_tensor[..., 162:]
        return right_hand, left_hand
    
    @staticmethod
    def d162_to_mano_params(
        d162_tensor: torch.Tensor,
        default_beta: Optional[torch.Tensor] = None,
        side: str = "right",
    ) -> Dict[str, torch.Tensor]:
        """
        将单手 D162 格式转换为 MANO 参数
        
        Args:
            d162_tensor: [B, T, 162] 或 [N, 162] D162格式数据
            default_beta: [10] 默认形状参数，如果为None则使用零向量
            side: 'right' 或 'left'
            
        Returns:
            dict: MANO参数字典
                - 'theta': [N, 45] 关节姿态（axis-angle）
                - 'rot': [N, 3, 3] 全局旋转矩阵
                - 'trans': [N, 3] 平移
                - 'beta': [N, 10] 形状参数
                - 'rot_aa': [N, 3] 全局旋转（axis-angle）
        """
        # 处理输入维度
        original_shape = d162_tensor.shape
        if d162_tensor.dim() == 3:
            B, T, D = d162_tensor.shape
            d162_tensor = d162_tensor.view(B * T, D)
            N = B * T
        elif d162_tensor.dim() == 2:
            N, D = d162_tensor.shape
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {d162_tensor.dim()}D")
        
        device = d162_tensor.device
        dtype = d162_tensor.dtype
        
        # 1. 提取各部分
        # 关节姿态 6D (15 joints × 6)
        pose_6d = d162_tensor[:, D162Adapter.POSE_6D_START:D162Adapter.POSE_6D_END]
        pose_6d = pose_6d.view(N, 15, 6)
        
        # 全局旋转 6D (1 joint × 6)
        global_6d = d162_tensor[:, D162Adapter.GLOBAL_6D_START:D162Adapter.GLOBAL_6D_END]
        global_6d = global_6d.view(N, 1, 6)
        
        # 绝对 wrist 位置
        wrist_abs = d162_tensor[:, D162Adapter.TRANS_START:D162Adapter.TRANS_END]
        
        # 2. 转换旋转表示
        # 关节姿态：6D → axis-angle (15 × 3 = 45)
        pose_aa = rot6d_to_axis_angle(pose_6d)  # [N, 15, 3]
        pose_aa = pose_aa.reshape(N, 45)  # [N, 45]  # 使用 reshape 替代 view
        
        # 全局旋转：6D → rotation matrix 和 axis-angle
        global_6d_flat = global_6d.view(N, 6)
        global_rotmat = rot6d_to_rotmat(global_6d_flat)  # [N, 3, 3]
        global_aa = rot6d_to_axis_angle(global_6d_flat.reshape(N, 1, 6))  # [N, 1, 3]  # 使用 reshape
        global_aa = global_aa.reshape(N, 3)  # [N, 3]
        
        # 3. 形状参数
        if default_beta is not None:
            default_beta = torch.as_tensor(default_beta, device=device, dtype=dtype).reshape(-1)
            beta = default_beta.unsqueeze(0).expand(N, -1)
        else:
            beta = torch.zeros((N, 10), device=device, dtype=dtype)

        # 4. absolute wrist position -> MANO transl
        mano_layer = D162Adapter._get_mano_layer(side, device)
        pose_coeffs = torch.cat([global_aa, pose_aa], dim=1)
        with torch.no_grad():
            mano_output = mano_layer(pose_coeffs, beta)
        wrist_offset = mano_output.joints[:, 0, :].to(device=device, dtype=dtype)
        trans = wrist_abs - wrist_offset

        return {
            'theta': pose_aa,      # [N, 45] 关节姿态
            'rot': global_rotmat,  # [N, 3, 3] 全局旋转矩阵
            'rot_aa': global_aa,   # [N, 3] 全局旋转（axis-angle）
            'trans': trans,        # [N, 3] MANO transl（由 absolute wrist 恢复）
            'wrist_abs': wrist_abs,  # [N, 3] absolute wrist position
            'beta': beta,          # [N, 10] 形状参数
        }
    
    @staticmethod
    def d324_to_mano_params(
        d324_tensor: torch.Tensor,
        default_beta_right: Optional[torch.Tensor] = None,
        default_beta_left: Optional[torch.Tensor] = None
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        将双手 D324 格式转换为 MANO 参数
        
        Args:
            d324_tensor: [B, T, 324] 或 [N, 324] D324格式数据（双手）
            default_beta_right: [10] 右手默认形状参数
            default_beta_left: [10] 左手默认形状参数
            
        Returns:
            dict: 双手 MANO 参数字典
                - 'right': 右手参数字典
                - 'left': 左手参数字典
        """
        right_d162, left_d162 = D162Adapter.split_bimanual(d324_tensor)
        
        right_params = D162Adapter.d162_to_mano_params(right_d162, default_beta_right, side='right')
        left_params = D162Adapter.d162_to_mano_params(left_d162, default_beta_left, side='left')
        
        return {
            'right': right_params,
            'left': left_params
        }


def d162_to_mano_params(d162_tensor: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
    """
    便捷函数：将 D162 格式转换为 MANO 参数
    
    Args:
        d162_tensor: [B, T, 162] D162格式预测结果
    Returns:
        dict: MANO参数字典，用于 mano_vis.py 渲染
    """
    return D162Adapter.d162_to_mano_params(d162_tensor, **kwargs)


def d324_to_mano_params(d324_tensor: torch.Tensor, **kwargs) -> Dict[str, Dict[str, torch.Tensor]]:
    """
    便捷函数：将 D324 格式（双手）转换为 MANO 参数
    
    Args:
        d324_tensor: [B, T, 324] D324格式预测结果（双手）
    Returns:
        dict: 双手 MANO 参数字典
    """
    return D162Adapter.d324_to_mano_params(d324_tensor, **kwargs)


def prepare_hands_data_for_render(
    action_pred: torch.Tensor,
    sides: list = ['right', 'left'],
    default_beta: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None
) -> Dict[str, Dict[str, torch.Tensor]]:
    """
    准备用于渲染的手部数据
    
    将模型预测的 D324 格式数据转换为 mano_vis.py 中 mano_forward 函数所需的格式
    
    Args:
        action_pred: [B, T, 324] 模型预测的动作序列（D324格式，双手）
        sides: 需要渲染的手，默认 ['right', 'left']
        default_beta: [10] 默认形状参数，或 {'right': [10], 'left': [10]} 的分手形状参数
        
    Returns:
        render_params: 用于 mano_forward 的参数字典
            {
                'rot': {'right': [N, 3, 3], 'left': [N, 3, 3]},
                'trans': {'right': [N, 3], 'left': [N, 3]},
                'theta': {'right': [N, 45], 'left': [N, 45]},
                'beta': {'right': [N, 10], 'left': [N, 10]}
            }
    """
    # 转换为 MANO 参数
    if isinstance(default_beta, dict):
        default_beta_right = default_beta.get('right')
        default_beta_left = default_beta.get('left')
    else:
        default_beta_right = default_beta
        default_beta_left = default_beta

    mano_params = d324_to_mano_params(
        action_pred,
        default_beta_right=default_beta_right,
        default_beta_left=default_beta_left,
    )
    
    # 重组为 mano_forward 需要的格式
    render_params = {
        'rot': {},
        'trans': {},
        'theta': {},
        'beta': {}
    }
    
    for side in sides:
        if side in mano_params:
            params = mano_params[side]
            render_params['rot'][side] = params['rot']
            render_params['trans'][side] = params['trans']
            render_params['theta'][side] = params['theta']
            render_params['beta'][side] = params['beta']
    
    return render_params


def get_hands_data_from_d324(
    action_pred: torch.Tensor,
    sides: list = ['right', 'left'],
    default_beta: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
    mano_assets_root: str = 'beingvla/models/motion/mano'
) -> Dict[str, Dict[str, torch.Tensor]]:
    """
    从 D324 格式数据获取完整的手部渲染数据（包含顶点和面）
    
    Args:
        action_pred: [B, T, 324] 模型预测的动作序列（D324格式，双手）
        sides: 需要渲染的手，默认 ['right', 'left']
        default_beta: [10] 默认形状参数，或 {'right': [10], 'left': [10]} 的分手形状参数
        mano_assets_root: MANO 资产路径
        
    Returns:
        hands_data: 用于渲染的手部数据
            {
                'right': {'verts': [N, V, 3], 'joints': [N, J, 3], 'faces': [F, 3]},
                'left': {'verts': [N, V, 3], 'joints': [N, J, 3], 'faces': [F, 3]}
            }
    """
    from .mano_vis import mano_forward
    
    # 获取渲染参数
    render_params = prepare_hands_data_for_render(action_pred, sides, default_beta)
    
    # 调用 mano_forward 获取顶点和面
    hands_data = mano_forward(
        rot=render_params['rot'],
        trans=render_params['trans'],
        theta=render_params['theta'],
        beta=render_params['beta'],
        sides=sides
    )
    
    # 移除无效手（整只手 162 维近似全零）：
    # 单手样本在正确 mask 后，缺失手应为全零；继续渲染只会在原点附近出现一只假手。
    d324 = action_pred.view(-1, 324)
    for i, side in enumerate(list(hands_data.keys())):
        offset = 162 * i  # adapter 约定 [right|left]，right=0, left=1
        hand_block = d324[:, offset:offset + 162]
        if hand_block.abs().max() < 1e-6:
            del hands_data[side]
    
    return hands_data


# ============ 用于数据验证的工具函数 ============

def validate_d162_format(tensor: torch.Tensor, expected_dim: int = 162) -> bool:
    """验证张量是否符合 D162 格式"""
    if tensor.shape[-1] != expected_dim:
        return False
    return True


def validate_d324_format(tensor: torch.Tensor) -> bool:
    """验证张量是否符合 D324 格式（双手）"""
    return validate_d162_format(tensor, expected_dim=324)


def get_d162_component_indices() -> Dict[str, Tuple[int, int]]:
    """获取 D162 格式各组件的索引范围"""
    return {
        'pose_6d': (D162Adapter.POSE_6D_START, D162Adapter.POSE_6D_END),
        'global_6d': (D162Adapter.GLOBAL_6D_START, D162Adapter.GLOBAL_6D_END),
        'trans': (D162Adapter.TRANS_START, D162Adapter.TRANS_END),
        'joints': (D162Adapter.JOINTS_START, D162Adapter.JOINTS_END)
    }


def extract_d162_components(
    d162_tensor: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """
    提取 D162 格式的各个组件
    
    Args:
        d162_tensor: [..., 162] D162格式数据
        
    Returns:
        dict: 包含各组件的字典
            - 'pose_6d': [..., 90] 关节姿态 6D
            - 'global_6d': [..., 6] 全局旋转 6D
            - 'trans': [..., 3] 平移
            - 'joints': [..., 63] 关节位置
    """
    indices = get_d162_component_indices()
    
    return {
        'pose_6d': d162_tensor[..., indices['pose_6d'][0]:indices['pose_6d'][1]],
        'global_6d': d162_tensor[..., indices['global_6d'][0]:indices['global_6d'][1]],
        'trans': d162_tensor[..., indices['trans'][0]:indices['trans'][1]],
        'joints': d162_tensor[..., indices['joints'][0]:indices['joints'][1]]
    }
