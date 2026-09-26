"""
MANO工具模块

提供MANO模型的包装器和工具函数，用于：
1. 正确计算21个关键点（16关节 + 5指尖）
2. 关节顺序重排序以符合D162格式规范
3. Axis-angle到6D rotation的转换

关节顺序说明：
=================

原始MANO模型输出的16个关节顺序：
索引  关节名称          说明
0    Wrist            手腕（根节点）
1    Index MCP        食指根部关节
2    Index PIP        食指中间关节
3    Index DIP        食指远端关节
4    Middle MCP       中指根部关节
5    Middle PIP       中指中间关节
6    Middle DIP       中指远端关节
7    Pinky MCP        小指根部关节
8    Pinky PIP        小指中间关节
9    Pinky DIP        小指远端关节
10   Ring MCP         无名指根部关节
11   Ring PIP         无名指中间关节
12   Ring DIP         无名指远端关节
13   Thumb MCP (CMC)  拇指根部
14   Thumb PIP (MCP)  拇指中间关节
15   Thumb DIP (IP)   拇指远端关节

MANO-D162格式要求的21关节顺序（手腕 + 拇指在前）：
索引  关节名称          来源
0    Wrist            原始索引0
1    Thumb MCP        原始索引13
2    Thumb PIP        原始索引14
3    Thumb DIP        原始索引15
4    Thumb Tip        从顶点计算（vertex 744）
5    Index MCP        原始索引1
6    Index PIP        原始索引2
7    Index DIP        原始索引3
8    Index Tip        从顶点计算（vertex 320）
9    Middle MCP       原始索引4
10   Middle PIP       原始索引5
11   Middle DIP       原始索引6
12   Middle Tip       从顶点计算（vertex 443）
13   Ring MCP         原始索引10
14   Ring PIP         原始索引11
15   Ring DIP         原始索引12
16   Ring Tip         从顶点计算（vertex 554）
17   Pinky MCP        原始索引7
18   Pinky PIP        原始索引8
19   Pinky DIP        原始索引9
20   Pinky Tip        从顶点计算（vertex 671）
"""

import contextlib
import io
import sys
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch


_SMPLX_MANO_SHAPE_WARNING = (
    "WARNING: You are using a MANO model, with only 10 shape coefficients."
)


def _replay_without_mano_shape_warning(output: str, stream) -> None:
    """Replay captured output except smplx's expected MANO shape notice."""
    for line in output.splitlines(keepends=True):
        if line.strip() != _SMPLX_MANO_SHAPE_WARNING:
            stream.write(line)
    stream.flush()


def _create_mano_without_shape_warning(smplx_module, **kwargs):
    """Create a MANO layer without letting smplx disrupt progress bars.

    smplx emits the 10-beta MANO message with ``print`` rather than Python's
    warnings module. Capture constructor output so that only this known,
    harmless line is removed; any other stdout/stderr output is preserved.
    """
    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    try:
        with (
            contextlib.redirect_stdout(captured_stdout),
            contextlib.redirect_stderr(captured_stderr),
        ):
            return smplx_module.create(**kwargs)
    finally:
        _replay_without_mano_shape_warning(captured_stdout.getvalue(), original_stdout)
        _replay_without_mano_shape_warning(captured_stderr.getvalue(), original_stderr)

# 指尖顶点索引（从smplx库的vertex_ids.py）
MANO_FINGERTIP_VERTEX_IDS = {
    'thumb': 744,
    'index': 320,
    'middle': 443,
    'ring': 554,
    'pinky': 671,
}

# 从原始MANO 16关节到D162 21关节的重排序映射
# 原始顺序：Wrist, Index(1-3), Middle(4-6), Pinky(7-9), Ring(10-12), Thumb(13-15)
# D162顺序：Wrist, Thumb(MCP,PIP,DIP,Tip), Index(MCP,PIP,DIP,Tip), Middle(MCP,PIP,DIP,Tip), Ring(MCP,PIP,DIP,Tip), Pinky(MCP,PIP,DIP,Tip)

# 原始16关节 -> D162 16关节的重排序索引（不含指尖）
MANO_TO_D162_JOINT_ORDER = [
    0,   # Wrist -> Wrist
    13,  # Thumb MCP
    14,  # Thumb PIP
    15,  # Thumb DIP
    1,   # Index MCP
    2,   # Index PIP
    3,   # Index DIP
    4,   # Middle MCP
    5,   # Middle PIP
    6,   # Middle DIP
    10,  # Ring MCP
    11,  # Ring PIP
    12,  # Ring DIP
    7,   # Pinky MCP
    8,   # Pinky PIP
    9,   # Pinky DIP
]

# flat_hand_mean=True -> flat_hand_mean=False 的弯曲偏置 (用于 hand_pose_6d 转换)
THETA_BIAS = {
    "left": np.array([[0.1117, 0.0429, -0.4164, 0.1088, -0.0660, -0.7562, -0.0964, -0.0909,
                       -0.1885, -0.1181, 0.0509, -0.5296, -0.1437, 0.0552, -0.7049, -0.0192,
                       -0.0923, -0.3379, -0.4570, -0.1963, -0.6255, -0.2147, -0.0660, -0.5069,
                       -0.3697, -0.0603, -0.0795, -0.1419, -0.0859, -0.6355, -0.3033, -0.0579,
                       -0.6314, -0.1761, -0.1321, -0.3734, 0.8510, 0.2769, -0.0915, -0.4998,
                       0.0266, 0.0529, 0.5356, 0.0460, -0.2774]], dtype=np.float32),
    "right": np.array([[0.1117, -0.0429, 0.4164, 0.1088, 0.0660, 0.7562, -0.0964, 0.0909,
                       0.1885, -0.1181, -0.0509, 0.5296, -0.1437, -0.0552, 0.7049, -0.0192,
                       0.0923, 0.3379, -0.4570, 0.1963, 0.6255, -0.2147, 0.0660, 0.5069,
                       -0.3697, 0.0603, 0.0795, -0.1419, 0.0859, 0.6355, -0.3033, 0.0579,
                       0.6314, -0.1761, 0.1321, 0.3734, 0.8510, -0.2769, 0.0915, -0.4998,
                       -0.0266, -0.0529, 0.5356, -0.0460, 0.2774]], dtype=np.float32),
}

# 指尖在21关节中的插入位置（每个手指的第4个关节）
# Thumb Tip at index 4, Index Tip at 8, Middle Tip at 12, Ring Tip at 16, Pinky Tip at 20
FINGERTIP_INSERT_INDICES = {
    'thumb': 4,
    'index': 8,
    'middle': 12,
    'ring': 16,
    'pinky': 20,
}


class MANOWithTips:
    """
    MANO模型包装器，正确计算21个关键点（16关节 + 5指尖）
    
    该包装器解决了smplx库默认MANO模型不返回指尖位置的问题。
    通过从mesh顶点中提取指尖位置，生成完整的21关节点。
    
    输出关节顺序按照D162格式规范：
    Wrist -> Thumb(4) -> Index(4) -> Middle(4) -> Ring(4) -> Pinky(4) = 21
    """
    
    def __init__(
        self,
        mano_model_path: str,
        is_rhand: bool = True,
        use_pca: bool = False,
        num_pca_comps: int = 45,
        flat_hand_mean: bool = False,
        device: str = 'cpu'
    ):
        """
        初始化MANO包装器
        
        Args:
            mano_model_path: MANO模型目录路径
            is_rhand: 是否为右手
            use_pca: 是否使用PCA姿态表示
            num_pca_comps: PCA组件数（仅当use_pca=True时有效）
            flat_hand_mean: 是否使用平手均值
            device: 计算设备
        """
        try:
            import smplx
        except ImportError:
            raise ImportError("smplx库未安装，请运行: pip install smplx")
        
        self.is_rhand = is_rhand
        self.device = device
        
        # 创建MANO模型
        self.mano = _create_mano_without_shape_warning(
            smplx,
            model_path=mano_model_path,
            model_type='mano',
            is_rhand=is_rhand,
            use_pca=use_pca,
            num_pca_comps=num_pca_comps,
            flat_hand_mean=flat_hand_mean
        )
        
        if device != 'cpu':
            self.mano = self.mano.to(device)
        
        # 指尖顶点索引
        self.fingertip_vertex_ids = MANO_FINGERTIP_VERTEX_IDS
    
    def forward(
        self,
        global_orient: torch.Tensor,
        hand_pose: torch.Tensor,
        transl: Optional[torch.Tensor] = None,
        betas: Optional[torch.Tensor] = None,
        return_vertices: bool = False,
        detach: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播，计算21个关键点
        
        Args:
            global_orient: [B, 3] 全局旋转（axis-angle）
            hand_pose: [B, 45] 手指姿态（15关节 × 3 axis-angle）
            transl: [B, 3] 全局平移（可选）
            betas: [B, 10] 形状参数（可选）
            return_vertices: 是否返回顶点
        
        Returns:
            Dict包含:
            - joints_21: [B, 21, 3] D162格式的21关节点
            - joints_16: [B, 16, 3] 原始16关节点
            - vertices: [B, 778, 3] mesh顶点（如果return_vertices=True）
        """
        batch_size = global_orient.shape[0]
        
        # 确保输入在正确的设备上
        if global_orient.device != self.mano.shapedirs.device:
            global_orient = global_orient.to(self.mano.shapedirs.device)
            hand_pose = hand_pose.to(self.mano.shapedirs.device)
            if transl is not None:
                transl = transl.to(self.mano.shapedirs.device)
            if betas is not None:
                betas = betas.to(self.mano.shapedirs.device)
        
        # 调用MANO模型
        output = self.mano(
            global_orient=global_orient,
            hand_pose=hand_pose,
            transl=transl,
            betas=betas,
            return_verts=True
        )
        
        # 获取16个关节和顶点
        joints_16 = output.joints  # [B, 16, 3]
        vertices = output.vertices  # [B, 778, 3]
        
        # 从顶点提取5个指尖位置
        fingertips = self._extract_fingertips(vertices)  # [B, 5, 3]
        
        # 重排序并插入指尖，生成21关节
        joints_21 = self._reorder_and_insert_tips(joints_16, fingertips)  # [B, 21, 3]
        
        result = {
            'joints_21': joints_21.detach() if detach else joints_21,
            'joints_16': joints_16.detach() if detach else joints_16,
        }
        
        if return_vertices:
            result['vertices'] = vertices.detach() if detach else vertices
        
        return result
    
    def _extract_fingertips(self, vertices: torch.Tensor) -> torch.Tensor:
        """
        从mesh顶点提取5个指尖位置
        
        Args:
            vertices: [B, 778, 3] mesh顶点
        
        Returns:
            fingertips: [B, 5, 3] 指尖位置（顺序：thumb, index, middle, ring, pinky）
        """
        batch_size = vertices.shape[0]
        fingertips = torch.zeros(batch_size, 5, 3, device=vertices.device, dtype=vertices.dtype)
        
        # 按D162顺序提取：thumb, index, middle, ring, pinky
        fingertips[:, 0] = vertices[:, self.fingertip_vertex_ids['thumb']]
        fingertips[:, 1] = vertices[:, self.fingertip_vertex_ids['index']]
        fingertips[:, 2] = vertices[:, self.fingertip_vertex_ids['middle']]
        fingertips[:, 3] = vertices[:, self.fingertip_vertex_ids['ring']]
        fingertips[:, 4] = vertices[:, self.fingertip_vertex_ids['pinky']]
        
        return fingertips
    
    def _reorder_and_insert_tips(
        self,
        joints_16: torch.Tensor,
        fingertips: torch.Tensor
    ) -> torch.Tensor:
        """
        重排序16关节并插入5个指尖，生成D162格式的21关节
        
        Args:
            joints_16: [B, 16, 3] 原始MANO 16关节
            fingertips: [B, 5, 3] 5个指尖位置
        
        Returns:
            joints_21: [B, 21, 3] D162格式的21关节
        """
        batch_size = joints_16.shape[0]
        device = joints_16.device
        dtype = joints_16.dtype
        
        # 创建21关节数组
        joints_21 = torch.zeros(batch_size, 21, 3, device=device, dtype=dtype)
        
        # 填充关节（按D162顺序）
        # Wrist (index 0)
        joints_21[:, 0] = joints_16[:, 0]
        
        # Thumb: MCP(1), PIP(2), DIP(3), Tip(4)
        joints_21[:, 1] = joints_16[:, 13]  # Thumb MCP
        joints_21[:, 2] = joints_16[:, 14]  # Thumb PIP
        joints_21[:, 3] = joints_16[:, 15]  # Thumb DIP
        joints_21[:, 4] = fingertips[:, 0]  # Thumb Tip
        
        # Index: MCP(5), PIP(6), DIP(7), Tip(8)
        joints_21[:, 5] = joints_16[:, 1]   # Index MCP
        joints_21[:, 6] = joints_16[:, 2]   # Index PIP
        joints_21[:, 7] = joints_16[:, 3]   # Index DIP
        joints_21[:, 8] = fingertips[:, 1]  # Index Tip
        
        # Middle: MCP(9), PIP(10), DIP(11), Tip(12)
        joints_21[:, 9] = joints_16[:, 4]   # Middle MCP
        joints_21[:, 10] = joints_16[:, 5]  # Middle PIP
        joints_21[:, 11] = joints_16[:, 6]  # Middle DIP
        joints_21[:, 12] = fingertips[:, 2] # Middle Tip
        
        # Ring: MCP(13), PIP(14), DIP(15), Tip(16)
        joints_21[:, 13] = joints_16[:, 10] # Ring MCP
        joints_21[:, 14] = joints_16[:, 11] # Ring PIP
        joints_21[:, 15] = joints_16[:, 12] # Ring DIP
        joints_21[:, 16] = fingertips[:, 3] # Ring Tip
        
        # Pinky: MCP(17), PIP(18), DIP(19), Tip(20)
        joints_21[:, 17] = joints_16[:, 7]  # Pinky MCP
        joints_21[:, 18] = joints_16[:, 8]  # Pinky PIP
        joints_21[:, 19] = joints_16[:, 9]  # Pinky DIP
        joints_21[:, 20] = fingertips[:, 4] # Pinky Tip
        
        return joints_21


def axis_angle_to_6d(axis_angle: np.ndarray) -> np.ndarray:
    """
    将axis-angle表示转换为6D rotation表示
    
    Args:
        axis_angle: [3] 或 [N, 3] axis-angle向量
    
    Returns:
        rot_6d: [6] 或 [N, 6] 6D rotation（旋转矩阵的前两列）
    """
    if axis_angle.ndim == 1:
        return _axis_angle_to_6d_single(axis_angle)
    else:
        return np.stack([_axis_angle_to_6d_single(aa) for aa in axis_angle])


def axis_angle_to_6d_batch_torch(
    axis_angle: torch.Tensor,
) -> torch.Tensor:
    """axis-angle [N, 3] → 6D rotation [N, 6]，纯 torch，可在 GPU 上运行。

    6D 表示取旋转矩阵前两列按列优先展平：[R[:,0], R[:,1]] → [r00,r10,r20, r01,r11,r21]
    与 numpy 版本格式一致（R[:, :2].flatten(order='F')）。
    """
    N = axis_angle.shape[0]
    angle = axis_angle.norm(dim=-1, keepdim=True).clamp(min=1e-8)  # [N,1]
    axis = axis_angle / angle  # [N,3]

    # Rodrigues: R = cos*I + (1-cos)*outer(axis,axis) + sin*K
    cos = angle.cos()   # [N,1]
    sin = angle.sin()   # [N,1]

    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zeros = torch.zeros(N, device=axis_angle.device, dtype=axis_angle.dtype)

    # 旋转矩阵各元素
    R00 = cos.squeeze() + (1 - cos.squeeze()) * x * x
    R01 = (1 - cos.squeeze()) * x * y - sin.squeeze() * z
    R10 = (1 - cos.squeeze()) * x * y + sin.squeeze() * z
    R11 = cos.squeeze() + (1 - cos.squeeze()) * y * y
    R20 = (1 - cos.squeeze()) * x * z - sin.squeeze() * y  # noqa: F841 (used below)
    R21 = (1 - cos.squeeze()) * y * z + sin.squeeze() * x  # noqa: F841

    # 处理 angle≈0 的帧（直接用单位矩阵前两列）
    near_zero = (axis_angle.norm(dim=-1) < 1e-8)  # [N]
    R00 = torch.where(near_zero, torch.ones_like(R00), R00)
    R01 = torch.where(near_zero, zeros, R01)
    R10 = torch.where(near_zero, zeros, R10)
    R11 = torch.where(near_zero, torch.ones_like(R11), R11)
    R20 = torch.where(near_zero, zeros, R20)
    R21 = torch.where(near_zero, zeros, R21)

    # 拼成 [N, 6]：前两列展平 [r00,r10,r20, r01,r11,r21]
    rot6d = torch.stack([R00, R10, R20, R01, R11, R21], dim=-1)
    return rot6d


def rotate_axis_angle_batch_torch(
    aa: torch.Tensor,
    R: torch.Tensor,
) -> torch.Tensor:
    """将 axis-angle [N,3] 左乘旋转矩阵 R（可以是 [3,3] 或 [N,3,3]）。

    R_new = R @ R_aa，结果转回 axis-angle [N,3]。
    """
    N = aa.shape[0]
    angle = aa.norm(dim=-1, keepdim=True).clamp(min=1e-8)  # [N,1]
    axis = aa / angle  # [N,3]
    cos = angle.cos().squeeze(-1)   # [N]
    sin = angle.sin().squeeze(-1)   # [N]

    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    # 构建 R_aa [N,3,3]
    zeros = torch.zeros(N, device=aa.device, dtype=aa.dtype)
    one_m_cos = 1 - cos
    R_aa = torch.stack([
        cos + one_m_cos*x*x,       one_m_cos*x*y - sin*z,  one_m_cos*x*z + sin*y,
        one_m_cos*x*y + sin*z,     cos + one_m_cos*y*y,    one_m_cos*y*z - sin*x,
        one_m_cos*x*z - sin*y,     one_m_cos*y*z + sin*x,  cos + one_m_cos*z*z,
    ], dim=-1).reshape(N, 3, 3)

    # 处理 angle≈0
    near_zero = (aa.norm(dim=-1) < 1e-8).unsqueeze(-1).unsqueeze(-1)  # [N,1,1]
    eye = torch.eye(3, device=aa.device, dtype=aa.dtype).unsqueeze(0).expand(N, -1, -1)
    R_aa = torch.where(near_zero, eye, R_aa)

    # R_new = R @ R_aa
    if R.dim() == 2:
        R_new = R.unsqueeze(0) @ R_aa  # [N,3,3]
    else:
        R_new = R @ R_aa  # [N,3,3]

    # 旋转矩阵 → axis-angle（Rodrigues 逆）
    trace = R_new[:, 0, 0] + R_new[:, 1, 1] + R_new[:, 2, 2]
    angle_new = torch.acos(((trace - 1) / 2).clamp(-1, 1))  # [N]
    sin_new = angle_new.sin()
    safe_sin = sin_new.clamp(min=1e-8)
    ax = torch.stack([
        R_new[:, 2, 1] - R_new[:, 1, 2],
        R_new[:, 0, 2] - R_new[:, 2, 0],
        R_new[:, 1, 0] - R_new[:, 0, 1],
    ], dim=-1) / (2 * safe_sin.unsqueeze(-1))  # [N,3]

    aa_new = ax * angle_new.unsqueeze(-1)
    # angle≈0 时返回零向量
    near_zero_1d = (angle_new < 1e-8).unsqueeze(-1)
    aa_new = torch.where(near_zero_1d, torch.zeros_like(aa_new), aa_new)
    return aa_new


def _axis_angle_to_6d_single(axis_angle: np.ndarray) -> np.ndarray:
    """单个axis-angle到6D的转换（Zhou et al. 标准：列优先 [R00,R10,R20,R01,R11,R21]）"""
    angle = np.linalg.norm(axis_angle)
    if angle < 1e-8:
        # 单位旋转：I的前两列按列优先展开 [1,0,0, 0,1,0]
        return np.array([1, 0, 0, 0, 1, 0], dtype=np.float32)
    
    axis = axis_angle / angle
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    
    # Rodrigues公式
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    
    # 取前两列，按列优先展开：[R00,R10,R20,R01,R11,R21]（与 torch 版本一致）
    rot_6d = R[:, :2].flatten(order='F')
    return rot_6d.astype(np.float32)


def axis_angle_to_rotation_matrix(axis_angle: np.ndarray) -> np.ndarray:
    """
    将axis-angle表示转换为旋转矩阵
    
    Args:
        axis_angle: [3] 或 [N, 3] axis-angle向量
    
    Returns:
        R: [3, 3] 或 [N, 3, 3] 旋转矩阵
    """
    if axis_angle.ndim == 1:
        return _axis_angle_to_rotation_matrix_single(axis_angle)
    else:
        return np.stack([_axis_angle_to_rotation_matrix_single(aa) for aa in axis_angle])


def _axis_angle_to_rotation_matrix_single(axis_angle: np.ndarray) -> np.ndarray:
    """单个axis-angle到旋转矩阵的转换"""
    angle = np.linalg.norm(axis_angle)
    if angle < 1e-8:
        return np.eye(3, dtype=np.float32)
    
    axis = axis_angle / angle
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    return R.astype(np.float32)


def create_mano_layer(
    mano_model_path: str,
    is_rhand: bool = True,
    use_pca: bool = False,
    flat_hand_mean: bool = False,
    device: str = 'cpu'
) -> MANOWithTips:
    """
    创建MANO层包装器的便捷函数
    
    Args:
        mano_model_path: MANO模型目录路径
        is_rhand: 是否为右手
        use_pca: 是否使用PCA姿态表示
        flat_hand_mean: 是否使用平手均值
        device: 计算设备
    
    Returns:
        MANOWithTips实例
    """
    return MANOWithTips(
        mano_model_path=mano_model_path,
        is_rhand=is_rhand,
        use_pca=use_pca,
        flat_hand_mean=flat_hand_mean,
        device=device
    )


def compute_joints_from_mano_params(
    mano_layer: MANOWithTips,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    transl: Optional[np.ndarray] = None,
    betas: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    从MANO参数计算21个关节点位置
    
    这是一个便捷函数，处理numpy到torch的转换
    
    Args:
        mano_layer: MANOWithTips实例
        global_orient: [3] 全局旋转（axis-angle）
        hand_pose: [45] 手指姿态（15关节 × 3 axis-angle）
        transl: [3] 全局平移（可选）
        betas: [10] 形状参数（可选）
    
    Returns:
        joints_21: [21, 3] D162格式的21关节点
    """
    # 转换为torch张量
    global_orient_t = torch.tensor(global_orient, dtype=torch.float32).unsqueeze(0)
    hand_pose_t = torch.tensor(hand_pose, dtype=torch.float32).unsqueeze(0)
    
    transl_t = None
    if transl is not None:
        transl_t = torch.tensor(transl, dtype=torch.float32).unsqueeze(0)
    
    betas_t = None
    if betas is not None:
        betas_t = torch.tensor(betas, dtype=torch.float32).unsqueeze(0)
    
    # 前向传播
    with torch.no_grad():
        output = mano_layer.forward(
            global_orient=global_orient_t,
            hand_pose=hand_pose_t,
            transl=transl_t,
            betas=betas_t
        )
    
    # 转换回numpy
    joints_21 = output['joints_21'].squeeze(0).cpu().numpy()
    
    return joints_21


# 关节名称映射（用于调试和可视化）
JOINT_NAMES_21 = [
    'Wrist',
    'Thumb_MCP', 'Thumb_PIP', 'Thumb_DIP', 'Thumb_Tip',
    'Index_MCP', 'Index_PIP', 'Index_DIP', 'Index_Tip',
    'Middle_MCP', 'Middle_PIP', 'Middle_DIP', 'Middle_Tip',
    'Ring_MCP', 'Ring_PIP', 'Ring_DIP', 'Ring_Tip',
    'Pinky_MCP', 'Pinky_PIP', 'Pinky_DIP', 'Pinky_Tip',
]

# 原始MANO关节名称
JOINT_NAMES_16_ORIGINAL = [
    'Wrist',
    'Index_MCP', 'Index_PIP', 'Index_DIP',
    'Middle_MCP', 'Middle_PIP', 'Middle_DIP',
    'Pinky_MCP', 'Pinky_PIP', 'Pinky_DIP',
    'Ring_MCP', 'Ring_PIP', 'Ring_DIP',
    'Thumb_MCP', 'Thumb_PIP', 'Thumb_DIP',
]


def verify_joint_order(joints_21: np.ndarray, verbose: bool = False) -> bool:
    """
    验证21关节的顺序是否正确
    
    通过检查关节之间的距离关系来验证顺序：
    - 每个手指的关节应该是顺序连接的
    - 指尖应该是每个手指链的末端
    
    Args:
        joints_21: [21, 3] 或 [B, 21, 3] 关节位置
        verbose: 是否打印详细信息
    
    Returns:
        is_valid: 关节顺序是否有效
    """
    if joints_21.ndim == 3:
        joints_21 = joints_21[0]  # 取第一个batch
    
    is_valid = True
    
    # 检查每个手指的关节链
    finger_chains = {
        'Thumb': [1, 2, 3, 4],
        'Index': [5, 6, 7, 8],
        'Middle': [9, 10, 11, 12],
        'Ring': [13, 14, 15, 16],
        'Pinky': [17, 18, 19, 20],
    }
    
    wrist = joints_21[0]
    
    for finger_name, indices in finger_chains.items():
        # 检查MCP到手腕的距离
        mcp = joints_21[indices[0]]
        dist_to_wrist = np.linalg.norm(mcp - wrist)
        
        if verbose:
            print(f"{finger_name}:")
            print(f"  MCP-Wrist距离: {dist_to_wrist:.4f}")
        
        # 检查关节链的距离
        for i in range(len(indices) - 1):
            j1 = joints_21[indices[i]]
            j2 = joints_21[indices[i + 1]]
            dist = np.linalg.norm(j2 - j1)
            
            if verbose:
                print(f"  {JOINT_NAMES_21[indices[i]]} -> {JOINT_NAMES_21[indices[i+1]]}: {dist:.4f}")
            
            # 检查距离是否合理（不能太大或太小）
            if dist > 0.1 or dist < 0.001:
                if verbose:
                    print(f"  警告: 距离异常！")
                is_valid = False
    
    return is_valid


def joints_to_wrist_relative(
    joints: Union[np.ndarray, torch.Tensor]
) -> Union[np.ndarray, torch.Tensor]:
    """将 21x3 关节坐标转换为 wrist-relative。

    支持形状 [..., 21, 3] 的 numpy / torch 输入，返回同类型结果。
    """
    return joints - joints[..., :1, :]
