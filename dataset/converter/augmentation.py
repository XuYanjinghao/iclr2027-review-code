"""
数据增强模块

实现Being-H0论文中的数据增强策略：
1. 镜像增强（Mirroring）
2. 深度缩放（Depth Scaling）
3. 平面内旋转（In-Plane Rotation）

所有增强必须同时应用于图像和3D数据以保持一致性
"""

import numpy as np
import cv2
from typing import Tuple, Dict
from scipy.spatial.transform import Rotation as R


class DataAugmentation:
    """数据增强器
    
    提供与Being-H0论文一致的数据增强方法
    """
    
    def __init__(self, seed: int = None):
        """
        Args:
            seed: 随机种子
        """
        if seed is not None:
            np.random.seed(seed)
    
    def mirror_augment(
        self,
        image: np.ndarray,
        mano_data: np.ndarray,
        bimanual: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        镜像增强
        
        对图像和3D数据同时应用水平翻转，并交换左右手
        
        Args:
            image: 原始图像 [H, W, 3]
            mano_data: MANO-D162数据 [324](双手) 或 [162](单手)
            bimanual: 是否为双手数据
        
        Returns:
            aug_image: 增强后的图像
            aug_mano: 增强后的MANO数据
        """
        # 1. 图像水平翻转
        aug_image = cv2.flip(image, 1)
        
        # 2. 处理MANO数据
        if bimanual and len(mano_data) == 324:
            # 双手数据：分离左右手
            left_hand = mano_data[:162].copy()
            right_hand = mano_data[162:].copy()
            
            # 翻转每只手的数据
            left_hand_flipped = self._flip_single_hand_mano(left_hand)
            right_hand_flipped = self._flip_single_hand_mano(right_hand)
            
            # 交换左右手
            aug_mano = np.concatenate([right_hand_flipped, left_hand_flipped])
        else:
            # 单手数据
            aug_mano = self._flip_single_hand_mano(mano_data)
        
        return aug_image, aug_mano
    
    def _flip_single_hand_mano(self, hand_data: np.ndarray) -> np.ndarray:
        """
        翻转单手MANO数据
        
        MANO-D162格式: θ(90) + r_rot(6) + p_wrist(3) + j(63)
        
        Args:
            hand_data: 单手数据 [162]
        
        Returns:
            flipped_data: 翻转后的数据 [162]
        """
        flipped = hand_data.copy()
        
        # 定义YZ平面反射矩阵 (x轴反转)
        M_reflect = np.array([
            [-1, 0, 0],
            [0, 1, 0],
            [0, 0, 1]
        ], dtype=np.float32)
        
        # θ (关节旋转, 90维, 6D rotation): 索引 0-89
        # 15个手指关节，每个6D (6x15=90)
        for finger_joint_idx in range(15):
            idx_start = finger_joint_idx * 6
            rot_6d = flipped[idx_start:idx_start + 6]
            
            # 6D → 旋转矩阵 → 反射变换 → 6D
            rot_mat = self._rotation_6d_to_matrix(rot_6d)
            rot_mat_reflected = M_reflect @ rot_mat @ M_reflect.T
            flipped[idx_start:idx_start + 6] = self._rotation_matrix_to_6d(rot_mat_reflected)
        
        # r_rot (手腕旋转, 6D): 索引 90-95
        rot_6d_wrist = flipped[90:96]
        rot_mat_wrist = self._rotation_6d_to_matrix(rot_6d_wrist)
        rot_mat_wrist_reflected = M_reflect @ rot_mat_wrist @ M_reflect.T
        flipped[90:96] = self._rotation_matrix_to_6d(rot_mat_wrist_reflected)
        
        # τ (平移, 3维): 索引 96-98
        # x坐标反转
        flipped[96] = -flipped[96]  # τ_x
        # τ_y, τ_z 保持不变
        
        # j (关节位置, 63维 = 21关节×3): 索引 99-161
        # x坐标反转
        for i in range(21):
            joint_idx = 99 + i * 3
            flipped[joint_idx] = -flipped[joint_idx]  # j_x
            # j_y, j_z 保持不变
        
        return flipped
    
    def depth_scale(
        self,
        image: np.ndarray,
        mano_data: np.ndarray,
        scale_range: Tuple[float, float] = (0.8, 1.2)
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        深度缩放增强
        
        模拟手在不同距离的情况
        
        Args:
            image: 原始图像 [H, W, 3]
            mano_data: MANO-D162数据
            scale_range: 缩放因子范围 (min, max)
        
        Returns:
            aug_image: 增强后的图像
            aug_mano: 增强后的MANO数据
        """
        # 采样缩放因子
        lambda_scale = np.random.uniform(scale_range[0], scale_range[1])
        
        # 1. 缩放3D数据的z坐标
        aug_mano = mano_data.copy()
        
        # 处理每只手（支持单手162或双手324）
        num_hands = 2 if len(mano_data) == 324 else 1
        for hand_idx in range(num_hands):
            offset = hand_idx * 162
            
            # τ_z (平移z): 索引 98
            aug_mano[offset + 98] *= lambda_scale
            
            # j_z (关节z坐标): 索引 99, 102, 105, ...
            for i in range(21):
                joint_z_idx = offset + 99 + i * 3 + 2  # z坐标是第3维
                aug_mano[joint_z_idx] *= lambda_scale
        
        # 2. 缩放图像
        # 物体变远(lambda>1)，图像应该变小
        s_img = 1.0 / lambda_scale
        
        H, W = image.shape[:2]
        new_h = int(H * s_img)
        new_w = int(W * s_img)
        
        # Resize图像
        scaled_img = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Center crop/pad回原始尺寸
        aug_image = np.zeros_like(image)
        y_offset = (H - new_h) // 2
        x_offset = (W - new_w) // 2
        
        if s_img < 1.0:
            # 图像变小，需要pad
            aug_image[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = scaled_img
        else:
            # 图像变大，需要crop
            crop_y = -y_offset
            crop_x = -x_offset
            aug_image = scaled_img[crop_y:crop_y+H, crop_x:crop_x+W]
        
        return aug_image, aug_mano
    
    def inplane_rotation(
        self,
        image: np.ndarray,
        mano_data: np.ndarray,
        angle_range: Tuple[float, float] = (-30.0, 30.0)
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        平面内旋转增强
        
        模拟相机或手围绕光轴（Z轴）的旋转
        
        注意：平面内旋转是整个手部作为刚体的旋转，因此：
        - 旋转：p_wrist(绝对手腕位置)、J(关节位置)、r_rot(全局旋转)
        - 不旋转：θ(手指关节局部旋转)，因为手部内部姿态相对不变
        
        Args:
            image: 原始图像 [H, W, 3]
            mano_data: MANO-D162数据
            angle_range: 旋转角度范围（度）
        
        Returns:
            aug_image: 增强后的图像
            aug_mano: 增强后的MANO数据
        """
        # 采样旋转角度
        angle_deg = np.random.uniform(angle_range[0], angle_range[1])
        angle_rad = np.deg2rad(angle_deg)
        
        # 1. 旋转图像
        H, W = image.shape[:2]
        center = (W // 2, H // 2)
        M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        aug_image = cv2.warpAffine(
            image, M, (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )
        
        # 2. 旋转3D数据
        # 构造绕Z轴的旋转矩阵
        R_z = self._rotation_matrix_z(angle_rad)
        
        aug_mano = mano_data.copy()
        
        # 处理每只手
        num_hands = 2 if len(mano_data) == 324 else 1
        for hand_idx in range(num_hands):
            offset = hand_idx * 162
            
            # 旋转平移向量τ
            tau = aug_mano[offset + 96:offset + 99]  # [3]
            aug_mano[offset + 96:offset + 99] = R_z @ tau
            
            # 旋转关节位置j
            for i in range(21):
                joint_idx = offset + 99 + i * 3
                joint = aug_mano[joint_idx:joint_idx + 3]  # [3]
                aug_mano[joint_idx:joint_idx + 3] = R_z @ joint
            
            # 旋转全局旋转r_rot (6D)
            # 注意：手指关节θ (索引0-89) 不旋转，因为它们是局部旋转，
            # 在平面内旋转中手部内部姿态保持不变
            rot_6d_wrist = aug_mano[offset + 90:offset + 96]
            rot_mat_wrist = self._rotation_6d_to_matrix(rot_6d_wrist)
            rot_mat_wrist_rotated = R_z @ rot_mat_wrist
            aug_mano[offset + 90:offset + 96] = self._rotation_matrix_to_6d(rot_mat_wrist_rotated)
        
        return aug_image, aug_mano
    
    @staticmethod
    def _rotation_matrix_z(angle_rad: float) -> np.ndarray:
        """
        构造绕Z轴的旋转矩阵
        
        Args:
            angle_rad: 旋转角度（弧度）
        
        Returns:
            R_z: 3x3旋转矩阵
        """
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        
        R_z = np.array([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1]
        ], dtype=np.float32)
        
        return R_z
    
    @staticmethod
    def _rotation_6d_to_matrix(rot_6d: np.ndarray) -> np.ndarray:
        """
        将6D旋转表示转换为3x3旋转矩阵
        
        6D表示：使用旋转矩阵的前两列 [a1, a2]
        算法：Zhou et al. "On the Continuity of Rotation Representations"
        
        Args:
            rot_6d: 6D旋转向量 [6]
        
        Returns:
            rot_mat: 3x3旋转矩阵
        """
        a1 = rot_6d[:3]
        a2 = rot_6d[3:6]
        
        # Gram-Schmidt正交化
        b1 = a1 / (np.linalg.norm(a1) + 1e-8)
        b2 = a2 - np.dot(b1, a2) * b1
        b2 = b2 / (np.linalg.norm(b2) + 1e-8)
        b3 = np.cross(b1, b2)
        
        rot_mat = np.stack([b1, b2, b3], axis=1).astype(np.float32)
        return rot_mat
    
    @staticmethod
    def _rotation_matrix_to_6d(rot_mat: np.ndarray) -> np.ndarray:
        """
        将3x3旋转矩阵转换为6D旋转表示
        
        6D表示：使用旋转矩阵的前两列
        
        Args:
            rot_mat: 3x3旋转矩阵
        
        Returns:
            rot_6d: 6D旋转向量 [6]
        """
        rot_6d = np.concatenate([rot_mat[:, 0], rot_mat[:, 1]]).astype(np.float32)
        return rot_6d
    
    def apply_random_augmentation(
        self,
        image: np.ndarray,
        mano_data: np.ndarray,
        prob_mirror: float = 0.5,
        prob_depth_scale: float = 0.3,
        prob_inplane_rot: float = 0.3
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        随机应用一种或多种增强
        
        Args:
            image: 原始图像
            mano_data: MANO数据
            prob_mirror: 镜像增强概率
            prob_depth_scale: 深度缩放概率
            prob_inplane_rot: 平面内旋转概率
        
        Returns:
            aug_image: 增强后的图像
            aug_mano: 增强后的MANO数据
        """
        aug_image = image.copy()
        aug_mano = mano_data.copy()
        
        # 镜像增强
        if np.random.random() < prob_mirror:
            aug_image, aug_mano = self.mirror_augment(aug_image, aug_mano)
        
        # 深度缩放
        if np.random.random() < prob_depth_scale:
            aug_image, aug_mano = self.depth_scale(aug_image, aug_mano)
        
        # 平面内旋转
        if np.random.random() < prob_inplane_rot:
            aug_image, aug_mano = self.inplane_rotation(aug_image, aug_mano)
        
        return aug_image, aug_mano


def split_bimanual(mano_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    分离双手MANO数据
    
    Args:
        mano_data: 双手数据 [324]
    
    Returns:
        left_hand: 左手数据 [162]
        right_hand: 右手数据 [162]
    """
    assert len(mano_data) == 324, "Input must be bimanual data (324 dims)"
    return mano_data[:162], mano_data[162:]


def concat_bimanual(left_hand: np.ndarray, right_hand: np.ndarray) -> np.ndarray:
    """
    合并双手MANO数据
    
    Args:
        left_hand: 左手数据 [162]
        right_hand: 右手数据 [162]
    
    Returns:
        mano_data: 双手数据 [324]
    """
    assert len(left_hand) == 162 and len(right_hand) == 162
    return np.concatenate([left_hand, right_hand])
