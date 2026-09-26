"""
相机内参对齐模块

实现弱透视投影对齐，将不同相机参数的数据统一到标准相机空间
参考: Being-H0论文的相机对齐方法
"""

import numpy as np
import cv2
from typing import Dict, Tuple, Optional

import torch
import torch.nn.functional as F


class WeakPerspectiveAligner:
    """弱透视投影对齐器
    
    将不同相机内参的图像和3D数据统一到标准相机空间，
    消除不同相机带来的尺度差异。
    
    核心思想:
    - 图像: 通过仿射变换调整到目标分辨率和焦距
    - 3D数据(τ平移和j关节): 在弱透视假设下保持不变
    
    Args:
        target_fx: 目标焦距x
        target_fy: 目标焦距y  
        target_cx: 目标主点x
        target_cy: 目标主点y
        target_size: 目标图像尺寸 (width, height)
    """
    
    def __init__(
        self,
        target_fx: float = 224.0,
        target_fy: float = 224.0,
        target_cx: float = 112.0,
        target_cy: float = 112.0,
        target_size: Tuple[int, int] = (224, 224)
    ):
        self.target_fx = target_fx
        self.target_fy = target_fy
        self.target_cx = target_cx
        self.target_cy = target_cy
        self.target_size = target_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def align(
        self,
        image: np.ndarray,
        intrinsics_src: Dict[str, float],
        mano_data: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        对齐图像和3D数据到标准相机空间。

        正确的相机对齐原理：
          对于相机坐标系下的3D点 (X, Y, Z)，用原始相机投影：
            u_src = fx_src * X/Z + cx_src
          对齐后图像应满足：用目标内参渲染3D点的投影 = 原始图像像素经仿射变换后的坐标：
            u_target = fx_target * X/Z + cx_target
                     = sx * scale_x * u_src + dx
          其中 sx = fx_target/(fx_src*scale_x)，dx = cx_target - sx*cx_src*scale_x。
          由于 sx*scale_x = fx_target/fx_src，代入即得：
            fx_target * X/Z + cx_target = fx_target/fx_src * (fx_src*X/Z) + cx_target = fx_target*X/Z + cx_target ✓

          因此 3D 坐标无需变换，只需对图像应用完整仿射矩阵（包含 FOV 调整），
          然后用目标内参 (fx_target, cx_target) 渲染即可保持投影一致性。

        Args:
            image: 原始图像 [H, W, 3] uint8
            intrinsics_src: 源相机内参 {'fx', 'fy', 'cx', 'cy'}
            mano_data: MANO-D162数据 [324] 或 [162] (单手)
                      格式: θ(90) + r_rot(6) + τ(3) + j(63) = 162维
                      双手: [left_162, right_162] = 324维

        Returns:
            aligned_image: 对齐后的图像 [224, 224, 3]
            aligned_mano: 对齐后的MANO数据 (维度与输入相同，3D坐标不变)
        """
        fx_src = intrinsics_src.get('fx', 500.0)
        fy_src = intrinsics_src.get('fy', 500.0)
        cx_src = intrinsics_src.get('cx', image.shape[1] / 2)
        cy_src = intrinsics_src.get('cy', image.shape[0] / 2)

        src_h, src_w = image.shape[:2]
        target_w, target_h = self.target_size

        # 相机对齐的正确做法：
        # 目标是让 3D 点 (X,Y,Z) 在目标内参下的投影 = 对齐后图像中对应像素位置
        # 原始投影: u_src = fx_src * X/Z + cx_src
        # 目标投影: u_tgt = fx_tgt * X/Z + cx_tgt
        # 因此需要对图像做如下仿射变换：
        #   u_tgt = (fx_tgt / fx_src) * (u_src - cx_src) + cx_tgt
        #         = (fx_tgt / fx_src) * u_src + (cx_tgt - fx_tgt/fx_src * cx_src)
        # 即缩放系数 s = fx_tgt / fx_src，偏移 d = cx_tgt - s * cx_src
        # 这样变换后的图像尺寸可能不是 target_size，需要额外 resize

        sx = self.target_fx / fx_src
        sy = self.target_fy / fy_src
        dx = self.target_cx - sx * cx_src
        dy = self.target_cy - sy * cy_src

        # 仿射变换后的图像尺寸（FOV 对齐后的自然尺寸）
        # 变换后图像范围：x ∈ [dx, sx*src_w + dx]，y ∈ [dy, sy*src_h + dy]
        # 我们直接输出到 target_size 画布上
        M = np.array([
            [sx, 0,  dx],
            [0,  sy, dy]
        ], dtype=np.float32)

        aligned_image = cv2.warpAffine(
            image,
            M,
            self.target_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )

        # 3D 坐标不变（用目标内参渲染变换后图像的3D投影一致）
        aligned_mano = mano_data.copy()

        return aligned_image, aligned_mano
    
    def align_batch(
        self,
        images: np.ndarray,
        intrinsics_src: Dict[str, float],
        mano_data: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        批量对齐图像和3D数据（GPU加速）

        同一 episode 内相机内参固定，仿射矩阵只需计算一次，
        所有帧通过 torch.nn.functional.grid_sample 在 GPU 上一次完成。

        Args:
            images: 原始图像序列 [T, H, W, 3] uint8
            intrinsics_src: 源相机内参
            mano_data: MANO-D162数据序列 [T, 324] 或 [T, 162]

        Returns:
            aligned_images: 对齐后的图像 [T, 224, 224, 3] uint8
            aligned_mano: 对齐后的MANO数据（3D坐标不变，直接复制）
        """
        T, src_h, src_w = images.shape[:3]
        target_w, target_h = self.target_size

        fx_src = intrinsics_src.get('fx', 500.0)
        fy_src = intrinsics_src.get('fy', 500.0)
        cx_src = intrinsics_src.get('cx', src_w / 2.0)
        cy_src = intrinsics_src.get('cy', src_h / 2.0)

        sx = self.target_fx / fx_src
        sy = self.target_fy / fy_src
        dx = self.target_cx - sx * cx_src
        dy = self.target_cy - sy * cy_src

        # 构建 theta [1, 2, 3]，用于 affine_grid
        # grid_sample 使用归一化坐标 [-1, 1]，需将像素空间仿射矩阵转换
        # 像素坐标仿射: x_src = (1/sx)*x_tgt - dx/sx
        # 归一化坐标转换: x_norm = 2*x_pixel/(W-1) - 1
        # 合并后得到归一化空间的仿射矩阵
        inv_sx = 1.0 / sx
        inv_sy = 1.0 / sy

        # 归一化空间仿射矩阵（从目标归一化坐标 → 源归一化坐标）
        # x_src_norm = inv_sx * (target_w-1)/(src_w-1) * x_tgt_norm
        #            + (inv_sx * (target_w-1)/2 - dx/sx + 0.5 - src_w/2) * 2/(src_w-1)
        tw_1 = target_w - 1
        th_1 = target_h - 1
        sw_1 = src_w - 1
        sh_1 = src_h - 1

        a00 = inv_sx * tw_1 / sw_1
        a02 = (inv_sx * (tw_1 / 2.0) - dx * inv_sx + 0.5 - src_w / 2.0) * 2.0 / sw_1
        a11 = inv_sy * th_1 / sh_1
        a12 = (inv_sy * (th_1 / 2.0) - dy * inv_sy + 0.5 - src_h / 2.0) * 2.0 / sh_1

        theta = torch.tensor(
            [[[a00, 0.0, a02],
              [0.0, a11, a12]]],
            dtype=torch.float32,
            device=self.device
        ).expand(T, -1, -1)  # [T, 2, 3]

        # [T, H, W, 3] uint8 → [T, 3, H, W] float32
        imgs_t = torch.from_numpy(images).to(self.device)          # [T, H, W, 3]
        imgs_t = imgs_t.permute(0, 3, 1, 2).float() / 255.0        # [T, 3, H, W]

        grid = F.affine_grid(theta, (T, 3, target_h, target_w), align_corners=True)
        out = F.grid_sample(imgs_t, grid, mode='bilinear',
                            padding_mode='zeros', align_corners=True)  # [T, 3, H, W]

        # [T, 3, H, W] → [T, H, W, 3] uint8
        out_np = (out.permute(0, 2, 3, 1).clamp(0, 1) * 255).byte().cpu().numpy()

        return out_np, mano_data.copy()
    
    def get_transform_matrix(
        self,
        intrinsics_src: Dict[str, float]
    ) -> np.ndarray:
        """
        获取仿射变换矩阵（不应用到数据）
        
        Args:
            intrinsics_src: 源相机内参
        
        Returns:
            M: 2x3仿射变换矩阵
        """
        fx_src = intrinsics_src.get('fx', 500.0)
        fy_src = intrinsics_src.get('fy', 500.0)
        cx_src = intrinsics_src.get('cx', self.target_size[0] / 2)
        cy_src = intrinsics_src.get('cy', self.target_size[1] / 2)
        
        sx = self.target_fx / fx_src
        sy = self.target_fy / fy_src
        dx = self.target_cx - sx * cx_src
        dy = self.target_cy - sy * cy_src
        
        M = np.array([
            [sx, 0, dx],
            [0, sy, dy]
        ], dtype=np.float32)
        
        return M


class CameraIntrinsicsEstimator:
    """相机内参估计器
    
    用于估计缺失相机内参的数据集
    """
    
    @staticmethod
    def estimate_from_image_size(
        image_width: int,
        image_height: int,
        fov_deg: float = 60.0
    ) -> Dict[str, float]:
        """
        根据图像尺寸和视场角估计相机内参
        
        Args:
            image_width: 图像宽度
            image_height: 图像高度
            fov_deg: 水平视场角（度）
        
        Returns:
            intrinsics: 估计的相机内参
        """
        # 根据FOV计算焦距
        # fx = width / (2 * tan(fov/2))
        fov_rad = np.deg2rad(fov_deg)
        fx = image_width / (2 * np.tan(fov_rad / 2))
        fy = fx  # 假设像素是方形的
        
        # 主点通常在图像中心
        cx = image_width / 2.0
        cy = image_height / 2.0
        
        return {
            'fx': fx,
            'fy': fy,
            'cx': cx,
            'cy': cy
        }
    
    @staticmethod
    def get_default_intrinsics(image_size: Optional[Tuple[int, int]] = None) -> Dict[str, float]:
        """
        获取默认相机内参
        
        Args:
            image_size: 图像尺寸 (width, height)，如果提供则基于尺寸估计
        
        Returns:
            intrinsics: 默认相机内参
        """
        if image_size:
            return CameraIntrinsicsEstimator.estimate_from_image_size(
                image_size[0], image_size[1]
            )
        else:
            # 返回常用的默认值
            return {
                'fx': 500.0,
                'fy': 500.0,
                'cx': 250.0,
                'cy': 250.0
            }
