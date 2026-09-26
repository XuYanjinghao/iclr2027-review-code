"""
DexYCB数据集转换器

DexYCB原始数据结构:
DexYCB/
├── 20200709-subject-01/          # subject目录
│   ├── 20200709_141754/          # 序列目录
│   │   ├── 836212060125/         # 相机序列号目录
│   │   │   ├── color_000000.jpg  # RGB图像
│   │   │   ├── aligned_depth_to_color_000000.png  # 深度图
│   │   │   └── labels_000000.npz  # 标注
│   │   ├── meta.yml              # 序列元数据
│   │   └── pose.npz              # MANO姿态
│   └── ...
├── calibration/                  # 标定数据
│   ├── intrinsics/
│   └── mano_*/
└── models/                       # YCB物体模型

任务识别策略:
- 使用 ycb_ids[ycb_grasp_ind] 作为任务标识
- task_id格式: task_{ycb_id:03d}
- 示例: task_002 (YCB物体002)

MANO数据格式:
- pose_m: [T, 1, 51] - MANO参数 (3 global_orient + 48 hand_pose)
- 需要转换为MANO-D162格式
"""

import json
import yaml
from pathlib import Path
from typing import Dict, List, Optional
from collections import defaultdict

import cv2
import numpy as np
import torch
from tqdm import tqdm

try:
    import smplx
    SMPLX_AVAILABLE = True
except ImportError:
    SMPLX_AVAILABLE = False
    print("警告: smplx未安装，无法进行MANO FK计算")

from .base_converter import BaseDatasetConverter, get_default_mano_model_path
from .mano_utils import MANOWithTips, axis_angle_to_6d, joints_to_wrist_relative


class DexYCBConverter(BaseDatasetConverter):
    """DexYCB数据集转换器
    
    将DexYCB数据集转换为任务级组织的LeRobot格式
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 初始化MANO层（使用新的MANOWithTips包装器，返回21关节点）
        self.mano_layer_right = None
        self.mano_layer_left = None
        self.pca_components_right: Optional[np.ndarray] = None  # [45, 45]
        self.pca_mean_right: Optional[np.ndarray] = None        # [45]
        self.pca_components_left: Optional[np.ndarray] = None
        self.pca_mean_left: Optional[np.ndarray] = None
        if SMPLX_AVAILABLE and Path(self.mano_model_path).exists():
            try:
                self.mano_layer_right = MANOWithTips(
                    mano_model_path=str(self.mano_model_path),
                    is_rhand=True,
                    use_pca=True,
                    num_pca_comps=45,
                    flat_hand_mean=False
                )
                self.mano_layer_left = MANOWithTips(
                    mano_model_path=str(self.mano_model_path),
                    is_rhand=False,
                    use_pca=True,
                    num_pca_comps=45,
                    flat_hand_mean=False
                )
                # 缓存PCA矩阵，用于将PCA系数展开为axis-angle（存入D162的hand_pose_6d）
                self.pca_components_right = self.mano_layer_right.mano.np_hand_components  # [45, 45]
                self.pca_mean_right = self.mano_layer_right.mano.hand_mean.detach().cpu().numpy()  # [45]
                self.pca_components_left = self.mano_layer_left.mano.np_hand_components
                self.pca_mean_left = self.mano_layer_left.mano.hand_mean.detach().cpu().numpy()
            except Exception as e:
                print(f"警告: MANO模型加载失败: {e}")
    
    def identify_tasks(self) -> Dict[str, List[Dict]]:
        """识别任务并按序列分组episodes（每个序列的不同相机作为不同episodes）
        
        DexYCB数据结构:
        - 10个subjects，每个subject 100个序列
        - 每个序列有8个相机视角
        - 总共1000个序列 × 8个相机 = 8000个episodes
        
        任务定义：每个序列为一个任务，每个相机为一个episode
        
        Returns:
            Dict[task_id, List[episode_info]]  # task_id = {subject}_{seq_id}
        """
        task_episodes = defaultdict(list)
        
        # 遍历所有subject
        for subject_dir in sorted(self.input_path.iterdir()):
            if not subject_dir.is_dir() or not subject_dir.name.startswith('202'):
                continue
            
            subject_id = subject_dir.name
            
            # 遍历序列
            for seq_dir in sorted(subject_dir.iterdir()):
                if not seq_dir.is_dir():
                    continue
                
                # 检查必要文件
                meta_file = seq_dir / "meta.yml"
                pose_file = seq_dir / "pose.npz"
                
                if not meta_file.exists() or not pose_file.exists():
                    continue
                
                # 读取元数据
                with open(meta_file, 'r') as f:
                    meta = yaml.safe_load(f)
                
                # 获取YCB物体ID
                ycb_ids = meta.get('ycb_ids', [])
                ycb_grasp_ind = meta.get('ycb_grasp_ind', 0)
                
                if not ycb_ids or ycb_grasp_ind >= len(ycb_ids):
                    continue
                
                ycb_id = ycb_ids[ycb_grasp_ind]
                
                # 任务ID：每个序列为一个任务
                seq_id = seq_dir.name
                task_id = f"task_{subject_id}_{seq_id}"
                
                # 获取所有相机序列号
                serials = meta.get('serials', [])
                if not serials:
                    continue
                
                # 为每个相机创建一个episode
                for camera_serial in serials:
                    camera_dir = seq_dir / camera_serial
                    
                    if not camera_dir.exists():
                        continue
                    
                    # 构建episode信息
                    episode_id = f"{subject_id}_{seq_id}_{camera_serial}"
                    episode_info = {
                        'episode_id': episode_id,
                        'subject_id': subject_id,
                        'seq_id': seq_id,
                        'camera_serial': camera_serial,
                        'ycb_id': ycb_id,
                        'seq_dir': seq_dir,
                        'camera_dir': camera_dir,
                        'meta_file': meta_file,
                        'pose_file': pose_file,
                        'num_frames': meta.get('num_frames', 0),
                        'mano_side': meta.get('mano_sides', ['right'])[0],
                        'mano_calib': meta.get('mano_calib', [None])[0],
                        'metadata': {
                            'subject': subject_id,
                            'sequence': seq_id,
                            'camera': camera_serial,
                            'ycb_id': ycb_id,
                            'task_id': task_id
                        }
                    }
                    
                    task_episodes[task_id].append(episode_info)
        
        print(f"\n✓ DexYCB数据集任务识别完成:")
        print(f"  - 总任务数（序列数）: {len(task_episodes)}")
        total_episodes = sum(len(eps) for eps in task_episodes.values())
        print(f"  - 总episodes（序列×相机）: {total_episodes}")
        
        # 显示统计信息
        if task_episodes:
            sample_task = list(task_episodes.values())[0]
            print(f"  - 每个任务的相机数: {len(sample_task)}")
        
        # 只显示前5个任务
        for i, (task_id, episodes) in enumerate(sorted(task_episodes.items())):
            if i < 5:
                print(f"    - {task_id}: {len(episodes)} episodes (cameras)")
        if len(task_episodes) > 5:
            print(f"    ... 还有 {len(task_episodes) - 5} 个任务")
        
        return dict(task_episodes)

    def _load_mano_beta(self, mano_calib_id: Optional[str]) -> Optional[np.ndarray]:
        """读取 DexYCB subject 级 mano 标定中的 beta。"""
        if not mano_calib_id:
            return None

        mano_file = self.input_path / "calibration" / f"mano_{mano_calib_id}" / "mano.yml"
        if not mano_file.exists():
            return None

        try:
            with open(mano_file, 'r') as f:
                data = yaml.safe_load(f) or {}
            beta = np.asarray(data.get('betas'), dtype=np.float32).reshape(-1)
        except Exception as e:
            print(f"警告: 读取 DexYCB MANO beta 失败 {mano_file}: {e}")
            return None

        if beta.size != 10:
            return None
        return beta

    def _load_camera_intrinsics(self, camera_serial: str) -> Optional[np.ndarray]:
        """读取 DexYCB 原始 color 相机内参矩阵。"""
        pattern = f"{camera_serial}_*.yml"
        intrinsic_files = sorted((self.input_path / "calibration" / "intrinsics").glob(pattern))
        if not intrinsic_files:
            return None

        intrinsic_file = intrinsic_files[0]
        try:
            with open(intrinsic_file, 'r') as f:
                data = yaml.full_load(f) or {}
        except Exception as e:
            print(f"警告: 读取 DexYCB 相机内参失败 {intrinsic_file}: {e}")
            return None

        color = data.get('color') or {}
        fx = color.get('fx')
        fy = color.get('fy')
        cx = color.get('ppx')
        cy = color.get('ppy')
        if any(v is None for v in (fx, fy, cx, cy)):
            return None

        K = np.array([
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32)
        return K

    def _compute_processed_render_intrinsics(
        self,
        raw_intrinsics: Optional[np.ndarray],
        image_height: int,
        image_width: int,
    ) -> Optional[Dict[str, float]]:
        """计算与 `_resize_images` 一致的 224 图渲染内参。"""
        if raw_intrinsics is None:
            return None

        target = int(self.target_image_size)
        short_side = min(image_height, image_width)
        if short_side <= 0:
            return None

        scale = target / float(short_side)
        new_h = int(round(image_height * scale))
        new_w = int(round(image_width * scale))
        top = (new_h - target) // 2
        left = (new_w - target) // 2

        K = np.asarray(raw_intrinsics, dtype=np.float32).copy()
        K[0, 0] *= scale
        K[1, 1] *= scale
        K[0, 2] = K[0, 2] * scale - left
        K[1, 2] = K[1, 2] * scale - top

        return {
            "fx": float(K[0, 0]),
            "fy": float(K[1, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
            "width": target,
            "height": target,
            "source": "resize_short_side_then_center_crop",
        }
    
    def load_episode_data(self, episode_info: Dict) -> Dict:
        """加载单个episode的原始数据
        
        Args:
            episode_info: identify_tasks返回的episode信息
            
        Returns:
            Dict包含:
            - images: [T, H, W, 3] RGB图像序列
            - camera_intrinsics: 相机内参字典
            - mano_data: MANO参数
            - timestamps: [T] 时间戳
        """
        # 加载图像序列，并从各相机目录下的 labels_*.npz 逐帧读取当前相机坐标系的 MANO 参数
        camera_dir = episode_info['camera_dir']
        num_frames = episode_info['num_frames']
        
        images = []
        pose_m_frames = []  # 逐帧收集当前相机坐标系下的 pose_m [1, 51]
        joint_3d_frames = []  # 逐帧收集当前相机坐标系下的 joint_3d [1, 21, 3]
        has_joint_3d = True
        mano_beta = self._load_mano_beta(episode_info.get('mano_calib'))
        for frame_idx in range(num_frames):
            # 加载图像
            img_file = camera_dir / f"color_{frame_idx:06d}.jpg"
            if not img_file.exists():
                img_file = camera_dir / f"color_{frame_idx:06d}.png"
            
            if img_file.exists():
                img = cv2.imread(str(img_file))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                images.append(img)
            else:
                print(f"警告: 图像文件不存在: {img_file}")
                if images:
                    images.append(images[-1].copy())
                else:
                    images.append(np.zeros((480, 640, 3), dtype=np.uint8))
            
            # 从该相机目录的 labels_*.npz 读取当前相机坐标系下的 MANO 参数
            # pose.npz 仅为主相机坐标系，非主相机使用 pose.npz 会导致视频与动作外参不对应
            label_file = camera_dir / f"labels_{frame_idx:06d}.npz"
            camera_serial = episode_info['camera_serial']
            MAIN_CAMERA_SERIAL = '840412060917'
            if label_file.exists():
                label = np.load(label_file)
                pose_m_frames.append(label['pose_m'])  # [1, 51]
                if 'joint_3d' in label:
                    joint_3d_frames.append(label['joint_3d'])  # [1, 21, 3]
                else:
                    has_joint_3d = False
            else:
                if camera_serial != MAIN_CAMERA_SERIAL:
                    raise FileNotFoundError(
                        f"非主相机 {camera_serial} 必须使用 labels_*.npz（当前相机坐标系），"
                        f"pose.npz 为主相机坐标系，混用会导致渲染与视频不对应。缺失: {label_file}"
                    )
                # 仅主相机可回退到 pose.npz
                if len(pose_m_frames) == 0:
                    pose_data = np.load(episode_info['pose_file'])
                    fallback_pose_m = pose_data['pose_m']  # [T, 1, 51]
                pose_m_frames.append(fallback_pose_m[frame_idx])  # [1, 51]
                has_joint_3d = False
                print(f"警告: {episode_info['episode_id']} 帧{frame_idx} 缺少labels文件，回退到pose.npz（仅主相机）")
        
        images = np.array(images)
        # 拼接为 [T, 1, 51]
        pose_m = np.stack(pose_m_frames, axis=0)  # [T, 1, 51]
        joint_3d = None
        if has_joint_3d and len(joint_3d_frames) == num_frames:
            joint_3d = np.stack(joint_3d_frames, axis=0)  # [T, 1, 21, 3]
        
        # 生成时间戳
        timestamps = np.arange(num_frames) / self.fps

        metadata = dict(episode_info['metadata'])
        if mano_beta is not None:
            metadata['mano_beta'] = {
                episode_info['mano_side']: mano_beta.tolist()
            }
        if len(images) > 0:
            image_height, image_width = images[0].shape[:2]
            raw_intrinsics = self._load_camera_intrinsics(episode_info['camera_serial'])
            render_intrinsics = self._compute_processed_render_intrinsics(
                raw_intrinsics,
                image_height=image_height,
                image_width=image_width,
            )
            if render_intrinsics is not None:
                metadata['render_intrinsics'] = render_intrinsics
        
        return {
            'images': images,
            'mano_data': {
                'pose_m': pose_m,
                'joint_3d': joint_3d,
                'mano_side': episode_info['mano_side'],
                'mano_beta': mano_beta,
            },
            'timestamps': timestamps,
            'metadata': metadata
        }
    
    def convert_to_mano_d162(self, mano_data: Dict) -> np.ndarray:
        """转换MANO参数为MANO-D162格式
        
        DexYCB的pose_m格式: [T, 1, 51]
        - 前3维: global_orient (axis-angle)
        - 中间45维: hand_pose (PCA系数，45维，需要use_pca=True的MANO层)
        - 最后3维: transl (MANO内部平移，用于FK；最终写盘时转换为 absolute wrist)
        
        Args:
            mano_data: MANO数据字典
            
        Returns:
            [T, 324] 的MANO-D162数据（双手格式，左手为零）
        """
        if not SMPLX_AVAILABLE or self.mano_layer_right is None:
            raise RuntimeError("MANO模型未加载，无法进行D162转换")
        
        pose_m = mano_data['pose_m']  # [T, 1, 51]
        joint_3d = mano_data.get('joint_3d')  # [T, 1, 21, 3] or None
        mano_side = mano_data['mano_side']
        mano_beta = mano_data.get('mano_beta')
        
        T = pose_m.shape[0]
        results = []
        
        for t in range(T):
            # 提取MANO参数
            params = pose_m[t, 0]  # [51]
            global_orient = params[:3]       # [3]  前3维是 global_orient
            hand_pose = params[3:48]         # [45] 中间45维是 PCA 系数
            transl = params[48:51]           # [3]  最后3维是 transl
            
            # 转换单帧
            hand_d162 = self._convert_single_frame(
                global_orient,
                hand_pose,
                transl,
                mano_side,
                mano_beta,
                joint_3d_abs=None if joint_3d is None else joint_3d[t, 0],
            )
            
            # 构建双手格式（左手为零）
            if mano_side == 'right':
                left_hand = np.zeros(162, dtype=np.float32)
                right_hand = hand_d162
            else:
                left_hand = hand_d162
                right_hand = np.zeros(162, dtype=np.float32)
            
            bimanual = np.concatenate([left_hand, right_hand])  # [324]
            results.append(bimanual)
        
        return np.array(results)  # [T, 324]
    
    def _convert_single_frame(
        self,
        global_orient: np.ndarray,
        hand_pose: np.ndarray,
        transl: np.ndarray,
        mano_side: str,
        beta: Optional[np.ndarray] = None,
        joint_3d_abs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """转换单帧MANO数据为D162格式
        
        Args:
            global_orient: [3] axis-angle
            hand_pose: [45] PCA系数（DexYCB使用45维PCA，需use_pca=True的MANO层）
            transl: [3] 平移
            mano_side: 'left' 或 'right'
            
        Returns:
            [162] 的MANO-D162向量
            
        关节位置顺序（21个关节 = 63维）：
            Wrist, Thumb(MCP,PIP,DIP,Tip), Index(MCP,PIP,DIP,Tip), 
            Middle(MCP,PIP,DIP,Tip), Ring(MCP,PIP,DIP,Tip), Pinky(MCP,PIP,DIP,Tip)
        """
        # 转换axis-angle到6D rotation
        global_orient_6d = axis_angle_to_6d(global_orient)  # [6]
        
        # hand_pose是45维PCA系数，需要先通过PCA矩阵展开为45维axis-angle，再转6D
        # axis_angle = pca_coeff @ pca_components + hands_mean
        pca_components = self.pca_components_right if mano_side == 'right' else self.pca_components_left
        pca_mean = self.pca_mean_right if mano_side == 'right' else self.pca_mean_left
        if pca_components is not None and pca_mean is not None:
            hand_pose_aa = hand_pose @ pca_components + pca_mean  # [45] axis-angle
        else:
            hand_pose_aa = hand_pose  # fallback
        hand_pose_6d = axis_angle_to_6d(hand_pose_aa.reshape(-1, 3))  # [15, 6]
        hand_pose_6d = hand_pose_6d.reshape(-1)  # [90]
        
        joints = None
        if joint_3d_abs is not None:
            joint_3d_abs = np.asarray(joint_3d_abs, dtype=np.float32)
            if joint_3d_abs.shape == (21, 3):
                joints = joint_3d_abs

        # DexYCB 的 labels_*.npz 已直接提供当前相机坐标系下的 joint_3d。
        # 为避免 DexYCB 原始 MANO 实现与 smplx 在 distal joints 上的系统性偏差，
        # 优先使用 label 中的 21 个 3D 关节；仅在缺失时才回退到 FK。
        if joints is None:
            mano_layer = self.mano_layer_right if mano_side == 'right' else self.mano_layer_left
            with torch.no_grad():
                global_orient_t = torch.tensor(global_orient, dtype=torch.float32).unsqueeze(0)
                hand_pose_t = torch.tensor(hand_pose, dtype=torch.float32).unsqueeze(0)
                transl_t = torch.tensor(transl, dtype=torch.float32).unsqueeze(0)
                beta_t = None
                if beta is not None:
                    beta_t = torch.tensor(beta, dtype=torch.float32).unsqueeze(0)

                output = mano_layer.forward(
                    global_orient=global_orient_t,
                    hand_pose=hand_pose_t,
                    transl=transl_t,
                    betas=beta_t,
                )

                joints = output['joints_21'].squeeze(0).numpy()  # [21, 3]

        joints_rel = joints_to_wrist_relative(joints)
        
        # 构建D162向量
        # θ(90) + r_rot(6) + τ(3) + j(63) = 162
        d162 = np.concatenate([
            hand_pose_6d,      # [90] 手指姿态(6D)
            global_orient_6d,  # [6] 手腕旋转(6D)
            joints[0],         # [3] absolute wrist position
            joints_rel.reshape(-1) # [63] wrist-relative 21个关节3D位置
        ])
        
        return d162.astype(np.float32)  # [162]
    
    
    def convert_dataset(self):
        """转换整个DexYCB数据集（使用基类方法）"""
        super().convert_dataset()


def main():
    """命令行入口"""
    import argparse
    
    parser = argparse.ArgumentParser(description='DexYCB数据集转换器')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='原始DexYCB数据集路径')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出LeRobot格式数据集路径')
    parser.add_argument('--apply_camera_alignment', action='store_true',
                        help='是否应用相机对齐')
    parser.add_argument('--apply_augmentation', action='store_true',
                        help='是否应用数据增强')
    parser.add_argument('--mano_model_path', type=str,
                        default=get_default_mano_model_path(),
                        help='MANO模型路径')
    
    args = parser.parse_args()
    
    converter = DexYCBConverter(
        input_path=args.input_dir,
        output_path=args.output_dir,
        apply_camera_alignment=args.apply_camera_alignment,
        apply_augmentation=args.apply_augmentation,
        mano_model_path=args.mano_model_path
    )
    
    converter.convert_dataset()


if __name__ == '__main__':
    main()
