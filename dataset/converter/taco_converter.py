"""
TACO数据集转换器

TACO原始数据结构:
TACO/
├── Hand_Poses/
│   └── (tool, action, object)/     # triplet目录，例如 (brush, brush, bowl)
│       └── sequence_id/            # 序列ID，例如 20230919_036
│           ├── left_hand.pkl
│           ├── right_hand.pkl
│           ├── left_hand_shape.pkl
│           └── right_hand_shape.pkl
├── Egocentric_RGB_Videos/
│   └── (tool, action, object)/
│       └── sequence_id/
│           └── color.mp4
└── Egocentric_Camera_Parameters/
    └── (tool, action, object)/
        └── sequence_id/
            ├── egocentric_intrinsic.txt
            └── egocentric_frame_extrinsic.npy

任务识别策略:
- 直接使用 triplet 名称 (tool, action, object) 作为任务标识
- task_id格式: task_{tool}_{action}_{object}（去除括号和逗号，用下划线连接）
- 示例: task_brush_brush_bowl, task_cut_knife_bowl
- 同一 triplet 下的所有序列归为同一任务，便于stage2交叉组合学习

MANO-D162格式:
- 单手162维: θ(90) + r_rot(6) + τ(3) + j(63)
  - `[96:99]` 存储 absolute wrist position
- 双手324维: left_hand(162) + right_hand(162)
"""

import json
import os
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
from .mano_utils import MANOWithTips, axis_angle_to_6d, axis_angle_to_rotation_matrix, joints_to_wrist_relative


def taco_triplet_to_task_id(triplet_name: str) -> str:
    """将原始 TACO triplet 目录名规范化为 processed_data task_id。"""
    return "task_" + triplet_name.strip("()").replace(", ", "_").replace(",", "_")


class TACOConverter(BaseDatasetConverter):
    """TACO数据集转换器
    
    将TACO数据集转换为任务级组织的LeRobot格式
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 初始化MANO层（使用新的MANOWithTips包装器，返回21关节点）
        self.mano_layer_left = None
        self.mano_layer_right = None
        if SMPLX_AVAILABLE and os.path.exists(self.mano_model_path):
            try:
                self.mano_layer_left = MANOWithTips(
                    mano_model_path=self.mano_model_path,
                    is_rhand=False,
                    use_pca=False,
                    flat_hand_mean=True
                )
                self.mano_layer_right = MANOWithTips(
                    mano_model_path=self.mano_model_path,
                    is_rhand=True,
                    use_pca=False,
                    flat_hand_mean=True
                )
            except Exception as e:
                print(f"警告: MANO模型加载失败: {e}")

    @staticmethod
    def _load_camera_intrinsics(intrinsic_file: Optional[Path]) -> Optional[np.ndarray]:
        """读取 TACO 原始相机内参矩阵。"""
        if intrinsic_file is None or not intrinsic_file.exists():
            return None
        try:
            K = np.loadtxt(intrinsic_file, dtype=np.float32)
        except Exception as e:
            print(f"警告: 读取相机内参失败 {intrinsic_file}: {e}")
            return None

        K = np.asarray(K, dtype=np.float32)
        if K.shape != (3, 3):
            print(f"警告: 相机内参形状异常 {intrinsic_file}: {K.shape}")
            return None
        return K

    def _compute_processed_render_intrinsics(
        self,
        raw_intrinsics: Optional[np.ndarray],
        image_height: int,
        image_width: int,
    ) -> Optional[Dict[str, float]]:
        """计算与 `_resize_images` 完全一致的 224 图渲染内参。"""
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
    
    def identify_tasks(self) -> Dict[str, List[Dict]]:
        """识别任务并按triplet (tool, action, object) 分组episodes
        
        TACO实际数据结构:
        TACO/
        ├── Hand_Poses/
        │   └── (tool, action, object)/   # triplet目录，如 (brush, brush, bowl)
        │       └── sequence_id/
        │           ├── left_hand.pkl
        │           ├── right_hand.pkl
        │           ├── left_hand_shape.pkl
        │           └── right_hand_shape.pkl
        ├── Egocentric_RGB_Videos/
        │   └── (tool, action, object)/
        │       └── sequence_id/
        │           └── color.mp4
        └── Egocentric_Camera_Parameters/
            └── (tool, action, object)/
                └── sequence_id/
                    ├── egocentric_intrinsic.txt
                    └── egocentric_frame_extrinsic.npy
        
        Returns:
            Dict[task_id, List[episode_info]]
            task_id格式: task_{tool}_{action}_{object}，如 task_brush_brush_bowl
        """
        task_episodes = defaultdict(list)
        
        hand_poses_dir = self.input_path / "Hand_Poses"
        videos_dir = self.input_path / "Egocentric_RGB_Videos"
        camera_params_dir = self.input_path / "Egocentric_Camera_Parameters"
        
        if not hand_poses_dir.exists():
            print(f"警告: Hand_Poses目录不存在: {hand_poses_dir}")
            return dict(task_episodes)
        
        # 遍历所有triplet目录，例如 "(brush, brush, bowl)"
        for triplet_dir in sorted(hand_poses_dir.iterdir()):
            if not triplet_dir.is_dir():
                continue
            
            # triplet目录名，例如 "(brush, brush, bowl)"
            triplet_name = triplet_dir.name
            
            # 将 triplet 名称规范化为 task_id
            # "(brush, brush, bowl)" -> "task_brush_brush_bowl"
            task_id = taco_triplet_to_task_id(triplet_name)
            
            # 遍历该triplet下的所有序列
            for seq_dir in sorted(triplet_dir.iterdir()):
                if not seq_dir.is_dir():
                    continue
                
                seq_id = seq_dir.name
                
                # 检查必要文件
                left_hand_file = seq_dir / "left_hand.pkl"
                right_hand_file = seq_dir / "right_hand.pkl"
                video_file = videos_dir / triplet_name / seq_id / "color.mp4"
                intrinsic_file = camera_params_dir / triplet_name / seq_id / "egocentric_intrinsic.txt"
                extrinsic_file = camera_params_dir / triplet_name / seq_id / "egocentric_frame_extrinsic.npy"
                
                # 至少需要一个手的数据和视频文件
                if not video_file.exists():
                    print(f"警告: {triplet_name}/{seq_id} 缺少视频文件，跳过")
                    continue
                
                if not left_hand_file.exists() and not right_hand_file.exists():
                    print(f"警告: {triplet_name}/{seq_id} 缺少手部姿态文件，跳过")
                    continue
                
                # 构建episode信息
                episode_id = f"{task_id}_{seq_id}"
                episode_info = {
                    'episode_id': episode_id,
                    'triplet_name': triplet_name,
                    'task_id': task_id,
                    'seq_id': seq_id,
                    'left_hand_file': left_hand_file if left_hand_file.exists() else None,
                    'right_hand_file': right_hand_file if right_hand_file.exists() else None,
                    'left_hand_shape_file': seq_dir / "left_hand_shape.pkl" if (seq_dir / "left_hand_shape.pkl").exists() else None,
                    'right_hand_shape_file': seq_dir / "right_hand_shape.pkl" if (seq_dir / "right_hand_shape.pkl").exists() else None,
                    'video_file': video_file,
                    'intrinsic_file': intrinsic_file if intrinsic_file.exists() else None,
                    'extrinsic_file': extrinsic_file if extrinsic_file.exists() else None,
                    'metadata': {
                        'triplet': triplet_name,
                        'sequence': seq_id,
                        'task_id': task_id
                    }
                }
                
                task_episodes[task_id].append(episode_info)
        
        print(f"\n✓ TACO数据集任务识别完成:")
        print(f"  - 总任务数: {len(task_episodes)}")
        total_episodes = sum(len(eps) for eps in task_episodes.values())
        print(f"  - 总episodes: {total_episodes}")
        
        # 只显示前10个任务
        for i, (task_id, episodes) in enumerate(sorted(task_episodes.items())):
            if i < 10:
                print(f"    - {task_id}: {len(episodes)} episodes")
        if len(task_episodes) > 10:
            print(f"    ... 还有 {len(task_episodes) - 10} 个任务")
        
        return dict(task_episodes)
    
    def load_episode_data(self, episode_info: Dict) -> Dict:
        """加载单个episode的原始数据
        
        Args:
            episode_info: identify_tasks返回的episode信息
            
        Returns:
            Dict包含:
            - images: [T, H, W, 3] RGB图像序列
            - camera_intrinsics: 相机内参字典
            - mano_data: MANO标注数据（包含egocentric外参用于坐标系转换）
            - timestamps: [T] 时间戳
        """
        import pickle
        
        # 从视频提取帧
        video_file = episode_info['video_file']
        cap = cv2.VideoCapture(str(video_file))
        
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_file}")
        
        # 读取所有帧
        images = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            images.append(frame)
        cap.release()
        
        if len(images) == 0:
            raise ValueError(f"视频文件为空: {video_file}")
        
        images = np.array(images)
        num_frames = len(images)
        
        # 加载相机外参（World-to-Camera，[N_frame, 4, 4]，直接使用）
        # TACO的MANO参数是世界坐标系，需要外参转换到相机坐标系
        egocentric_extrinsics = None
        raw_intrinsics = self._load_camera_intrinsics(episode_info.get('intrinsic_file'))
        if episode_info['extrinsic_file'] is not None and episode_info['extrinsic_file'].exists():
            try:
                egocentric_extrinsics = np.load(episode_info['extrinsic_file'])  # [N_frame, 4, 4]
            except Exception as e:
                print(f"警告: {episode_info['episode_id']} 读取相机外参失败: {e}")
        
        # 加载MANO数据
        mano_data: Dict = {}
        
        # 加载左手数据
        if episode_info['left_hand_file'] is not None:
            with open(episode_info['left_hand_file'], 'rb') as f:
                left_hand_dict = pickle.load(f)
            mano_data['left_hand'] = left_hand_dict
            
            # 加载左手shape参数（如果存在）
            if episode_info['left_hand_shape_file'] is not None:
                with open(episode_info['left_hand_shape_file'], 'rb') as f:
                    mano_data['left_hand_shape'] = pickle.load(f)
        
        # 加载右手数据
        if episode_info['right_hand_file'] is not None:
            with open(episode_info['right_hand_file'], 'rb') as f:
                right_hand_dict = pickle.load(f)
            mano_data['right_hand'] = right_hand_dict
            
            # 加载右手shape参数（如果存在）
            if episode_info['right_hand_shape_file'] is not None:
                with open(episode_info['right_hand_shape_file'], 'rb') as f:
                    mano_data['right_hand_shape'] = pickle.load(f)
        
        # 传入外参，供convert_to_mano_d162使用
        mano_data['egocentric_extrinsics'] = egocentric_extrinsics  # [N_frame, 4, 4] or None
        
        # 生成时间戳
        timestamps = np.arange(num_frames) / self.fps
        
        metadata = dict(episode_info['metadata'])
        left_betas = self._extract_betas(mano_data, 'left')
        right_betas = self._extract_betas(mano_data, 'right')
        mano_beta = {}
        if left_betas is not None:
            mano_beta['left'] = left_betas.tolist()
        if right_betas is not None:
            mano_beta['right'] = right_betas.tolist()
        if mano_beta:
            metadata['mano_beta'] = mano_beta
        metadata['has_left_hand'] = 'left_hand' in mano_data
        metadata['has_right_hand'] = 'right_hand' in mano_data
        render_intrinsics = self._compute_processed_render_intrinsics(
            raw_intrinsics,
            image_height=int(images.shape[1]),
            image_width=int(images.shape[2]),
        )
        if render_intrinsics is not None:
            metadata['render_intrinsics'] = render_intrinsics

        return {
            'images': images,
            'mano_data': mano_data,
            'timestamps': timestamps,
            'metadata': metadata
        }
    
    def convert_to_mano_d162(self, mano_data: Dict) -> np.ndarray:
        """转换MANO标注为MANO-D162格式
        
        TACO的MANO数据格式:
        - left_hand/right_hand: Dict[frame_id, {'hand_pose': [48], 'hand_trans': [3]}]
        - hand_pose[48]: 前3维=global_orient(axis-angle), 后45维=hand_pose(15关节×3 axis-angle)
        - hand_trans[3]: 世界坐标系下的手腕绝对位置（单位m，非MANO transl）
        - egocentric_extrinsics[N,4,4]: World-to-Camera 变换矩阵（逐帧，直接使用）
        
        注意：TACO的MANO参数在世界坐标系下，必须用外参转换到相机坐标系。
        
        Args:
            mano_data: MANO标注数据，包含 'left_hand'/'right_hand' 和 'egocentric_extrinsics'
            
        Returns:
            [T, 324] 的MANO-D162数据（双手格式）
        """
        if not SMPLX_AVAILABLE or self.mano_layer_left is None:
            raise RuntimeError("MANO模型未加载，无法进行D162转换")
        
        # 确定帧数
        num_frames = 0
        if 'left_hand' in mano_data:
            num_frames = len(mano_data['left_hand'])
        elif 'right_hand' in mano_data:
            num_frames = len(mano_data['right_hand'])
        else:
            raise ValueError("MANO数据中没有找到左手或右手数据")
        
        egocentric_extrinsics = mano_data.get('egocentric_extrinsics', None)  # [N_frame, 4, 4] or None
        
        # 提取hand shape (betas) — 同一序列内恒定，与官方hand_pose_loader一致
        left_betas = self._extract_betas(mano_data, 'left')
        right_betas = self._extract_betas(mano_data, 'right')
        
        results = []
        
        # 按帧处理
        for frame_idx in range(1, num_frames + 1):
            frame_id = f"{frame_idx:05d}"  # TACO使用 '00001', '00002' 格式
            
            # 获取当前帧的外参（frame_idx从1开始，extrinsics从0开始）
            extrinsic = None
            if egocentric_extrinsics is not None:
                ext_idx = frame_idx - 1
                if ext_idx < len(egocentric_extrinsics):
                    extrinsic = egocentric_extrinsics[ext_idx]  # [4, 4]
            
            # 处理左手
            left_d162 = np.zeros(162, dtype=np.float32)
            if 'left_hand' in mano_data and frame_id in mano_data['left_hand']:
                left_frame = mano_data['left_hand'][frame_id]
                left_d162 = self._convert_single_hand_taco(left_frame, 'left', extrinsic, left_betas)
            
            # 处理右手
            right_d162 = np.zeros(162, dtype=np.float32)
            if 'right_hand' in mano_data and frame_id in mano_data['right_hand']:
                right_frame = mano_data['right_hand'][frame_id]
                right_d162 = self._convert_single_hand_taco(right_frame, 'right', extrinsic, right_betas)
            
            # 合并双手
            combined = np.concatenate([left_d162, right_d162])  # [324]
            results.append(combined)
        
        return np.array(results)  # [T, 324]
    
    def _convert_single_hand_taco(
        self,
        hand_frame: Dict,
        hand: str,
        extrinsic: Optional[np.ndarray] = None,
        betas: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """转换TACO单帧单手数据为D162格式
        
        TACO的MANO参数在世界坐标系下，使用egocentric外参转换到相机坐标系。
        
        关键说明：
        - TACO官方ManoLayer使用 flat_hand_mean=True（默认值），hand_mean=0
        - 因此存储的 hand_pose[3:48] 就是绝对旋转（axis-angle），不含 mean 偏移
        - 本converter同样使用 flat_hand_mean=True，smplx内部 hand_mean=0，不做额外叠加
        
        Args:
            hand_frame: {'hand_pose': Tensor[48], 'hand_trans': Tensor[3]}
            hand: 'left' 或 'right'
            extrinsic: [4,4] World-to-Camera 变换矩阵（可选，None时跳过坐标系转换）
            betas: [10] hand shape参数（可选，来自hand_shape.pkl）
            
        Returns:
            [162] 的MANO-D162向量
            
        D162格式：θ(90) + r_rot(6) + p_wrist(3) + j(63) = 162
        其中 `[96:99]` 存储 absolute wrist position
        """
        # 提取数据（可能是torch.Tensor）
        hand_pose = hand_frame['hand_pose']
        hand_trans = hand_frame['hand_trans']
        
        # 转换为numpy
        if torch.is_tensor(hand_pose):
            hand_pose = hand_pose.cpu().numpy()
        if torch.is_tensor(hand_trans):
            hand_trans = hand_trans.cpu().numpy()
        
        hand_pose = hand_pose.astype(np.float32)
        hand_trans = hand_trans.astype(np.float32)
        
        # TACO的hand_pose[48] = global_orient[3] + hand_pose[45]
        # 前3维是 global_orient（世界坐标系），后45维是 hand_pose（绝对旋转axis-angle）
        global_orient_world = hand_pose[:3].copy()   # [3] 世界坐标系下的手腕全局旋转
        hand_pose_joints = hand_pose[3:48].copy()    # [45] 手指关节绝对旋转（与官方flat_hand_mean=True一致）
        
        # 使用MANOWithTips计算21个关节
        # ★ 关键：TACO的hand_trans是绝对 wrist 位置，不是 MANO canonical transl ★
        # 因此若存在 world->camera 外参，不能先在世界系反推出 transl_mano 再做刚体变换。
        # 正确流程应为：
        #   1. 用当前坐标系下的 global_orient 跑一次 MANO(transl=None)
        #   2. 取 wrist_offset = joints_no_trans[0]
        #   3. transl_mano = wrist_abs - wrist_offset
        #   4. joints_abs = joints_no_trans - wrist_offset + wrist_abs
        #
        # 否则会出现“stored joints 与 MANO 重建只差一个常量平移”的现象：
        #   R @ transl_world + t != transl_cam
        # 因为 wrist_offset 会随 global_orient 变化，必须在目标坐标系重新反推 transl。
        mano_layer = self.mano_layer_left if hand == 'left' else self.mano_layer_right
        assert mano_layer is not None
        
        betas_t = None
        if betas is not None:
            betas_t = torch.tensor(betas, dtype=torch.float32).unsqueeze(0)
        
        with torch.no_grad():
            global_orient_t = torch.tensor(global_orient_world, dtype=torch.float32).unsqueeze(0)
            hand_pose_t = torch.tensor(hand_pose_joints, dtype=torch.float32).unsqueeze(0)
            
            # FK 不传 transl，得到当前坐标系下的 joints_no_trans
            output = mano_layer.forward(
                global_orient=global_orient_t,
                hand_pose=hand_pose_t,
                betas=betas_t
            )
            joints_no_trans_world = output['joints_21'].squeeze(0).numpy()  # [21, 3]

        if extrinsic is not None:
            # World-to-Camera，直接使用
            R_w2c = extrinsic[:3, :3].astype(np.float32)
            t_w2c = extrinsic[:3, 3].astype(np.float32)

            # 全局旋转：世界姿态 -> 相机姿态
            R_global_world = axis_angle_to_rotation_matrix(global_orient_world)
            R_global_out = R_w2c @ R_global_world
            global_orient_out = self._rotation_matrix_to_axis_angle(R_global_out)

            # 先把“绝对 wrist 位置”变换到相机坐标系
            hand_trans_cam = (R_w2c @ hand_trans) + t_w2c

            # 再在相机坐标系重新反推 canonical MANO transl
            with torch.no_grad():
                global_orient_out_t = torch.tensor(global_orient_out, dtype=torch.float32).unsqueeze(0)
                hand_pose_t = torch.tensor(hand_pose_joints, dtype=torch.float32).unsqueeze(0)
                output_cam = mano_layer.forward(
                    global_orient=global_orient_out_t,
                    hand_pose=hand_pose_t,
                    betas=betas_t
                )
                joints_no_trans_cam = output_cam['joints_21'].squeeze(0).numpy()  # [21, 3]

            wrist_offset_cam = joints_no_trans_cam[0].copy()
            joints_out = joints_no_trans_cam - wrist_offset_cam + hand_trans_cam
        else:
            wrist_offset_world = joints_no_trans_world[0].copy()
            joints_out = joints_no_trans_world - wrist_offset_world + hand_trans
            global_orient_out = global_orient_world
        
        # 转换到6D rotation表示
        # TACO存储的hand_pose_joints已经是绝对旋转（flat_hand_mean=True, hand_mean=0）
        # 直接转换为6D即可，无需再加hand_mean
        global_orient_6d = axis_angle_to_6d(global_orient_out)  # [6]
        hand_pose_6d = axis_angle_to_6d(hand_pose_joints.reshape(-1, 3))  # [15, 6]
        hand_pose_6d = hand_pose_6d.reshape(-1)  # [90]
        
        # 构建D162向量
        # θ(90) + r_rot(6) + τ(3) + j(63) = 162
        joints_rel = joints_to_wrist_relative(joints_out)
        d162 = np.concatenate([
            hand_pose_6d,           # [90] 手指姿态(6D, 绝对旋转)
            global_orient_6d,       # [6] 手腕旋转(6D，相机坐标系)
            joints_out[0],          # [3] absolute wrist position（相机坐标系）
            joints_rel.reshape(-1)  # [63] wrist-relative 21个关节3D位置
        ])
        
        return d162.astype(np.float32)  # [162]
    
    def _extract_betas(self, mano_data: Dict, hand: str) -> Optional[np.ndarray]:
        """从mano_data中提取hand shape (betas)参数
        
        Args:
            mano_data: 包含hand_shape信息的字典
            hand: 'left' 或 'right'
            
        Returns:
            betas: [10] numpy数组，或None
        """
        key = f'{hand}_hand_shape'
        if key not in mano_data:
            return None
        
        hand_shape_data = mano_data[key]
        betas = None
        
        if isinstance(hand_shape_data, dict) and 'hand_shape' in hand_shape_data:
            betas = hand_shape_data['hand_shape']
        else:
            betas = hand_shape_data
        
        if betas is None:
            return None
        
        # 转换为numpy
        if torch.is_tensor(betas):
            betas = betas.detach().cpu().numpy()
        
        betas = np.array(betas, dtype=np.float32).reshape(10)
        return betas
    
    def _rotation_matrix_to_axis_angle(self, R: np.ndarray) -> np.ndarray:
        """将旋转矩阵转换为axis-angle表示
        
        Args:
            R: [3, 3] 旋转矩阵
            
        Returns:
            axis_angle: [3] axis-angle向量
        """
        import cv2
        rvec, _ = cv2.Rodrigues(R)
        return rvec.reshape(3).astype(np.float32)
    
    
    def convert_dataset(self):
        """转换整个TACO数据集（使用基类方法）"""
        # 直接调用基类的convert_dataset方法
        super().convert_dataset()


def main():
    """命令行入口"""
    import argparse
    
    parser = argparse.ArgumentParser(description='TACO数据集转换器')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='原始TACO数据集路径')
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
    
    converter = TACOConverter(
        input_path=args.input_dir,
        output_path=args.output_dir,
        apply_camera_alignment=args.apply_camera_alignment,
        apply_augmentation=args.apply_augmentation,
        mano_model_path=args.mano_model_path
    )
    
    converter.convert_dataset()


if __name__ == '__main__':
    main()
