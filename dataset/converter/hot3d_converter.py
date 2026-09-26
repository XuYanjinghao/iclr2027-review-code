"""
HOT3D_Aria数据集转换器

HOT3D_Aria原始数据结构:
HOT3D_Aria/
├── train_aria/
│   ├── clip-001849/               # clip目录
│   │   ├── 000000.image_1201-1.jpg  # RGB图像（相机1201-1）
│   │   ├── 000000.image_214-1.jpg   # RGB图像（相机214-1）
│   │   ├── 000000.hands.json        # 手部姿态（MANO）
│   │   ├── 000000.cameras.json      # 相机参数
│   │   ├── 000000.info.json         # 元信息
│   │   ├── 000000.objects.json      # 物体姿态
│   │   └── ...
│   ├── clip-001850/
│   └── ...
└── test_aria/
    └── ...

任务识别策略:
- 使用 clip ID 作为任务标识（HOT3D没有明确的任务标签）
- 或者根据info.json中的sequence_id分组
- task_id格式: task_clip_{clip_id}
- 示例: task_clip_001849

MANO数据格式:
- hands.json包含left和right
- 每只手包含:
  - mano_pose.thetas: [15] PCA手指关节系数（use_pca=True）
  - mano_pose.wrist_xform: [6] = [global_orient_axis_angle(3) | wrist_anchor_world(3)]
    注意：前3维的 axis-angle 旋转可直接用于 MANO global_orient。
    但后3维的平移与最终 214-1 图像中的可见 wrist 存在系统性偏差。
  - umetrack_pose.T_world_from_wrist.translation_xyz
    该平移与原始 214-1 标注框的对齐更一致，因此转换到 D162 时优先用它作为绝对 wrist 位置，
    再结合 MANO wrist offset 反推出 canonical MANO transl
  - cameras.json 中的 T_world_from_camera 提供相机外参
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
from collections import defaultdict

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from tqdm import tqdm

try:
    import smplx
    SMPLX_AVAILABLE = True
except ImportError:
    SMPLX_AVAILABLE = False
    print("警告: smplx未安装，无法进行MANO FK计算")

from .base_converter import BaseDatasetConverter, get_default_mano_model_path
from .mano_utils import MANOWithTips, axis_angle_to_6d, joints_to_wrist_relative


class HOT3DConverter(BaseDatasetConverter):
    """HOT3D_Aria数据集转换器
    
    将HOT3D_Aria数据集转换为任务级组织的LeRobot格式
    """
    HOT3D_TARGET_FX = 97.0
    HOT3D_TARGET_FY = 97.0
    HOT3D_TARGET_CX = 112.0
    HOT3D_TARGET_CY = 112.0
    
    def __init__(self, *args, use_train_split: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_train_split = use_train_split
        self._undistort_map_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

        # 初始化MANO层（use_pca=True，HOT3D的thetas是15维PCA系数）
        self.mano_layer_left = None
        self.mano_layer_right = None
        if SMPLX_AVAILABLE and Path(self.mano_model_path).exists():
            try:
                self.mano_layer_left = MANOWithTips(
                    mano_model_path=str(self.mano_model_path),
                    is_rhand=False,
                    use_pca=True,
                    num_pca_comps=15,
                    flat_hand_mean=False
                )
                self.mano_layer_right = MANOWithTips(
                    mano_model_path=str(self.mano_model_path),
                    is_rhand=True,
                    use_pca=True,
                    num_pca_comps=15,
                    flat_hand_mean=False
                )
            except Exception as e:
                print(f"警告: MANO模型加载失败: {e}")

    def get_worker_init_kwargs(self) -> Dict:
        kwargs = super().get_worker_init_kwargs()
        kwargs["use_train_split"] = self.use_train_split
        return kwargs

    def identify_tasks(self) -> Dict[str, List[Dict]]:
        """识别任务并按clip分类，每个clip独立为一个任务
        
        修改策略:
        1. 按clip分类，每个clip作为一个任务（不再按sequence_id合并）
        2. 每个clip只有一个视频，episode_info中clips列表仅含该clip
        3. 每个任务只保留一个episode；如需自己和自己交叉训练，由后续训练脚本的
           allow_self_combination 负责生成 X×X 组合，不再在转换阶段复制样本
        
        task_id 格式: task_clip_{clip_id}
        示例: task_clip_001849
        
        Returns:
            Dict[task_id, List[episode_info]]
        """
        split_dir = self.input_path / ("train_aria" if self.use_train_split else "test_aria")
        if not split_dir.exists():
            print(f"错误: 未找到{split_dir}")
            return {}
        
        task_episodes: Dict[str, List[Dict]] = defaultdict(list)
        
        for clip_dir in sorted(split_dir.iterdir()):
            if not clip_dir.is_dir() or not clip_dir.name.startswith('clip-'):
                continue
            
            clip_id = clip_dir.name.replace('clip-', '')
            
            info_files = sorted(clip_dir.glob("*.info.json"))
            if not info_files:
                continue
            
            with open(info_files[0], 'r') as f:
                info = json.load(f)
            
            participant_id = info.get('participant_id', 'unknown')
            
            hands_files = sorted(clip_dir.glob("*.hands.json"))
            if not hands_files:
                continue
            
            image_files = sorted(clip_dir.glob("*.image_214-1.jpg"))
            if not image_files:
                image_files = sorted(clip_dir.glob("*.image_214-*.jpg"))
            if not image_files:
                image_files = sorted(clip_dir.glob("*.image_*.jpg"))
            
            if not image_files:
                continue
            
            clip_info = {
                'clip_id': clip_id,
                'clip_dir': clip_dir,
                'hands_files': hands_files,
                'image_files': image_files,
                'participant_id': participant_id,
            }
            
            task_id = f"task_clip_{clip_id}"
            episode_info = {
                'episode_id': f"{task_id}_ep0",
                'clip_id': clip_id,
                'participant_id': participant_id,
                'clips': [clip_info],
                'num_clips': 1,
                'metadata': {
                    'clip': clip_id,
                    'participant': participant_id,
                    'task_id': task_id,
                    'num_clips': 1,
                }
            }
            
            task_episodes[task_id].append(episode_info)
        
        print(f"\n✓ HOT3D_Aria数据集任务识别完成（按clip分类）:")
        print(f"  - 总任务数: {len(task_episodes)}")
        total_episodes = sum(len(eps) for eps in task_episodes.values())
        print(f"  - 总episodes: {total_episodes}")
        for task_id, episodes in sorted(task_episodes.items())[:10]:
            print(f"    - {task_id}: {len(episodes)} episodes")
        if len(task_episodes) > 10:
            print(f"    ... 还有 {len(task_episodes) - 10} 个任务")
        
        return dict(task_episodes)
    
    def load_episode_data(self, episode_info: Dict) -> Dict:
        """加载episode的原始数据
        
        - 按clip加载（每个episode对应一个clip）
        - 使用彩色图像（214相机）
        
        Args:
            episode_info: identify_tasks返回的episode信息（可能包含多个clips）
            
        Returns:
            Dict包含:
            - images: [T, H, W, 3] RGB图像序列
            - camera_intrinsics: 相机内参字典
            - mano_data: MANO参数
            - timestamps: [T] 时间戳
        """
        all_images = []
        all_mano_frames = []
        # 获取clips列表（新的episode_info包含'clips'字段）
        clips = episode_info.get('clips', [episode_info])
        
        for clip in clips:
            clip_dir = clip['clip_dir']
            clip_camera_intrinsics: Optional[Dict[str, float]] = None

            # 1. 加载该clip的MANO数据，同时加载对应帧的相机外参和相机内参
            hands_files = sorted(clip_dir.glob("*.hands.json"))
            for hands_file in hands_files:
                # 加载对应帧的相机外参（同名前缀的 cameras.json）
                frame_prefix = hands_file.name.replace('.hands.json', '')
                cam_file = clip_dir / f"{frame_prefix}.cameras.json"
                R_cfw: Optional[np.ndarray] = None
                t_cfw: Optional[np.ndarray] = None
                if cam_file.exists():
                    with open(cam_file, 'r') as f:
                        cam_data = json.load(f)
                    R_cfw, t_cfw = self._parse_T_camera_from_world(cam_data)
                    if clip_camera_intrinsics is None:
                        clip_camera_intrinsics = self._parse_214_camera_intrinsics(cam_data)
                
                with open(hands_file, 'r') as f:
                    hands_data = json.load(f)
                    all_mano_frames.append({
                        'left': hands_data.get('left', {}),
                        'right': hands_data.get('right', {}),
                        'R_cfw': R_cfw,
                        't_cfw': t_cfw,
                    })

            # 2. 加载该clip的图像（使用彩色相机214-1），并 undistort 到 224×224 的虚拟 pinhole
            image_files = sorted(clip_dir.glob("*.image_214-1.jpg"))
            if not image_files:
                image_files = sorted(clip_dir.glob("*.image_214-*.jpg"))
            if not image_files:
                image_files = sorted(clip_dir.glob("*.image_*.jpg"))

            if clip_camera_intrinsics is None and image_files:
                frame_prefix = image_files[0].name.split(".image_")[0]
                cam_file = clip_dir / f"{frame_prefix}.cameras.json"
                if cam_file.exists():
                    with open(cam_file, 'r') as f:
                        cam_data = json.load(f)
                    clip_camera_intrinsics = self._parse_214_camera_intrinsics(cam_data)

            for img_file in image_files:
                img = cv2.imread(str(img_file))
                if img is not None:
                    img = self._undistort_214_to_virtual_pinhole(
                        img,
                        clip_camera_intrinsics,
                        self.target_image_size,
                    )
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    all_images.append(img)
        
        if not all_images:
            raise RuntimeError(f"未找到任何图像: {episode_info.get('clip_id', 'unknown')}")
        
        images = np.array(all_images)
        
        # 对齐帧数
        num_frames = min(len(images), len(all_mano_frames))
        images = images[:num_frames]
        mano_frames = all_mano_frames[:num_frames]
        
        # 3. 生成时间戳
        timestamps = np.arange(num_frames) / self.fps
        
        return {
            'images': images,
            'camera_intrinsics': {
                'fx': self.HOT3D_TARGET_FX,
                'fy': self.HOT3D_TARGET_FY,
                'cx': self.HOT3D_TARGET_CX,
                'cy': self.HOT3D_TARGET_CY,
            },
            'mano_data': {'frames': mano_frames},
            'timestamps': timestamps,
            'metadata': episode_info['metadata']
        }
    
    def convert_to_mano_d162(self, mano_data: Dict) -> np.ndarray:
        """转换MANO参数为MANO-D162格式
        
        HOT3D格式:
        - mano_pose.thetas: [15] 手指关节角度
        - mano_pose.wrist_xform: [6] 手腕变换
        - umetrack_pose: UmeTrack格式的姿态
        
        Args:
            mano_data: MANO数据字典
            
        Returns:
            [T, 324] 的MANO-D162数据（双手）
        """
        if not SMPLX_AVAILABLE or self.mano_layer_left is None:
            raise RuntimeError("MANO模型未加载，无法进行D162转换")
        
        frames = mano_data['frames']
        results = []
        
        for frame_data in frames:
            R_cfw = frame_data.get('R_cfw')
            t_cfw = frame_data.get('t_cfw')
            # 处理左手
            if frame_data['left'] and 'mano_pose' in frame_data['left']:
                left_d162 = self._convert_single_hand(
                    frame_data['left']['mano_pose'],
                    frame_data['left'].get('umetrack_pose'),
                    'left',
                    R_cfw=R_cfw,
                    t_cfw=t_cfw,
                )
            else:
                left_d162 = np.zeros(162, dtype=np.float32)
            
            # 处理右手
            if frame_data['right'] and 'mano_pose' in frame_data['right']:
                right_d162 = self._convert_single_hand(
                    frame_data['right']['mano_pose'],
                    frame_data['right'].get('umetrack_pose'),
                    'right',
                    R_cfw=R_cfw,
                    t_cfw=t_cfw,
                )
            else:
                right_d162 = np.zeros(162, dtype=np.float32)
            
            # 合并双手
            bimanual = np.concatenate([left_d162, right_d162])  # [324]
            results.append(bimanual)
        
        return np.array(results)  # [T, 324]
    
    @staticmethod
    def _parse_T_camera_from_world(
        cam_data: Dict,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """从 cameras.json 解析 T_camera_from_world（R, t）。

        cameras.json 存储的是 T_world_from_camera（相机到世界的变换）。
        这里取其逆，得到世界到相机的变换。

        Returns:
            R_cfw: [3, 3] 旋转矩阵（world -> camera）
            t_cfw: [3]    平移向量（world -> camera）
        """
        cam_entry = cam_data.get('214-1', {})
        T_wfc = cam_entry.get('T_world_from_camera', {})
        q = T_wfc.get('quaternion_wxyz')
        t = T_wfc.get('translation_xyz')
        if q is None or t is None:
            return None, None
        w, x, y, z = q
        R_wfc = np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
            [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
            [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
        ], dtype=np.float64)
        t_wfc = np.array(t, dtype=np.float64)
        R_cfw = R_wfc.T
        t_cfw = -R_wfc.T @ t_wfc
        return R_cfw, t_cfw

    def _convert_single_hand(
        self,
        mano_pose: Dict,
        umetrack_pose: Optional[Dict],
        hand_side: str,
        R_cfw: Optional[np.ndarray] = None,
        t_cfw: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """转换单手MANO数据为D162格式

        HOT3D wrist pose 来源：
          - mano_pose.wrist_xform[:3]：MANO wrist 的 axis-angle 全局旋转
          - umetrack_pose.T_world_from_wrist.translation_xyz：与 214-1 可见手更一致的绝对 wrist 位置
        thetas：15维 PCA 系数（use_pca=True）

        Args:
            mano_pose: MANO姿态字典
            umetrack_pose: UmeTrack 姿态字典，可选
            hand_side: 'left' 或 'right'
            R_cfw: [3,3] 世界->相机旋转矩阵（可选，无则不做坐标变换）
            t_cfw: [3]   世界->相机平移向量（可选）

        Returns:
            [162] 的MANO-D162向量
        """
        # 提取参数
        thetas = np.array(mano_pose.get('thetas', []), dtype=np.float32)   # [15] PCA系数
        wrist_xform = np.array(mano_pose.get('wrist_xform', []), dtype=np.float64)  # [6]

        # wrist_xform = [global_orient_aa(3) | wrist_anchor_world(3)]
        if len(wrist_xform) >= 6:
            global_orient_world = wrist_xform[:3]   # axis-angle，世界坐标系
            wrist_anchor_world  = wrist_xform[3:]   # HOT3D 提供的 wrist anchor，世界坐标系
        else:
            global_orient_world = np.zeros(3, dtype=np.float64)
            wrist_anchor_world  = np.zeros(3, dtype=np.float64)

        wrist_abs_world = wrist_anchor_world
        if umetrack_pose:
            T_world_from_wrist = umetrack_pose.get('T_world_from_wrist', {})
            umetrack_translation = T_world_from_wrist.get('translation_xyz')
            if umetrack_translation is not None and len(umetrack_translation) >= 3:
                wrist_abs_world = np.array(umetrack_translation[:3], dtype=np.float64)

        # 将世界坐标系下的手腕位姿转换到相机坐标系
        if R_cfw is not None and t_cfw is not None:
            # 先将选定的绝对 wrist 位置变到相机系，之后再通过 MANO 的 wrist offset 反推 transl_mano。
            wrist_abs_cam = R_cfw @ wrist_abs_world + t_cfw
            # 旋转：R_cam = R_cfw @ R_world
            R_world = Rotation.from_rotvec(global_orient_world).as_matrix()
            R_cam   = R_cfw @ R_world
            global_orient_cam = Rotation.from_matrix(R_cam).as_rotvec()
        else:
            wrist_abs_cam     = wrist_abs_world
            global_orient_cam = global_orient_world

        wrist_abs     = wrist_abs_cam.astype(np.float32)
        global_orient = global_orient_cam.astype(np.float32)

        # thetas 是 15 维 PCA 系数，直接传给 use_pca=True 的 MANO 层
        if len(thetas) != 15:
            thetas = np.zeros(15, dtype=np.float32)

        # 使用 MANOWithTips（use_pca=True）计算21个关节位置
        mano_layer = self.mano_layer_left if hand_side == 'left' else self.mano_layer_right
        if mano_layer is None:
            raise RuntimeError("MANO模型未加载")

        with torch.no_grad():
            global_orient_t = torch.tensor(global_orient, dtype=torch.float32).unsqueeze(0)
            thetas_t        = torch.tensor(thetas,        dtype=torch.float32).unsqueeze(0)
            zero_transl_t   = torch.zeros(1, 3, dtype=torch.float32)

            output = mano_layer.forward(
                global_orient=global_orient_t,
                hand_pose=thetas_t,   # [1, 15] PCA系数
                transl=zero_transl_t
            )

            joints_no_trans = output['joints_21'].squeeze(0).numpy()  # [21, 3] 相机坐标系下的 MANO 局部关节
            wrist_offset = joints_no_trans[0].copy()                  # [3] 当前 global_orient 下的 wrist 偏移
            transl = wrist_abs - wrist_offset                         # [3] 内部恢复的 MANO transl（仅用于 FK）
            joints = joints_no_trans + transl                         # [21, 3] 绝对关节位置
            joints_rel = joints_to_wrist_relative(joints)

            # 从 PCA 展开后的 hand_pose 中提取 45 维 axis-angle（用于 D162 的旋转部分）
            # smplx 内部：hand_pose_aa = hand_pose_pca @ hand_components + hand_mean
            hand_components = mano_layer.mano.hand_components  # [15, 45]
            hand_mean       = mano_layer.mano.hand_mean         # [45]
            hand_pose_aa    = (thetas_t @ hand_components + hand_mean).squeeze(0).numpy()  # [45]

        # 转换 axis-angle 到 6D rotation
        global_orient_6d = axis_angle_to_6d(global_orient)          # [6]
        hand_pose_6d     = axis_angle_to_6d(hand_pose_aa.reshape(-1, 3))  # [15, 6]
        hand_pose_6d     = hand_pose_6d.reshape(-1)                  # [90]

        # 构建 D162 向量
        d162 = np.concatenate([
            hand_pose_6d,       # [90]
            global_orient_6d,   # [6]
            wrist_abs,          # [3] absolute wrist position
            joints_rel.reshape(-1)  # [63] wrist-relative joints
        ])

        return d162.astype(np.float32)
    
    
    @staticmethod
    def _crop_and_resize_fisheye(img: np.ndarray, target_size: int) -> np.ndarray:
        """对鱼眼图像先裁剪内切正方形去除黑边，再短边对齐+中心裁剪。

        Aria 214-1 相机为 FISHEYE624 模型，有效图像内容集中在中心圆形区域，
        四角为黑色无效区域。先以中心取内切正方形 crop 去除黑边，
        再应用短边对齐（最短边=target_size）+ 中心裁剪 target×target。
        """
        h, w = img.shape[:2]
        side = min(h, w)
        cy, cx = h // 2, w // 2
        half = side // 2
        cropped = img[cy - half : cy + half, cx - half : cx + half]
        ih, iw = cropped.shape[:2]
        short_side = min(ih, iw)
        scale = target_size / short_side
        new_h = int(round(ih * scale))
        new_w = int(round(iw * scale))
        resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
        nh, nw = resized.shape[:2]
        top = (nh - target_size) // 2
        left = (nw - target_size) // 2
        return resized[top : top + target_size, left : left + target_size]

    @staticmethod
    def _parse_214_camera_intrinsics(cam_data: Dict) -> Optional[Dict[str, float]]:
        """从 HOT3D cameras.json 中解析 214-1 的 FISHEYE624 内参。"""
        calib = cam_data.get('214-1', {}).get('calibration', {})
        params = calib.get('projection_params')
        if params is None or len(params) < 15:
            return None
        return {
            'model': 'FISHEYE624',
            'width': float(calib.get('image_width', 1408)),
            'height': float(calib.get('image_height', 1408)),
            'f': float(params[0]),
            'cx': float(params[1]),
            'cy': float(params[2]),
            'radial': np.asarray(params[3:9], dtype=np.float64),
            'p0': float(params[9]),
            'p1': float(params[10]),
            's0': float(params[11]),
            's1': float(params[12]),
            's2': float(params[13]),
            's3': float(params[14]),
        }

    @staticmethod
    def _project_fisheye624(points_cam: np.ndarray, intrinsics: Dict[str, float]) -> np.ndarray:
        """将相机坐标系下 3D 点投影到 HOT3D 214-1 的 FISHEYE624 像素坐标。"""
        pts = np.asarray(points_cam, dtype=np.float64)
        x = pts[:, 0]
        y = pts[:, 1]
        z = pts[:, 2]

        rho = np.sqrt(x * x + y * y)
        theta = np.arctan2(rho, z)
        phi = np.arctan2(y, x)

        r_theta = theta.copy()
        theta_sq = theta * theta
        theta_pow = theta * theta_sq  # theta^3
        for coeff in intrinsics['radial']:
            r_theta += coeff * theta_pow
            theta_pow *= theta_sq

        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)
        u_r = r_theta * cos_phi
        v_r = r_theta * sin_phi

        r2 = u_r * u_r + v_r * v_r
        r4 = r2 * r2
        p0 = intrinsics['p0']
        p1 = intrinsics['p1']
        tx = p0 * (2.0 * u_r * u_r + r2) + 2.0 * p1 * u_r * v_r
        ty = p1 * (2.0 * v_r * v_r + r2) + 2.0 * p0 * u_r * v_r
        tpx = intrinsics['s0'] * r2 + intrinsics['s1'] * r4
        tpy = intrinsics['s2'] * r2 + intrinsics['s3'] * r4

        f = intrinsics['f']
        u = f * (u_r + tx + tpx) + intrinsics['cx']
        v = f * (v_r + ty + tpy) + intrinsics['cy']
        return np.stack([u, v], axis=-1)

    def _get_undistort_maps(
        self,
        src_intrinsics: Dict[str, float],
        target_size: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """构建从 HOT3D FISHEYE624 到 224×224 虚拟 pinhole 的 remap 表。"""
        if src_intrinsics is None:
            raise ValueError("HOT3D undistortion requires camera intrinsics")

        cache_key = (
            int(src_intrinsics['width']),
            int(src_intrinsics['height']),
            round(src_intrinsics['f'], 6),
            round(src_intrinsics['cx'], 6),
            round(src_intrinsics['cy'], 6),
            tuple(np.round(src_intrinsics['radial'], 8).tolist()),
            round(src_intrinsics['p0'], 8),
            round(src_intrinsics['p1'], 8),
            round(src_intrinsics['s0'], 8),
            round(src_intrinsics['s1'], 8),
            round(src_intrinsics['s2'], 8),
            round(src_intrinsics['s3'], 8),
            target_size,
        )
        if cache_key in self._undistort_map_cache:
            return self._undistort_map_cache[cache_key]

        dst_w = dst_h = int(target_size)
        grid_x, grid_y = np.meshgrid(
            np.arange(dst_w, dtype=np.float64),
            np.arange(dst_h, dtype=np.float64),
        )
        x = (grid_x - self.HOT3D_TARGET_CX) / self.HOT3D_TARGET_FX
        y = (grid_y - self.HOT3D_TARGET_CY) / self.HOT3D_TARGET_FY
        rays = np.stack([x, y, np.ones_like(x)], axis=-1).reshape(-1, 3)
        src_pixels = self._project_fisheye624(rays, src_intrinsics).reshape(dst_h, dst_w, 2)

        map_x = src_pixels[:, :, 0].astype(np.float32)
        map_y = src_pixels[:, :, 1].astype(np.float32)
        self._undistort_map_cache[cache_key] = (map_x, map_y)
        return map_x, map_y

    def _undistort_214_to_virtual_pinhole(
        self,
        img: np.ndarray,
        src_intrinsics: Optional[Dict[str, float]],
        target_size: int,
    ) -> np.ndarray:
        """将 HOT3D 214-1 鱼眼图重映射到 224×224 的线性 pinhole 虚拟相机。"""
        if src_intrinsics is None:
            return self._crop_and_resize_fisheye(img, target_size)

        map_x, map_y = self._get_undistort_maps(src_intrinsics, target_size)
        return cv2.remap(
            img,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    def convert_dataset(self):
        """转换整个HOT3D_Aria数据集（使用基类方法）"""
        super().convert_dataset()


def main():
    """命令行入口"""
    import argparse
    
    parser = argparse.ArgumentParser(description='HOT3D_Aria数据集转换器')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='原始HOT3D_Aria数据集路径')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出LeRobot格式数据集路径')
    parser.add_argument('--apply_camera_alignment', action='store_true',
                        help='是否应用相机对齐')
    parser.add_argument('--apply_augmentation', action='store_true',
                        help='是否应用数据增强')
    parser.add_argument('--mano_model_path', type=str,
                        default=get_default_mano_model_path(),
                        help='MANO模型路径')
    parser.add_argument('--use_train_split', action='store_true', default=True,
                        help='使用训练集（默认）还是测试集')
    
    args = parser.parse_args()
    
    converter = HOT3DConverter(
        input_path=args.input_dir,
        output_path=args.output_dir,
        apply_camera_alignment=args.apply_camera_alignment,
        apply_augmentation=args.apply_augmentation,
        mano_model_path=args.mano_model_path,
        use_train_split=args.use_train_split
    )
    
    converter.convert_dataset()


if __name__ == '__main__':
    main()
