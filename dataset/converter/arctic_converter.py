"""
ARCTIC数据集转换器

ARCTIC原始数据结构:
ARCTIC/
├── p01/                        # subject
│   ├── laptop_use/             # object_id
│   │   ├── images/             # RGB图像序列
│   │   │   ├── 000000.jpg
│   │   │   └── ...
│   │   ├── mano.pkl            # MANO参数(左右手)
│   │   └── camera_params.json  # 相机内参
│   ├── scissors_cut/
│   └── ...
└── p02/

任务识别策略:
- 使用 object_id 作为任务标识
- task_id格式: task_{object_id}
- 示例: task_laptop, task_scissors

MANO-D162格式:
- 单手162维: θ(90) + r_rot(6) + p_wrist(3) + j(63)
- 双手324维: left_hand(162) + right_hand(162)
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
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
from .mano_utils import (
    MANOWithTips,
    axis_angle_to_6d,
    axis_angle_to_6d_batch_torch,
    joints_to_wrist_relative,
    rotate_axis_angle_batch_torch,
)


class ARCTICConverter(BaseDatasetConverter):
    """ARCTIC数据集转换器
    
    将ARCTIC数据集转换为任务级组织的LeRobot格式
    """
    
    def __init__(self, *args, egocam_use_inverse: bool = False, **kwargs):
        kwargs.pop('egocam_use_inverse', None)
        super().__init__(*args, **kwargs)
        self.egocam_use_inverse = egocam_use_inverse
        if self.worker_device is None:
            self.mano_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 初始化MANO层（使用新的MANOWithTips包装器，返回21关节点）
        # ARCTIC官方body_models.py使用flat_hand_mean=False
        self.mano_layer_left = None
        self.mano_layer_right = None
        if SMPLX_AVAILABLE and Path(self.mano_model_path).exists():
            try:
                self.mano_layer_left = MANOWithTips(
                    mano_model_path=str(self.mano_model_path),
                    is_rhand=False,
                    use_pca=False,
                    flat_hand_mean=False,
                    device=str(self.mano_device)
                )
                self.mano_layer_right = MANOWithTips(
                    mano_model_path=str(self.mano_model_path),
                    is_rhand=True,
                    use_pca=False,
                    flat_hand_mean=False,
                    device=str(self.mano_device)
                )
            except Exception as e:
                print(f"警告: MANO模型加载失败: {e}")

    def get_worker_init_kwargs(self) -> Dict:
        kwargs = super().get_worker_init_kwargs()
        kwargs["egocam_use_inverse"] = self.egocam_use_inverse
        return kwargs

    def _resolve_arctic_path(self, key: str) -> Optional[Path]:
        """解析ARCTIC数据路径，支持多种目录结构"""
        candidates = {
            "raw_seqs": [
                self.input_path / "misc" / "raw_seqs" / "raw_seqs",
                self.input_path / "data" / "arctic_data" / "data" / "raw_seqs",
                self.input_path / "raw_seqs",
            ],
            "image": [
                self.input_path / "image",
                self.input_path / "images",
                self.input_path / "data" / "arctic_data" / "data" / "images",
                self.input_path / "data" / "arctic_data" / "data" / "cropped_images",
            ],
            "misc": [
                self.input_path / "misc" / "meta" / "meta" / "misc.json",
                self.input_path / "data" / "arctic_data" / "data" / "meta" / "misc.json",
                self.input_path / "meta" / "misc.json",
            ],
        }
        for p in candidates.get(key, []):
            if p.exists():
                return p
        return candidates[key][0] if candidates.get(key) else None

    def _build_image_dir_index(
        self, image_base_dir: Path
    ) -> Tuple[defaultdict, defaultdict]:
        """预构建image目录索引，支持两种目录命名格式:
        
        格式1（长名）: arctic_release-...-s{XX}-{seq_name}
            - 包含subject信息，可直接解析
        格式2（短名）: {seq_name} / {seq_name}_2 / {seq_name}_3
            - 不含subject信息，需通过帧数匹配到对应MANO数据
        
        Returns:
            (index, short_name_dirs): index为{seq_name: {subject_id: image_dir}}
        """
        import re
        # seq_name -> {subject_id -> image_dir}
        index = defaultdict(dict)
        # seq_name -> [image_dir, ...]  (短名格式，暂存待匹配)
        short_name_dirs = defaultdict(list)

        for d in image_base_dir.iterdir():
            if not d.is_dir():
                continue
            # 检查视角子目录是否存在
            if not any((d / str(v)).is_dir() for v in range(9)):
                continue

            name = d.name
            if name.startswith('arctic_release'):
                # 长名格式：直接解析subject和seq_name
                m = re.search(r'-s(\d+)-(.+)$', name)
                if m:
                    subject_id = f"s{m.group(1)}"
                    seq_name = m.group(2)
                    index[seq_name][subject_id] = d
            else:
                # 短名格式：序列目录名格式为 {seq_name} 或 {seq_name}_{N}
                # seq_name 本身末尾带两位数字编号，如 box_grab_01、ketchup_use_02
                # 目录后缀为单位数字 _2/_3，用于区分同名seq的多个subject
                # 规则：末尾 _\d+ 中，两位及以上数字是seq编号，单个数字是目录后缀
                m_suffix = re.match(r'^(.+_\d{2,})_(\d)$', name)
                if m_suffix:
                    base_name = m_suffix.group(1)  # 去掉单个数字后缀
                else:
                    base_name = name  # 本身就是基础名
                short_name_dirs[base_name].append(d)

        return index, short_name_dirs

    def _match_short_dirs_by_frames(
        self,
        short_name_dirs: Dict,
        raw_seqs_dir: Path,
        index: Dict
    ):
        """通过帧数将短名格式image目录匹配到对应的subject。
        
        短名格式目录（如 box_grab_01/_2/_3）不含subject信息，
        通过比对 MANO 文件帧数来确定归属。
        """
        import numpy as np

        for seq_name, dirs in short_name_dirs.items():
            # 收集所有subject对该seq_name的MANO帧数
            mano_frames = {}  # subject_id -> frame_count
            for subject_dir in sorted(raw_seqs_dir.iterdir()):
                if not subject_dir.is_dir() or not subject_dir.name.startswith('s'):
                    continue
                mano_f = subject_dir / f"{seq_name}.mano.npy"
                if not mano_f.exists():
                    continue
                subject_id = subject_dir.name
                # 跳过已经通过长名格式匹配过的subject
                if subject_id in index.get(seq_name, {}):
                    continue
                try:
                    data = np.load(mano_f, allow_pickle=True).item()
                    key = 'left' if 'left' in data else 'right'
                    mano_frames[subject_id] = data[key]['pose'].shape[0]
                except Exception:
                    continue

            # 对每个短名目录，统计其view 0的帧数，匹配最接近的subject
            for img_dir in dirs:
                view0 = img_dir / '0'
                if not view0.exists():
                    continue
                img_count = len(list(view0.glob('*.jpg')))
                if img_count == 0:
                    img_count = len(list(view0.glob('*.png')))

                # 找帧数最接近的subject（且未被占用）
                best_subject = None
                best_diff = float('inf')
                for subject_id, frame_count in mano_frames.items():
                    diff = abs(frame_count - img_count)
                    if diff < best_diff:
                        best_diff = diff
                        best_subject = subject_id

                if best_subject is not None and best_diff <= 5:
                    index[seq_name][best_subject] = img_dir
                    # 从候选池移除已匹配的subject，避免重复匹配
                    del mano_frames[best_subject]

    def identify_tasks(self) -> Dict[str, List[Dict]]:
        """识别任务并按序列分组episodes（每个序列的不同视角作为不同episodes）
        
        ARCTIC数据结构:
        - image/ 目录下存在两种格式:
          1. 长名格式: arctic_release-...-s{XX}-{seq_name}/  (含subject信息)
          2. 短名格式: {seq_name}/ {seq_name}_2/ {seq_name}_3/ (不含subject，用帧数匹配)
        - MANO数据: misc/raw_seqs/raw_seqs/s{subject}/{seq_name}.mano.npy
        - 每个序列有0-8共9个视角子目录，每个视角作为一个episode
        
        Returns:
            Dict[task_id, List[episode_info]]  # task_id = task_s{XX}_{seq_name}
        """
        task_episodes = defaultdict(list)

        # 支持多种ARCTIC数据路径结构
        raw_seqs_dir = self._resolve_arctic_path("raw_seqs")
        image_base_dir = self._resolve_arctic_path("image")

        if not raw_seqs_dir or not raw_seqs_dir.exists():
            print(f"警告: raw_seqs目录不存在，已尝试: misc/raw_seqs/raw_seqs, data/arctic_data/data/raw_seqs")
            return dict(task_episodes)

        if not image_base_dir or not image_base_dir.exists():
            print(f"警告: image目录不存在，已尝试: image, images, data/arctic_data/data/images")
            return dict(task_episodes)

        # 步骤1: 构建 seq_name -> {subject_id -> image_dir} 索引
        print("  扫描image目录，构建索引...")
        index, short_name_dirs = self._build_image_dir_index(image_base_dir)

        # 步骤2: 通过帧数匹配，将短名格式目录关联到subject
        print("  通过帧数匹配短名格式image目录...")
        self._match_short_dirs_by_frames(short_name_dirs, raw_seqs_dir, index)

        matched_count = sum(len(v) for v in index.values())
        print(f"  索引构建完成: {len(index)} 个序列, {matched_count} 个(subject, seq)对")

        # 步骤3: 遍历MANO数据，结合索引生成episodes
        for subject_dir in sorted(raw_seqs_dir.iterdir()):
            if not subject_dir.is_dir() or not subject_dir.name.startswith('s'):
                continue

            subject_id = subject_dir.name  # s01, s02, ...

            for mano_file in sorted(subject_dir.glob("*.mano.npy")):
                # 文件名格式: {object}_{action}_{seq}.mano.npy
                seq_name = mano_file.stem.replace('.mano', '')  # ketchup_use_01

                parts = seq_name.rsplit('_', 2)
                if len(parts) < 3:
                    continue

                object_id = parts[0]   # ketchup
                action = parts[1]      # use
                seq_num = parts[2]     # 01

                task_id = f"task_{subject_id}_{object_id}_{action}_{seq_num}"

                # 在索引中查找对应的image目录
                image_seq_dir = index.get(seq_name, {}).get(subject_id)
                if image_seq_dir is None:
                    continue

                # 获取所有视角目录（0-8）
                view_dirs = sorted(
                    [d for d in image_seq_dir.iterdir()
                     if d.is_dir() and d.name.isdigit() and int(d.name) < 9]
                )

                if not view_dirs:
                    continue

                misc_json_path = self._resolve_arctic_path("misc")
                if misc_json_path is None:
                    misc_json_path = self.input_path / "misc" / "meta" / "meta" / "misc.json"

                # egocam 文件路径（仅 view 0 使用，逐帧外参）
                egocam_file = subject_dir / f"{seq_name}.egocam.dist.npy"

                for view_dir in view_dirs:
                    view_idx = int(view_dir.name)
                    episode_id = f"{subject_id}_{seq_name}_view{view_idx}"
                    episode_info = {
                        'episode_id': episode_id,
                        'subject_id': subject_id,
                        'object_id': object_id,
                        'action': action,
                        'seq_num': seq_num,
                        'seq_name': seq_name,
                        'view_idx': view_idx,
                        'image_dir': view_dir,
                        'mano_file': mano_file,
                        'is_egocam': (view_idx == 0),
                        'misc_json_path': misc_json_path,
                        'egocam_file': egocam_file if view_idx == 0 else None,
                        'metadata': {
                            'subject': subject_id,
                            'object': object_id,
                            'action': action,
                            'sequence': seq_num,
                            'view': view_idx,
                            'task_id': task_id
                        }
                    }
                    task_episodes[task_id].append(episode_info)

        print(f"\n✓ ARCTIC数据集任务识别完成:")
        print(f"  - 总任务数（序列数）: {len(task_episodes)}")
        total_episodes = sum(len(eps) for eps in task_episodes.values())
        print(f"  - 总episodes（序列×视角）: {total_episodes}")

        if task_episodes:
            sample_task = list(task_episodes.values())[0]
            print(f"  - 每个任务的视角数（示例）: {len(sample_task)}")

        for i, (task_id, episodes) in enumerate(sorted(task_episodes.items())):
            if i < 5:
                print(f"    - {task_id}: {len(episodes)} episodes (views)")
        if len(task_episodes) > 5:
            print(f"    ... 还有 {len(task_episodes) - 5} 个任务")

        return dict(task_episodes)
    
    def load_episode_data(self, episode_info: Dict) -> Dict:
        """加载单个episode的原始数据（特定视角的图像序列）
        
        Args:
            episode_info: identify_tasks返回的episode信息，包含特定视角
            
        Returns:
            Dict包含:
            - images: [T, H, W, 3] RGB图像序列（该视角的所有帧，原始分辨率，由 convert_episode 中 _resize_images 统一处理）
            - mano_data: MANO标注数据
            - cam_data: 相机外参（用于坐标系变换）
            - timestamps: [T] 时间戳
        """
        # 加载MANO参数（从episode_info中直接获取）
        mano_file = episode_info['mano_file']
        
        if not mano_file.exists():
            raise ValueError(f"MANO文件不存在: {mano_file}")
        
        mano_data = np.load(mano_file, allow_pickle=True).item()
        
        # 加载该视角的图像序列
        image_dir = episode_info['image_dir']
        image_files = sorted(image_dir.glob("*.jpg"))
        
        if len(image_files) == 0:
            image_files = sorted(image_dir.glob("*.png"))
        
        if len(image_files) == 0:
            raise ValueError(f"未找到图像文件: {image_dir}")
        
        images = []
        for img_file in image_files:
            img = cv2.imread(str(img_file))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)
        images = np.array(images)

        # 获取相机外参（用于MANO坐标系变换，无内参）
        view_idx = episode_info['view_idx']
        subject_id = episode_info['subject_id']
        cam_data: Dict = {'view_idx': view_idx}

        misc_json_path = episode_info.get('misc_json_path')
        if misc_json_path and Path(misc_json_path).exists():
            with open(misc_json_path, 'r') as f:
                misc = json.load(f)
            if subject_id in misc:
                cam_data['world2cam_alloc'] = np.array(misc[subject_id]['world2cam'], dtype=np.float32)

        egocam_file = episode_info.get('egocam_file')
        if view_idx == 0 and egocam_file and Path(egocam_file).exists():
            egocam_data = np.load(egocam_file, allow_pickle=True).item()
            cam_data['R_ego'] = np.array(egocam_data['R_k_cam_np'], dtype=np.float32)
            cam_data['T_ego'] = np.array(egocam_data['T_k_cam_np'], dtype=np.float32)

        # 生成时间戳
        num_frames = len(images)
        timestamps = np.arange(num_frames) / self.fps

        return {
            'images': images,
            'mano_data': mano_data,
            'timestamp': timestamps,
            'cam_data': cam_data,
            'metadata': episode_info['metadata']
        }
    
    def convert_episode(self, episode_info: Dict, task_id: str) -> Dict:
        """重写 convert_episode，将 cam_data 传递给 convert_to_mano_d162"""
        episode_data = self.load_episode_data(episode_info)

        mano_d162 = self.convert_to_mano_d162(
            episode_data['mano_data'],
            cam_data=episode_data.get('cam_data', {})
        )

        images = episode_data['images']
        if not isinstance(images, np.ndarray):
            images = np.array(images)
        processed_images = self._resize_images(images)

        # 对齐图像帧数与mano数据帧数（取最小值，避免越界）
        num_frames = min(len(processed_images), mano_d162.shape[0])
        if len(processed_images) != mano_d162.shape[0]:
            print(f"  ⚠️ 帧数不一致: 图像={len(processed_images)}, mano={mano_d162.shape[0]}，截断至 {num_frames}")
        processed_images = processed_images[:num_frames]
        mano_d162 = mano_d162[:num_frames]
        return {
            'episode_id': episode_info['episode_id'],
            'task_id': task_id,
            'num_frames': num_frames,
            'images': processed_images,
            'observation.state': mano_d162.astype(np.float32),
            'valid_mask': episode_data.get('valid_mask', np.ones((num_frames, 324), dtype=np.float32))[:num_frames],
            'timestamp': episode_data.get('timestamp', np.arange(num_frames) / self.fps)[:num_frames],
        }

    def convert_to_mano_d162(self, mano_data: Dict, cam_data: Optional[Dict] = None) -> np.ndarray:
        """转换MANO参数为MANO-D162格式（全批量 GPU 实现）

        ARCTIC的MANO数据格式:
        - 'left'/'right': {
            'rot': [T, 3] - global_orient (axis-angle),
            'pose': [T, 45] - hand_pose (axis-angle),
            'trans': [T, 3] - translation,
            'shape': [10] - shape parameters
          }

        Returns:
            [T, 324] 的MANO-D162数据（双手格式）
        """
        if not SMPLX_AVAILABLE or self.mano_layer_left is None:
            raise RuntimeError("MANO模型未加载，无法进行D162转换")

        if cam_data is None:
            cam_data = {}

        sample_hand = 'left' if 'left' in mano_data else 'right'
        num_frames = mano_data[sample_hand]['pose'].shape[0]
        dev = self.mano_device

        left_d162 = self._convert_hand_batch(
            mano_data.get('left', {}), num_frames, 'left', cam_data, dev
        )   # [T, 162]
        right_d162 = self._convert_hand_batch(
            mano_data.get('right', {}), num_frames, 'right', cam_data, dev
        )   # [T, 162]

        return np.concatenate([left_d162, right_d162], axis=1)  # [T, 324]

    def _build_w2c_batch(self, cam_data: Dict, num_frames: int, dev: torch.device) -> Optional[torch.Tensor]:
        """构建 [T, 4, 4] world2cam 矩阵批量（GPU tensor）。
        
        默认与ARCTIC官方preprocess_dataset.py一致：R_k_cam_np、T_k_cam_np 直接作为 world2ego。
        若 egocam_use_inverse=True，则按 c2w 求逆得到 w2c（部分数据版本可能不同）。
        """
        view_idx = cam_data.get('view_idx', -1)

        if view_idx == 0:
            R_ego = cam_data.get('R_ego')  # [T,3,3]
            T_ego = cam_data.get('T_ego')  # [T,3,1] or [T,3]
            if R_ego is None or T_ego is None:
                return None
            T_len = min(len(R_ego), num_frames)
            w2c = np.eye(4, dtype=np.float32)[None].repeat(num_frames, axis=0)
            for i in range(T_len):
                R_i = R_ego[i]
                t_i = T_ego[i].squeeze(-1) if T_ego[i].ndim > 1 else T_ego[i]
                if self.egocam_use_inverse:
                    R_w2c_i = R_i.T
                    t_w2c_i = -R_w2c_i @ t_i
                else:
                    R_w2c_i = R_i
                    t_w2c_i = t_i
                w2c[i, :3, :3] = R_w2c_i
                w2c[i, :3, 3] = t_w2c_i
            return torch.from_numpy(w2c).to(dev)

        elif view_idx >= 1:
            # allocentric相机：misc.json中的world2cam已经是w2c格式，直接使用
            w2c_alloc = cam_data.get('world2cam_alloc')  # [8,4,4] numpy
            if w2c_alloc is None:
                return None
            alloc_idx = view_idx - 1
            if alloc_idx >= len(w2c_alloc):
                return None
            w2c_single = torch.from_numpy(w2c_alloc[alloc_idx]).to(dev)  # [4,4]
            return w2c_single.unsqueeze(0).expand(num_frames, -1, -1)    # [T,4,4]

        return None

    def _convert_hand_batch(
        self,
        hand_data: Dict,
        num_frames: int,
        hand: str,
        cam_data: Dict,
        dev: torch.device,
    ) -> np.ndarray:
        """将单手所有帧批量转换为 D162 [T, 162]。

        与官方 processing.py 保持一致：
        1. 先在世界坐标系做 MANO FK 得到关节点和顶点
        2. 再将关节点变换到相机坐标系
        3. global_orient 和 transl 也变换到相机坐标系（用于 D162 参数存储）

        注意：不能先变换 transl 再做 FK，因为 MANO 的 transl 是 mesh 平移偏置，
        而 LBS 计算的 rest-pose 关节偏移（由 betas/J_regressor 决定）也需要被旋转，
        直接变换 transl 会导致手腕位置偏差。
        """
        if not hand_data:
            return np.zeros((num_frames, 162), dtype=np.float32)

        # 取数据并转 GPU tensor（世界坐标系）
        hand_pose_np = hand_data['pose'][:num_frames]    # [T, 45]
        global_orient_np = hand_data['rot'][:num_frames] # [T, 3]
        transl_np = hand_data['trans'][:num_frames]      # [T, 3]

        hand_pose_t = torch.from_numpy(hand_pose_np).float().to(dev)          # [T,45]
        global_orient_world_t = torch.from_numpy(global_orient_np).float().to(dev)  # [T,3]
        transl_world_t = torch.from_numpy(transl_np).float().to(dev)          # [T,3]

        # ---- MANO 层 ----
        mano_layer = self.mano_layer_left if hand == 'left' else self.mano_layer_right
        assert mano_layer is not None

        shape_np = hand_data.get('shape')  # [10] or None
        if shape_np is not None:
            betas_t = torch.from_numpy(
                np.array(shape_np, dtype=np.float32)
            ).to(dev).unsqueeze(0).expand(num_frames, -1)  # [T, 10]
        else:
            betas_t = torch.zeros(num_frames, 10, dtype=torch.float32, device=dev)

        # ---- 步骤1：在世界坐标系做 MANO FK，得到世界坐标系下的关节点 ----
        with torch.no_grad():
            output_world = mano_layer.forward(
                global_orient=global_orient_world_t,
                hand_pose=hand_pose_t,
                transl=transl_world_t,
                betas=betas_t,
            )
            joints_world = output_world['joints_21']  # [T,21,3]，世界坐标系

        # ---- 步骤2：将关节点变换到相机坐标系 ----
        w2c_batch = self._build_w2c_batch(cam_data, num_frames, dev)  # [T,4,4] or None
        if w2c_batch is not None:
            R_cam = w2c_batch[:, :3, :3]   # [T,3,3]
            T_cam = w2c_batch[:, :3, 3]    # [T,3]

            # 变换关节点：p_cam = R @ p_world + T
            joints_cam = (R_cam @ joints_world.permute(0, 2, 1)).permute(0, 2, 1) \
                         + T_cam.unsqueeze(1)  # [T,21,3]

            # 变换 global_orient 到相机坐标系（用于 D162 参数存储）
            global_orient_cam_t = rotate_axis_angle_batch_torch(global_orient_world_t, R_cam)

            # 变换 transl 到相机坐标系：
            # MANO 中 joints[0]（手腕）= LBS_wrist(betas) + transl
            # 所以 transl_cam = joints_cam[0] - LBS_wrist_cam
            # 等价于：transl_cam = R @ transl_world + T + R @ LBS_wrist_world - R @ LBS_wrist_world
            # 简化：transl_cam = R @ transl_world + T（仅当 LBS_wrist_world ≈ 0 时成立）
            # 正确做法：transl_cam = joints_cam[0] - (joints_cam[0] - R@transl_world - T)
            # 实际上直接用 R @ transl + T 即可，因为 transl 的变换与点变换相同
            transl_cam_t = (R_cam @ transl_world_t.unsqueeze(-1)).squeeze(-1) + T_cam

            global_orient_t = global_orient_cam_t
            transl_t = transl_cam_t
            joints = joints_cam
        else:
            global_orient_t = global_orient_world_t
            transl_t = transl_world_t
            joints = joints_world

        # ---- 6D rotation：使用与 smplx FK 一致的绝对姿态（hand_pose + hand_mean）----
        hand_mean_t = mano_layer.mano.hand_mean.detach().float().to(dev)  # type: ignore[union-attr]
        if hand_mean_t.dim() == 1:
            hand_mean_t = hand_mean_t.unsqueeze(0)
        absolute_hand_pose_t = hand_pose_t + hand_mean_t  # [T,45]

        global_orient_6d = axis_angle_to_6d_batch_torch(global_orient_t)          # [T,6]
        hand_pose_6d = axis_angle_to_6d_batch_torch(
            absolute_hand_pose_t.reshape(-1, 3)
        ).reshape(num_frames, -1)                                                   # [T,90]

        joints_rel = joints_to_wrist_relative(joints)
        wrist_abs = joints[:, 0, :]
        joints_flat = joints_rel.reshape(num_frames, -1)  # [T,63]

        # ---- 拼接 D162 ----
        d162_t = torch.cat([
            hand_pose_6d,       # [T,90]
            global_orient_6d,   # [T,6]
            wrist_abs,          # [T,3] absolute wrist position
            joints_flat,        # [T,63]
        ], dim=-1)              # [T,162]

        return d162_t.cpu().numpy().astype(np.float32)
    
    
    def convert_dataset(self):
        """转换整个ARCTIC数据集（使用基类方法）"""
        # 直接调用基类的convert_dataset方法
        super().convert_dataset()


def main():
    """命令行入口"""
    import argparse
    
    parser = argparse.ArgumentParser(description='ARCTIC数据集转换器')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='原始ARCTIC数据集路径')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出LeRobot格式数据集路径')
    parser.add_argument('--apply_camera_alignment', action='store_true',
                        help='是否应用相机对齐')
    parser.add_argument('--apply_augmentation', action='store_true',
                        help='是否应用数据增强')
    parser.add_argument('--mano_model_path', type=str,
                        default=get_default_mano_model_path(),
                        help='MANO模型路径')
    parser.add_argument('--egocam_use_inverse', action='store_true',
                        help='将egocam R/T当作c2w求逆（若手腕位置仍不对可尝试）')
    
    args = parser.parse_args()
    
    converter = ARCTICConverter(
        input_path=args.input_dir,
        output_path=args.output_dir,
        apply_camera_alignment=args.apply_camera_alignment,
        apply_augmentation=args.apply_augmentation,
        mano_model_path=args.mano_model_path,
        egocam_use_inverse=args.egocam_use_inverse,
    )
    
    converter.convert_dataset()


if __name__ == '__main__':
    main()
