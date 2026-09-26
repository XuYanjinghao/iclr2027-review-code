"""
HOI4D数据集转换器

HOI4D原始数据结构:
HOI4D/
├── HOI4D_release/
│   ├── ZY20210800001/              # subject
│   │   ├── H1/                     # 手类型（H1/H2/H3）
│   │   │   ├── C2/                 # 相机ID
│   │   │   │   ├── N48/            # 物体ID
│   │   │   │   │   ├── S214/       # 动作序列ID
│   │   │   │   │   │   ├── s02/    # 子序列
│   │   │   │   │   │   │   ├── T6/ # 试次
│   │   │   │   │   │   │   │   └── align_rgb/
│   │   │   │   │   │   │   │       └── image.mp4
├── Hand_pose/
│   ├── handpose_right_hand/
│   │   └── {subject}/{H}/{C}/{N}/{S}/{s}/{T}/
│   │       └── {frame}.pickle      # MANO参数
└── camera_params/

任务识别策略:
- 使用 C{物体类别}_T{任务ID}_N{物体实例} 组合作为任务标识
- task_id格式: task_C{C}_T{T}_N{N}
- 示例: task_C4_T2_N48
- 同一 C/T/N 的所有 episodes 归为同一任务
- 相比仅按 C/T 分组，任务定义更具体，可减少过宽任务带来的组合爆炸

MANO数据格式:
- poseCoeff: [48] MANO hand_pose参数（global_orient[3] + hand_pose[45]，flat_hand_mean=True）
- beta: [10] MANO shape参数
- trans: [3] MANO transl（米单位，相机坐标系）
"""

import pickle
from pathlib import Path
from typing import Dict, List, Optional
from collections import defaultdict

import cv2
import numpy as np
import torch

try:
    import smplx
    SMPLX_AVAILABLE = True
except ImportError:
    SMPLX_AVAILABLE = False
    print("警告: smplx未安装，无法进行MANO FK计算")

from .base_converter import BaseDatasetConverter, get_default_mano_model_path
from .mano_utils import MANOWithTips, axis_angle_to_6d, joints_to_wrist_relative


class HOI4DConverter(BaseDatasetConverter):
    """HOI4D数据集转换器

    将HOI4D数据集转换为任务级组织的LeRobot格式
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # HOI4D 官方使用 flat_hand_mean=True，use_pca=False，45维 axis-angle
        self.mano_layer_right = None
        self.mano_layer_left = None
        if SMPLX_AVAILABLE and Path(self.mano_model_path).exists():
            try:
                self.mano_layer_right = MANOWithTips(
                    mano_model_path=str(self.mano_model_path),
                    is_rhand=True,
                    use_pca=False,
                    flat_hand_mean=True
                )
                self.mano_layer_left = MANOWithTips(
                    mano_model_path=str(self.mano_model_path),
                    is_rhand=False,
                    use_pca=False,
                    flat_hand_mean=True
                )
            except Exception as e:
                print(f"警告: MANO模型加载失败: {e}")

        self.hand_pose_root = self.input_path / "Hand_pose"

    def _load_camera_intrinsics(self, subject_id: str) -> Optional[np.ndarray]:
        """读取 HOI4D subject 对应的原始 RGB 相机内参。"""
        intrin_file = self.input_path / "camera_params" / subject_id / "intrin.npy"
        if not intrin_file.exists():
            return None
        try:
            intrinsics = np.load(intrin_file).astype(np.float32)
        except Exception as e:
            print(f"警告: 读取 HOI4D 相机内参失败 {intrin_file}: {e}")
            return None
        if intrinsics.shape != (3, 3):
            print(f"警告: HOI4D 相机内参形状异常 {intrin_file}: {intrinsics.shape}")
            return None
        return intrinsics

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
        """识别任务并按 C{物体类别}_T{任务ID}_N{物体实例} 分组 episodes

        Returns:
            Dict[task_id, List[episode_info]]
            task_id格式: task_C{c_id}_T{t_id}_N{n_id}，如 task_C4_T2_N48
        """
        task_episodes: Dict[str, List[Dict]] = defaultdict(list)

        release_dir = self.input_path / "HOI4D_release"
        if not release_dir.exists():
            print(f"错误: 未找到HOI4D_release目录")
            return {}

        for subject_dir in sorted(release_dir.iterdir()):
            if not subject_dir.is_dir():
                continue
            subject_id = subject_dir.name

            for h_dir in sorted(subject_dir.iterdir()):
                if not h_dir.is_dir() or not h_dir.name.startswith('H'):
                    continue
                h_id = h_dir.name

                for c_dir in sorted(h_dir.iterdir()):
                    if not c_dir.is_dir() or not c_dir.name.startswith('C'):
                        continue
                    c_id = c_dir.name

                    for n_dir in sorted(c_dir.iterdir()):
                        if not n_dir.is_dir() or not n_dir.name.startswith('N'):
                            continue
                        n_id = n_dir.name

                        for s_dir in sorted(n_dir.iterdir()):
                            if not s_dir.is_dir() or not s_dir.name.startswith('S'):
                                continue
                            s_id = s_dir.name

                            for ss_dir in sorted(s_dir.iterdir()):
                                if not ss_dir.is_dir() or not ss_dir.name.startswith('s'):
                                    continue
                                ss_id = ss_dir.name

                                for t_dir in sorted(ss_dir.iterdir()):
                                    if not t_dir.is_dir() or not t_dir.name.startswith('T'):
                                        continue
                                    t_id = t_dir.name

                                    task_id = f"task_{c_id}_{t_id}_{n_id}"

                                    video_file = t_dir / "align_rgb" / "image.mp4"
                                    if not video_file.exists():
                                        continue

                                    hand_side = 'right'
                                    mano_dir = (self.hand_pose_root / f"handpose_{hand_side}_hand" /
                                                subject_id / h_id / c_id / n_id / s_id / ss_id / t_id)
                                    if not mano_dir.exists():
                                        continue

                                    episode_id = f"{subject_id}_{h_id}_{c_id}_{n_id}_{s_id}_{ss_id}_{t_id}"
                                    episode_info = {
                                        'episode_id': episode_id,
                                        'subject_id': subject_id,
                                        'h_id': h_id,
                                        'c_id': c_id,
                                        'n_id': n_id,
                                        's_id': s_id,
                                        'ss_id': ss_id,
                                        't_id': t_id,
                                        'video_file': video_file,
                                        'mano_dir': mano_dir,
                                        'hand_side': hand_side,
                                        'metadata': {
                                            'subject': subject_id,
                                            'object_class': c_id,
                                            'object_instance': n_id,
                                            'action_seq': s_id,
                                            'task_type': t_id,
                                            'task_id': task_id
                                        }
                                    }
                                    task_episodes[task_id].append(episode_info)

        print(f"\n✓ HOI4D数据集任务识别完成:")
        print(f"  - 总任务数: {len(task_episodes)}")
        total_episodes = sum(len(eps) for eps in task_episodes.values())
        print(f"  - 总episodes: {total_episodes}")
        for task_id, episodes in sorted(list(task_episodes.items())[:10]):
            print(f"    - {task_id}: {len(episodes)} episodes")
        if len(task_episodes) > 10:
            print(f"    ... 还有 {len(task_episodes) - 10} 个任务")

        return dict(task_episodes)

    def load_episode_data(self, episode_info: Dict) -> Dict:
        mano_dir = episode_info['mano_dir']

        # 按数字顺序排序 pickle 文件
        pickle_files = sorted(mano_dir.glob("*.pickle"), key=lambda x: int(x.stem))
        frame_indices = [int(p.stem) for p in pickle_files]

        mano_frames = []
        for pickle_file in pickle_files:
            with open(pickle_file, 'rb') as f:
                data = pickle.load(f)
                mano_frames.append({
                    'poseCoeff': data['poseCoeff'],  # [48]
                    'beta': data['beta'],            # [10] MANO shape
                    'trans': data['trans'],          # [3] 米单位，MANO transl
                })

        # HOI4D 的 pickle 文件名就是对应的视频帧索引（例如 32.pickle → 第 32 帧）。
        # 不能简单地从视频起始处按“等量抽帧”对齐，否则会把第 0..N-1 帧误配给第 32..K 帧的标注。
        video_file = episode_info['video_file']
        images = self._load_video_frames_by_indices(video_file, frame_indices)

        num_frames = min(len(images), len(mano_frames))
        images = images[:num_frames]
        mano_frames = mano_frames[:num_frames]

        timestamps = np.arange(num_frames) / 15.0

        metadata = dict(episode_info['metadata'])
        if len(mano_frames) > 0:
            beta = np.asarray(mano_frames[0]['beta'], dtype=np.float32).reshape(-1)
            if beta.size == 10:
                metadata['mano_beta'] = {
                    episode_info['hand_side']: beta.tolist()
                }
        if len(images) > 0:
            image_height, image_width = images[0].shape[:2]
            raw_intrinsics = self._load_camera_intrinsics(episode_info['subject_id'])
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
                'frames': mano_frames,
                'hand_side': episode_info['hand_side']
            },
            'timestamps': timestamps,
            'metadata': metadata
        }

    def _load_video_frames_by_indices(self, video_file: Path, frame_indices: List[int]) -> np.ndarray:
        """按给定视频帧索引精确读取图像帧，顺序读取+跳帧解码避免频繁 seek。"""
        if len(frame_indices) == 0:
            return np.empty((0,), dtype=np.uint8)

        cap = cv2.VideoCapture(str(video_file))
        target_indices = sorted(frame_indices)
        target_idx_set = set(target_indices)
        max_target_idx = target_indices[-1]

        frames = []
        current_idx = 0

        while cap.isOpened():
            if len(frames) >= len(target_indices) or current_idx > max_target_idx:
                break

            if current_idx in target_idx_set:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            else:
                ret = cap.grab()
                if not ret:
                    break

            current_idx += 1

        cap.release()
        return np.array(frames)

    def convert_to_mano_d162(self, mano_data: Dict) -> np.ndarray:
        if not SMPLX_AVAILABLE or self.mano_layer_right is None:
            raise RuntimeError("MANO模型未加载，无法进行D162转换")

        frames = mano_data['frames']
        hand_side = mano_data['hand_side']
        results = []

        for frame_data in frames:
            hand_pose = frame_data['poseCoeff']  # [48]
            beta = frame_data['beta']            # [10]
            trans = frame_data['trans']          # [3] 米单位，MANO transl

            global_orient = hand_pose[:3]
            hand_pose_45 = hand_pose[3:48]

            hand_d162 = self._convert_single_frame(
                global_orient, hand_pose_45, beta, trans, hand_side
            )

            if hand_side == 'right':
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
        beta: np.ndarray,
        transl: np.ndarray,
        hand_side: str
    ) -> np.ndarray:
        """转换单帧 HOI4D MANO 数据为 D162 格式

        HOI4D 的 trans 本身就是相机坐标系下的 MANO transl。
        原始 pickle 同时提供了 beta[10]，必须在 FK 时带入 beta，否则投影到 kps2D 会出现稳定 wrist 偏移。
        """
        global_orient_6d = axis_angle_to_6d(global_orient)  # [6]

        mano_layer = self.mano_layer_right if hand_side == 'right' else self.mano_layer_left
        assert mano_layer is not None

        with torch.no_grad():
            global_orient_t = torch.tensor(global_orient, dtype=torch.float32).unsqueeze(0)
            hand_pose_t = torch.tensor(hand_pose, dtype=torch.float32).unsqueeze(0)
            beta_t = torch.tensor(beta, dtype=torch.float32).unsqueeze(0)
            transl_t = torch.tensor(transl, dtype=torch.float32).unsqueeze(0)

            output = mano_layer.forward(
                global_orient=global_orient_t,
                hand_pose=hand_pose_t,
                betas=beta_t,
                transl=transl_t,
            )
            joints = output['joints_21'].squeeze(0).numpy()  # [21, 3] 绝对关节位置（相机系）
            joints_rel = joints_to_wrist_relative(joints)

        hand_pose_6d = axis_angle_to_6d(hand_pose.reshape(-1, 3)).reshape(-1)  # [90]

        d162 = np.concatenate([
            hand_pose_6d,             # [90]
            global_orient_6d,         # [6]
            joints[0],                # [3] absolute wrist position
            joints_rel.reshape(-1)    # [63] wrist-relative joints
        ])
        return d162.astype(np.float32)

    def convert_dataset(self):
        """转换整个HOI4D数据集（使用基类方法）"""
        super().convert_dataset()


def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(description='HOI4D数据集转换器')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='原始HOI4D数据集路径')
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

    converter = HOI4DConverter(
        input_path=args.input_dir,
        output_path=args.output_dir,
        apply_camera_alignment=args.apply_camera_alignment,
        apply_augmentation=args.apply_augmentation,
        mano_model_path=args.mano_model_path
    )

    converter.convert_dataset()


if __name__ == '__main__':
    main()
