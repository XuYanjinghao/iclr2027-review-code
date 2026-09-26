"""
H2O数据集转换器

H2O数据集组织（基于官方h2odataset-main/README.md）:
- 153个视频序列（subject1-4, h1/h2/k1/k2/o1/o2, 序列ID）
- 936个动作片段（action clips）分布在这153个视频中
  - 训练集: 570个动作片段
  - 验证集: 123个动作片段
  - 测试集: 243个动作片段
- 每个视频序列有5个相机视角（cam0-cam3固定相机 + cam4自我中心相机）

H2O原始数据结构:
H2O/
├── subject1_ego/
│   ├── h1/                        # 序列类型
│   │   ├── 0/                     # 序列ID（视频）
│   │   │   ├── cam4/              # 第一人称相机（ego view）
│   │   │   │   ├── rgb/           # RGB图像序列
│   │   │   │   ├── hand_pose_mano/  # MANO参数（每帧）
│   │   │   │   ├── action_label/  # 动作标签（每帧）
│   │   │   │   └── cam_intrinsics.txt
│   │   │   ├── cam0/              # 固定相机（如果有完整数据）
│   │   │   └── ...
│   │   └── ...
│   └── ...
└── ...

动作片段定义（h2odataset-main/action_labels/*.txt）:
- 每行定义一个动作片段：id, path, action_label, start_act, end_act, start_frame, end_frame
- 例如: "1 subject1/h1/0 16 0 61 0 449"
  - id: 1
  - path: subject1/h1/0（视频序列）
  - action_label: 16（place cappuccino）
  - start_act: 0, end_act: 61（动作起止帧）
  - start_frame: 0, end_frame: 449（视频总帧数）

任务识别策略:
- 每个动作片段作为一个独立的episode
- 如果有多相机数据，每个动作片段的每个相机作为一个episode
- task_id格式: task_{action_label}（按动作类型分组）
- episode_id格式: {path}_{clip_id}_{cam}

MANO数据格式:
- hand_pose_mano/*.txt: 每行118个数字
  - 左手: 1(valid) + 3(trans) + 48(pose) + 10(beta) = 62
  - 右手: 1(valid) + 3(trans) + 48(pose) + 10(beta) = 62
  - 总共: 62 + 62 = 124，但文件实际有118个数字
"""

import json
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


class H2OConverter(BaseDatasetConverter):
    """H2O数据集转换器
    
    将H2O数据集转换为任务级组织的LeRobot格式
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 初始化MANO层（使用新的MANOWithTips包装器，返回21关节点）
        self.mano_layer_left = None
        self.mano_layer_right = None
        if SMPLX_AVAILABLE and Path(self.mano_model_path).exists():
            try:
                self.mano_layer_left = MANOWithTips(
                    mano_model_path=str(self.mano_model_path),
                    is_rhand=False,
                    use_pca=False,
                    flat_hand_mean=True
                )
                self.mano_layer_right = MANOWithTips(
                    mano_model_path=str(self.mano_model_path),
                    is_rhand=True,
                    use_pca=False,
                    flat_hand_mean=True
                )
            except Exception as e:
                print(f"警告: MANO模型加载失败: {e}")
        
        # 加载动作标签
        self.action_clips = self._load_action_labels()
    
    def _load_action_labels(self) -> List[Dict]:
        """加载动作片段标签
        
        从h2odataset-main/action_labels/*.txt加载所有动作片段
        
        Returns:
            List[Dict]: 每个字典包含动作片段信息
        """
        action_clips = []
        
        # 查找action_labels目录
        # 可能在数据根目录的上级或同级
        h2o_main_dir = None
        
        # 尝试多个可能的位置
        possible_paths = [
            self.input_path.parent / "h2odataset-main",
            self.input_path / "h2odataset-main",
            Path("/path/to/workspace/data/H2O/h2odataset-main"),
        ]
        
        for path in possible_paths:
            if path.exists() and (path / "action_labels").exists():
                h2o_main_dir = path
                break
        
        if h2o_main_dir is None:
            print("警告: 未找到h2odataset-main目录，将按视频序列识别")
            return []
        
        # 加载所有split的动作标签
        action_labels_dir = h2o_main_dir / "action_labels"
        for split_file in ["action_train.txt", "action_val.txt", "action_test.txt"]:
            split_path = action_labels_dir / split_file
            if not split_path.exists():
                continue
            
            split_name = split_file.replace("action_", "").replace(".txt", "")
            
            with open(split_path, 'r') as f:
                lines = f.readlines()[1:]  # 跳过header
                
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) < 7:
                        continue
                    
                    clip_id = int(parts[0])
                    path = parts[1]  # subject1/h1/0
                    action_label = int(parts[2])
                    start_act = int(parts[3])
                    end_act = int(parts[4])
                    start_frame = int(parts[5])
                    end_frame = int(parts[6])
                    
                    action_clips.append({
                        'clip_id': clip_id,
                        'path': path,
                        'action_label': action_label,
                        'start_act': start_act,
                        'end_act': end_act,
                        'start_frame': start_frame,
                        'end_frame': end_frame,
                        'split': split_name
                    })
        
        print(f"✓ 加载了 {len(action_clips)} 个动作片段")
        return action_clips
    
    def identify_tasks(self) -> Dict[str, List[Dict]]:
        """识别任务并按动作类型分组episodes
        
        H2O数据集组织:
        - 936个动作片段（action clips）分布在153个视频序列中
        - 每个动作片段是视频中的一个时间段（start_act到end_act帧）
        - 当前数据只有cam4（自我中心）的RGB数据
        
        任务定义：按动作类型（action_label）分组
        Episode定义：每个动作片段的每个相机作为一个episode
        
        Returns:
            Dict[task_id, List[episode_info]]  # task_id = task_{action_label}
        """
        task_episodes = defaultdict(list)
        
        # 如果没有加载动作标签，回退到按视频序列识别
        if not self.action_clips:
            return self._identify_tasks_by_sequence()
        
        # 按动作片段识别
        for clip in self.action_clips:
            # 解析路径: subject1/h1/0
            path_parts = clip['path'].split('/')
            if len(path_parts) != 3:
                continue
            
            subject = path_parts[0]  # subject1
            seq_type = path_parts[1]  # h1
            seq_id = path_parts[2]    # 0
            
            # 构建数据路径
            subject_dir_name = f"{subject}_ego"
            seq_dir = self.input_path / subject_dir_name / seq_type / seq_id
            
            if not seq_dir.exists():
                continue
            
            # 任务ID：按动作类型分组
            action_label = clip['action_label']
            task_id = f"task_action{action_label:02d}"
            
            # 遍历所有相机（cam0-cam4）
            for cam_idx in range(5):
                cam_name = f"cam{cam_idx}"
                cam_dir = seq_dir / cam_name
                
                if not cam_dir.exists():
                    continue
                
                # 检查必要文件
                rgb_dir = cam_dir / "rgb"
                mano_dir = cam_dir / "hand_pose_mano"
                intrinsics_file = cam_dir / "cam_intrinsics.txt"
                
                if not rgb_dir.exists() or not mano_dir.exists():
                    continue
                
                # 构建episode信息
                episode_id = f"{subject}_{seq_type}_{seq_id}_clip{clip['clip_id']}_{cam_name}"
                episode_info = {
                    'episode_id': episode_id,
                    'subject': subject,
                    'seq_type': seq_type,
                    'seq_id': seq_id,
                    'cam_name': cam_name,
                    'cam_idx': cam_idx,
                    'is_egocam': (cam_idx == 4),
                    'rgb_dir': rgb_dir,
                    'mano_dir': mano_dir,
                    'intrinsics_file': intrinsics_file if intrinsics_file.exists() else None,
                    'action_label': action_label,
                    'clip_id': clip['clip_id'],
                    'start_frame': clip['start_act'],
                    'end_frame': clip['end_act'],
                    'split': clip['split'],
                    'metadata': {
                        'subject': subject,
                        'sequence_type': seq_type,
                        'sequence_id': seq_id,
                        'camera': cam_name,
                        'action': action_label,
                        'clip_id': clip['clip_id'],
                        'split': clip['split'],
                        'task_id': task_id
                    }
                }
                
                task_episodes[task_id].append(episode_info)
        
        print(f"\n✓ H2O数据集任务识别完成:")
        print(f"  - 总任务数（动作类型）: {len(task_episodes)}")
        total_episodes = sum(len(eps) for eps in task_episodes.values())
        print(f"  - 总episodes（动作片段×相机）: {total_episodes}")
        
        # 显示统计信息
        if task_episodes:
            # 统计每个相机的数据量
            cam_counts = defaultdict(int)
            for episodes in task_episodes.values():
                for ep in episodes:
                    cam_counts[ep['cam_name']] += 1
            print(f"  - 相机分布:")
            for cam, count in sorted(cam_counts.items()):
                print(f"    - {cam}: {count} episodes")
        
        # 只显示前5个任务
        for i, (task_id, episodes) in enumerate(sorted(task_episodes.items())):
            if i < 5:
                print(f"    - {task_id}: {len(episodes)} episodes")
        if len(task_episodes) > 5:
            print(f"    ... 还有 {len(task_episodes) - 5} 个任务")
        
        return dict(task_episodes)
    
    def _identify_tasks_by_sequence(self) -> Dict[str, List[Dict]]:
        """回退方案：按视频序列识别（当没有动作标签时）"""
        task_episodes = defaultdict(list)
        
        # 遍历所有subject
        for subject_dir in sorted(self.input_path.iterdir()):
            if not subject_dir.is_dir() or not subject_dir.name.startswith('subject'):
                continue
            
            subject_id = subject_dir.name
            
            # 遍历序列类型（h1, h2, k1, k2, o1, o2）
            for seq_type_dir in sorted(subject_dir.iterdir()):
                if not seq_type_dir.is_dir():
                    continue
                
                seq_type = seq_type_dir.name
                
                # 遍历序列ID
                for seq_id_dir in sorted(seq_type_dir.iterdir()):
                    if not seq_id_dir.is_dir():
                        continue
                    
                    seq_id = seq_id_dir.name
                    
                    # 任务ID：每个序列为一个任务
                    task_id = f"task_{subject_id}_{seq_type}_{seq_id}"
                    
                    # 读取动作标签（从cam4的action_label目录）
                    action_id = None
                    cam4_dir = seq_id_dir / "cam4"
                    if cam4_dir.exists():
                        action_label_dir = cam4_dir / "action_label"
                        if action_label_dir.exists():
                            label_files = sorted(action_label_dir.glob("*.txt"))
                            if label_files:
                                with open(label_files[0], 'r') as f:
                                    action_id = f.read().strip()
                    
                    if not action_id:
                        action_id = "unknown"
                    
                    # 为每个相机创建一个episode（cam0-cam4）
                    for cam_idx in range(5):
                        cam_name = f"cam{cam_idx}"
                        cam_dir = seq_id_dir / cam_name
                        
                        if not cam_dir.exists():
                            continue
                        
                        # 检查必要文件
                        rgb_dir = cam_dir / "rgb"
                        mano_dir = cam_dir / "hand_pose_mano"
                        intrinsics_file = cam_dir / "cam_intrinsics.txt"
                        
                        if not rgb_dir.exists() or not mano_dir.exists():
                            continue
                        
                        # 构建episode信息
                        episode_id = f"{subject_id}_{seq_type}_{seq_id}_{cam_name}"
                        episode_info = {
                            'episode_id': episode_id,
                            'subject_id': subject_id,
                            'seq_type': seq_type,
                            'seq_id': seq_id,
                            'cam_name': cam_name,
                            'cam_idx': cam_idx,
                            'is_egocam': (cam_idx == 4),
                            'rgb_dir': rgb_dir,
                            'mano_dir': mano_dir,
                            'intrinsics_file': intrinsics_file if intrinsics_file.exists() else None,
                            'action_id': action_id,
                            'metadata': {
                                'subject': subject_id,
                                'sequence_type': seq_type,
                                'sequence_id': seq_id,
                                'camera': cam_name,
                                'action': action_id,
                                'task_id': task_id
                            }
                        }
                        
                        task_episodes[task_id].append(episode_info)
        
        print(f"\n✓ H2O数据集任务识别完成:")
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
    
    def load_episode_data(self, episode_info: Dict) -> Dict:
        """加载单个episode的原始数据（动作片段）
        
        Args:
            episode_info: identify_tasks返回的episode信息，包含start_frame和end_frame
            
        Returns:
            Dict包含:
            - images: [T, H, W, 3] RGB图像序列（仅动作片段的帧）
            - camera_intrinsics: 相机内参字典
            - mano_data: MANO参数（仅动作片段的帧）
            - timestamps: [T] 时间戳
        """
        # 获取动作片段的帧范围
        start_frame = episode_info.get('start_frame', 0)
        end_frame = episode_info.get('end_frame', None)
        
        # 1. 加载RGB图像
        rgb_dir = episode_info['rgb_dir']
        image_files = sorted(rgb_dir.glob("*.jpg")) or sorted(rgb_dir.glob("*.png"))
        
        # 如果有帧范围限制，只加载该范围的图像
        if end_frame is not None:
            image_files = image_files[start_frame:end_frame+1]
        
        images = []
        for img_file in image_files:
            img = cv2.imread(str(img_file))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)
        
        images = np.array(images)
        
        # 2. 加载MANO数据
        mano_dir = episode_info['mano_dir']
        mano_files = sorted(mano_dir.glob("*.txt"))
        
        # 如果有帧范围限制，只加载该范围的MANO数据
        if end_frame is not None:
            mano_files = mano_files[start_frame:end_frame+1]
        
        mano_frames = []
        for mano_file in mano_files:
            with open(mano_file, 'r') as f:
                line = f.read().strip()
                values = np.array([float(x) for x in line.split()])
                
                # H2O格式: 左手(62) + 右手(62) = 124
                # 但实际文件可能有118个数字，需要处理
                if len(values) >= 118:
                    # 左手: valid(1) + trans(3) + pose(48) + beta(10) = 62
                    left_valid = values[0]
                    left_trans = values[1:4]
                    left_pose = values[4:52]
                    left_beta = values[52:62]
                    
                    # 右手: valid(1) + trans(3) + pose(48) + beta(10) = 62
                    right_valid = values[62]
                    right_trans = values[63:66]
                    right_pose = values[66:114]
                    right_beta = values[114:124] if len(values) >= 124 else np.zeros(10)
                    
                    mano_frames.append({
                        'left': {
                            'valid': left_valid > 0.5,
                            'trans': left_trans,
                            'pose': left_pose,   # 保留完整48维，_convert_single_hand 内部提取 global_orient
                            'beta': left_beta
                        },
                        'right': {
                            'valid': right_valid > 0.5,
                            'trans': right_trans,
                            'pose': right_pose,  # 保留完整48维，_convert_single_hand 内部提取 global_orient
                            'beta': right_beta
                        }
                    })
        
        # 对齐帧数
        num_frames = min(len(images), len(mano_frames))
        images = images[:num_frames]
        mano_frames = mano_frames[:num_frames]
        
        # 3. 生成时间戳
        timestamps = np.arange(num_frames) / self.fps

        metadata = dict(episode_info['metadata'])
        mano_beta = self._extract_episode_betas(mano_frames)
        if mano_beta:
            metadata['mano_beta'] = mano_beta
        
        return {
            'images': images,
            'mano_data': {'frames': mano_frames},
            'timestamps': timestamps,
            'metadata': metadata
        }

    @staticmethod
    def _extract_episode_betas(frames: List[Dict]) -> Dict[str, List[float]]:
        """从 episode 帧中提取每只手稳定的 beta，写入 metadata 供渲染复用。"""
        result = {}
        for side in ('left', 'right'):
            for frame in frames:
                hand = frame.get(side, {})
                if not hand.get('valid'):
                    continue
                beta = np.asarray(hand.get('beta'), dtype=np.float32).reshape(-1)
                if beta.size == 10:
                    result[side] = beta.tolist()
                    break
        return result
    
    def convert_to_mano_d162(self, mano_data: Dict) -> np.ndarray:
        """转换MANO参数为MANO-D162格式
        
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
            # 处理左手
            if frame_data['left']['valid']:
                left_d162 = self._convert_single_hand(
                    frame_data['left']['pose'],
                    frame_data['left']['trans'],
                    frame_data['left']['beta'],
                    'left'
                )
            else:
                left_d162 = np.zeros(162, dtype=np.float32)
            
            # 处理右手
            if frame_data['right']['valid']:
                right_d162 = self._convert_single_hand(
                    frame_data['right']['pose'],
                    frame_data['right']['trans'],
                    frame_data['right']['beta'],
                    'right'
                )
            else:
                right_d162 = np.zeros(162, dtype=np.float32)
            
            # 合并双手
            bimanual = np.concatenate([left_d162, right_d162])  # [324]
            results.append(bimanual)
        
        return np.array(results)  # [T, 324]
    
    def _convert_single_hand(
        self,
        hand_pose: np.ndarray,
        transl: np.ndarray,
        beta: np.ndarray,
        hand_side: str
    ) -> np.ndarray:
        """转换单手MANO数据为D162格式
        
        Args:
            hand_pose: [48] pose参数（前3维是 global_orient，后45维是 hand_pose）
            transl: [3] 平移
            hand_side: 'left' 或 'right'
            
        Returns:
            [162] 的MANO-D162向量
            
        关节位置顺序（21个关节 = 63维）：
            Wrist, Thumb(MCP,PIP,DIP,Tip), Index(MCP,PIP,DIP,Tip), 
            Middle(MCP,PIP,DIP,Tip), Ring(MCP,PIP,DIP,Tip), Pinky(MCP,PIP,DIP,Tip)
        """
        # H2O的pose[48] = global_orient[3] + hand_pose[45]
        global_orient = hand_pose[:3]     # 前3维是 global_orient
        hand_pose = hand_pose[3:48]       # 后45维是 hand_pose
        
        # 转换axis-angle到6D rotation
        global_orient_6d = axis_angle_to_6d(global_orient)  # [6]
        hand_pose_6d = axis_angle_to_6d(hand_pose.reshape(-1, 3))  # [15, 6]
        hand_pose_6d = hand_pose_6d.reshape(-1)  # [90]
        
        # 使用MANOWithTips计算21个关节位置（包含指尖）
        mano_layer = self.mano_layer_left if hand_side == 'left' else self.mano_layer_right
        
        with torch.no_grad():
            global_orient_t = torch.tensor(global_orient, dtype=torch.float32).unsqueeze(0)
            hand_pose_t = torch.tensor(hand_pose, dtype=torch.float32).unsqueeze(0)
            transl_t = torch.tensor(transl, dtype=torch.float32).unsqueeze(0)
            beta_t = torch.tensor(beta, dtype=torch.float32).unsqueeze(0)
            
            output = mano_layer.forward(
                global_orient=global_orient_t,
                hand_pose=hand_pose_t,
                transl=transl_t,
                betas=beta_t
            )
            
            # 使用重排序后的21关节（已按D162格式排序）
            joints = output['joints_21'].squeeze(0).numpy()  # [21, 3]
            joints_rel = joints_to_wrist_relative(joints)
        
        # 构建D162向量
        d162 = np.concatenate([
            hand_pose_6d,      # [90]
            global_orient_6d,  # [6]
            joints[0],         # [3] absolute wrist position
            joints_rel.reshape(-1) # [63] wrist-relative joints
        ])
        
        return d162.astype(np.float32)
    
    
    def convert_dataset(self):
        """转换整个H2O数据集（使用基类方法）"""
        super().convert_dataset()


def main():
    """命令行入口"""
    import argparse
    
    parser = argparse.ArgumentParser(description='H2O数据集转换器')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='原始H2O数据集路径')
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
    
    converter = H2OConverter(
        input_path=args.input_dir,
        output_path=args.output_dir,
        apply_camera_alignment=args.apply_camera_alignment,
        apply_augmentation=args.apply_augmentation,
        mano_model_path=args.mano_model_path
    )
    
    converter.convert_dataset()


if __name__ == '__main__':
    main()
