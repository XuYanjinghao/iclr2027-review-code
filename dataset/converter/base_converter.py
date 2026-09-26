"""
数据集转换器基类

提供统一的接口用于将各种原始数据集转换为任务级组织的LeRobot格式
"""

import json
import multiprocessing
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from abc import ABC, abstractmethod
from collections import defaultdict

import numpy as np
import cv2
import torch
from tqdm import tqdm

# 多进程 worker 全局 converter（每个 worker 进程独立）
_worker_converter: Optional["BaseDatasetConverter"] = None


_WORKER_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENCV_FOR_THREADS_NUM",
)


def _configure_worker_thread_environment() -> int:
    """Limit nested native-library parallelism inside converter workers."""
    raw_thread_count = os.environ.get("DEX_CONVERTER_THREADS_PER_WORKER", "1")
    try:
        thread_count = max(1, int(raw_thread_count))
    except ValueError:
        thread_count = 1

    for variable in _WORKER_THREAD_ENV_VARS:
        os.environ[variable] = str(thread_count)
    return thread_count


DEFAULT_CAMERA_NAMES = ("first_person", "wrist_left", "wrist_right", "exterior")


def _camera_feature_key(camera_name: str) -> str:
    return f"observation.images.{camera_name}"


def _worker_init(converter_class: type, init_kwargs: Dict[str, Any]) -> None:
    """多进程 worker 初始化：创建 converter 实例（每个 worker 只执行一次）"""
    global _worker_converter
    thread_count = _configure_worker_thread_environment()
    torch.set_num_threads(thread_count)
    try:
        torch.set_num_interop_threads(thread_count)
    except RuntimeError:
        # PyTorch only allows this setting before inter-op work starts. A fresh
        # spawn worker normally takes the branch above; keep initialization
        # robust if another import has already initialized the inter-op pool.
        pass
    cv2.setNumThreads(thread_count)
    _worker_converter = converter_class(**init_kwargs)


def _convert_episode_worker(args: tuple) -> tuple:
    """多进程 worker：转换单个 episode，在 Worker 内直接写入视频，避免 IPC 传输大数组。
    返回 (episode_info, converted_data, temp_video_path, error)"""
    episode_info: Dict
    task_id: str
    episode_info, task_id = args
    try:
        result = _worker_converter.convert_episode(episode_info, task_id)
        # 在 Worker 内写入视频到临时文件，避免将 images 跨进程传输
        task_output_path = Path(_worker_converter.output_path) / task_id
        images_by_camera = _worker_converter._converted_images_by_camera(result)
        temp_video_paths: Dict[str, Path] = {}
        for camera_name, images in images_by_camera.items():
            video_dir = task_output_path / "videos" / "chunk-000" / _camera_feature_key(camera_name)
            video_dir.mkdir(parents=True, exist_ok=True)
            fd, temp_path_str = tempfile.mkstemp(suffix=".mp4", dir=str(video_dir))
            os.close(fd)
            temp_path = Path(temp_path_str)
            _worker_converter._write_video(images, temp_path)
            temp_video_paths[camera_name] = temp_path
        result.pop("images", None)
        result.pop("images_by_camera", None)
        return (episode_info, task_id, result, temp_video_paths, None)
    except Exception as e:
        return (episode_info, task_id, None, None, e)

try:
    # lerobot 0.4.x 的新导入路径
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    LEROBOT_AVAILABLE = True
except ImportError:
    try:
        # lerobot 0.3.x 的旧导入路径（向后兼容）
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        LEROBOT_AVAILABLE = True
    except ImportError:
        LEROBOT_AVAILABLE = False
        print("警告: lerobot未安装，部分功能不可用")

from .augmentation import DataAugmentation
from .mano_utils import (
    MANOWithTips, 
    create_mano_layer, 
    compute_joints_from_mano_params,
    axis_angle_to_6d,
    JOINT_NAMES_21,
    verify_joint_order
)


def get_default_mano_model_path() -> str:
    """获取默认的 MANO 模型路径
    
    路径结构：项目根目录/../weights/MANO
    - 项目根目录: Dex/dataset/converter 的上级目录
    - MANO 模型位于 Dex 同级的 weights/MANO 目录下
    
    Returns:
        MANO 模型目录的绝对路径
    """
    # 当前文件位于 Dex/dataset/converter/base_converter.py
    # 需要返回 {workspace}/weights/MANO
    current_file = Path(__file__).resolve()
    # 从 converter -> dataset -> Dex -> workspace
    workspace_root = current_file.parent.parent.parent.parent
    mano_path = workspace_root / "weights" / "MANO"
    return str(mano_path)


class BaseDatasetConverter(ABC):
    """数据集转换器基类
    
    所有具体数据集转换器都应继承此类并实现抽象方法
    
    Args:
        input_path: 原始数据集路径
        output_path: 输出LeRobot格式数据集路径
        apply_camera_alignment: 是否应用相机对齐
        apply_augmentation: 是否应用数据增强
        mano_model_path: MANO模型路径（用于D51→D162转换）
        target_image_size: 目标图像尺寸
        fps: 数据采样帧率
    """
    
    def __init__(
        self,
        input_path: str,
        output_path: str,
        apply_camera_alignment: bool = False,
        apply_augmentation: bool = False,
        mano_model_path: Optional[str] = None,
        target_image_size: int = 224,
        fps: int = 30,
        num_workers: int = 1,
        worker_device: Optional[str] = None,
        parallel_mode: str = "auto",
        start_from_task: Optional[str] = None,
        resume: bool = False,
        create_output_dir: bool = True,
    ):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.apply_camera_alignment = apply_camera_alignment
        self.apply_augmentation = apply_augmentation
        self.mano_model_path = mano_model_path or get_default_mano_model_path()
        self.target_image_size = target_image_size
        self.fps = fps
        self.num_workers = max(1, int(num_workers))
        self.worker_device = worker_device
        self.parallel_mode = self._normalize_parallel_mode(parallel_mode)
        self.start_from_task = start_from_task.strip() if start_from_task else None
        self.resume = bool(resume)
        self.mano_device = (
            torch.device(worker_device)
            if worker_device
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        # 初始化数据增强器
        if self.apply_augmentation:
            self.augmentor = DataAugmentation()
        else:
            self.augmentor = None
        
        # dry-run 只扫描输入，不应要求目标盘可写。
        if create_output_dir:
            self.output_path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _normalize_parallel_mode(parallel_mode: str) -> str:
        """规范化并行模式，兼容少量别名。"""
        mode = (parallel_mode or "auto").strip().lower()
        aliases = {
            "episodes": "global",
            "episode": "global",
            "tasks": "task",
        }
        mode = aliases.get(mode, mode)
        valid_modes = {"auto", "task", "global", "serial"}
        if mode not in valid_modes:
            raise ValueError(
                f"Unsupported parallel_mode={parallel_mode!r}, "
                f"expected one of {sorted(valid_modes)}"
            )
        return mode

    @staticmethod
    def _to_jsonable(value: Any) -> Any:
        """将 metadata 中常见的 numpy / torch / Path 类型转换为 JSON 兼容格式。"""
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, Path):
            return str(value)
        if torch.is_tensor(value):
            return BaseDatasetConverter._to_jsonable(value.detach().cpu().numpy())
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {
                str(k): BaseDatasetConverter._to_jsonable(v)
                for k, v in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [BaseDatasetConverter._to_jsonable(v) for v in value]
        return value

    @staticmethod
    def _normalize_camera_name(camera_name: str) -> str:
        name = str(camera_name).strip()
        if name.startswith("observation.images."):
            name = name.split("observation.images.", 1)[1]
        return name.replace("/", "_").replace(".", "_")

    def _converted_images_by_camera(self, converted: Dict) -> Dict[str, np.ndarray]:
        """Return converted RGB videos keyed by normalized camera names.

        Backward compatibility: old converters return only ``images``. Treat
        that as the standard ``first_person`` camera.
        """
        raw = converted.get("images_by_camera")
        if raw is None:
            raw = {"first_person": converted.get("images", [])}
        images_by_camera: Dict[str, np.ndarray] = {}
        for camera_name, images in dict(raw).items():
            normalized = self._normalize_camera_name(camera_name)
            if not normalized:
                continue
            if images is None:
                continue
            images_np = np.asarray(images)
            if len(images_np) == 0:
                continue
            images_by_camera[normalized] = images_np
        return images_by_camera

    def _resize_images_by_camera(self, images_by_camera: Dict[str, Any]) -> Dict[str, np.ndarray]:
        resized: Dict[str, np.ndarray] = {}
        for camera_name, images in images_by_camera.items():
            images_np = np.asarray(images)
            if (
                images_np.ndim == 4
                and images_np.shape[1] == self.target_image_size
                and images_np.shape[2] == self.target_image_size
            ):
                resized[camera_name] = images_np
            else:
                resized[camera_name] = self._resize_images(images_np)
        return resized

    def _write_converted_videos(
        self,
        task_output_path: Path,
        success_count: int,
        converted: Dict,
        existing_video_paths: Optional[Dict[str, Path] | Path] = None,
    ) -> List[str]:
        """Write or move all camera videos for a converted episode."""
        if isinstance(existing_video_paths, Path):
            existing_paths: Dict[str, Path] = {"first_person": existing_video_paths}
        else:
            existing_paths = dict(existing_video_paths or {})

        if existing_paths:
            camera_names = sorted(existing_paths)
            for camera_name, source_path in existing_paths.items():
                video_path = (
                    task_output_path
                    / "videos"
                    / "chunk-000"
                    / _camera_feature_key(camera_name)
                    / f"file-{success_count:06d}.mp4"
                )
                video_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source_path), str(video_path))
            return camera_names

        images_by_camera = self._converted_images_by_camera(converted)
        for camera_name, images in images_by_camera.items():
            video_path = (
                task_output_path
                / "videos"
                / "chunk-000"
                / _camera_feature_key(camera_name)
                / f"file-{success_count:06d}.mp4"
            )
            self._write_video(images, video_path)
        return sorted(images_by_camera)

    def get_worker_init_kwargs(self) -> Dict[str, Any]:
        """返回用于多进程 worker 创建 converter 的 init 参数（子类可覆盖以添加额外参数）"""
        kwargs: Dict[str, Any] = {
            "input_path": str(self.input_path),
            "output_path": str(self.output_path),
            "apply_camera_alignment": self.apply_camera_alignment,
            "apply_augmentation": self.apply_augmentation,
            "mano_model_path": self.mano_model_path,
            "target_image_size": self.target_image_size,
            "fps": self.fps,
            "num_workers": 1,
        }
        if self.num_workers > 1 and self.worker_device is None:
            kwargs["worker_device"] = "cpu"
        return kwargs

    @abstractmethod
    def identify_tasks(self) -> Dict[str, List[Dict]]:
        """识别任务并分组episodes
        
        Returns:
            Dict[task_id, List[episode_info]]
            每个episode_info包含:
            - episode_id: episode唯一标识
            - data_path: 数据路径
            - metadata: 元数据字典
        """
        raise NotImplementedError
    
    @abstractmethod
    def load_episode_data(self, episode_info: Dict) -> Dict:
        """加载单个episode的原始数据
        
        Args:
            episode_info: episode信息字典
        
        Returns:
            episode_data: 包含以下字段的字典
            - images: List[np.ndarray] 图像序列（短边对齐+中心裁剪至 target_image_size×target_image_size）
            - mano_data: Dict MANO数据（需要包含双手信息）
            - valid_mask: np.ndarray [T, 2] 双手有效性
            - timestamp: np.ndarray [T] 时间戳
        """
        raise NotImplementedError
    
    @abstractmethod
    def convert_to_mano_d162(self, mano_data: Dict) -> np.ndarray:
        """将原始MANO数据转换为MANO-D162格式
        
        Args:
            mano_data: 原始MANO数据
        
        Returns:
            mano_d162: [T, 324] 双手MANO-D162数据
        """
        raise NotImplementedError
    
    def convert_episode(self, episode_info: Dict, task_id: str) -> Dict:
        """转换单个episode到LeRobot格式
        
        Args:
            episode_info: episode信息
            task_id: 任务ID
        
        Returns:
            converted_data: LeRobot格式的数据字典
        """
        # 1. 加载原始数据
        episode_data = self.load_episode_data(episode_info)

        # 2. 转换为MANO-D162
        mano_d162 = self.convert_to_mano_d162(episode_data['mano_data'])

        # 3. 图像分辨率调整（仅resize，无内参变换）。旧转换器只返回
        # images，新转换器可以返回 images_by_camera。
        raw_images_by_camera = episode_data.get("images_by_camera")
        if raw_images_by_camera is None:
            raw_images_by_camera = {"first_person": episode_data["images"]}
        processed_images_by_camera = self._resize_images_by_camera(raw_images_by_camera)

        # 4. 构建LeRobot格式数据
        camera_lengths = [len(images) for images in processed_images_by_camera.values() if len(images) > 0]
        if not camera_lengths:
            raise ValueError(f"episode {episode_info.get('episode_id')} has no valid camera frames")
        num_frames = min([mano_d162.shape[0], *camera_lengths])
        processed_images_by_camera = {
            camera_name: images[:num_frames]
            for camera_name, images in processed_images_by_camera.items()
            if len(images) >= num_frames
        }
        mano_d162 = mano_d162[:num_frames]
        valid_mask = episode_data.get('valid_mask')
        if valid_mask is None:
            valid_mask = self._infer_valid_mask_from_mano(mano_d162)
        else:
            valid_mask = np.asarray(valid_mask, dtype=np.float32)
            if valid_mask.shape != (num_frames, 324):
                valid_mask = self._infer_valid_mask_from_mano(mano_d162)
        converted_data = {
            'episode_id': episode_info['episode_id'],
            'task_id': task_id,
            'num_frames': num_frames,
            'images': processed_images_by_camera.get("first_person", next(iter(processed_images_by_camera.values()))),
            'images_by_camera': processed_images_by_camera,
            'observation.state': mano_d162.astype(np.float32),
            'valid_mask': valid_mask,
            'timestamp': np.asarray(
                episode_data.get('timestamp', episode_data.get('timestamps', np.arange(num_frames) / self.fps)),
                dtype=np.float32,
            )[:num_frames],
        }

        episode_metadata = {}
        for metadata in (episode_info.get('metadata'), episode_data.get('metadata')):
            if isinstance(metadata, dict):
                episode_metadata.update(self._to_jsonable(metadata))
        if episode_metadata:
            converted_data['episode_metadata'] = episode_metadata

        return converted_data

    @staticmethod
    def _infer_valid_mask_from_mano(mano_d162: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """从 D324 动作向量推断逐 DoF valid_mask。

        约定：无效手会被整块填零（162 维全 0），有效手至少存在一个非零量。
        """
        mano_d162 = np.asarray(mano_d162, dtype=np.float32)
        if mano_d162.ndim != 2 or mano_d162.shape[1] != 324:
            raise ValueError(f"Expected mano_d162 shape [T, 324], got {mano_d162.shape}")

        left_active = np.any(np.abs(mano_d162[:, :162]) > eps, axis=1, keepdims=True).astype(np.float32)
        right_active = np.any(np.abs(mano_d162[:, 162:]) > eps, axis=1, keepdims=True).astype(np.float32)
        return np.concatenate([
            np.repeat(left_active, 162, axis=1),
            np.repeat(right_active, 162, axis=1),
        ], axis=1).astype(np.float32)

    def _resize_images(self, images: np.ndarray) -> np.ndarray:
        """短边对齐 + 中心裁剪：等比缩放使最短边=target_image_size，再中心裁剪 target×target。"""
        if len(images) == 0:
            return images
        target = self.target_image_size
        out = []
        for img in images:
            ih, iw = img.shape[:2]
            if ih == target and iw == target:
                out.append(img)
                continue
            short_side = min(ih, iw)
            scale = target / short_side
            new_h = int(round(ih * scale))
            new_w = int(round(iw * scale))
            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            nh, nw = resized.shape[:2]
            top = (nh - target) // 2
            left = (nw - target) // 2
            cropped = resized[top : top + target, left : left + target]
            out.append(cropped)
        return np.array(out)
    
    def create_lerobot_dataset(
        self,
        task_output_path: Path,
        episodes: List[Dict],
        task_id: str,
        task_name: str = None
    ):
        """为一个任务创建LeRobot格式数据集
        
        Args:
            task_output_path: 任务输出路径
            episodes: episode列表
            task_id: 任务ID
            task_name: 任务名称（可选）
        """
        task_output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'='*60}")
        print(f"创建任务数据集: {task_id}")
        print(f"  输出路径: {task_output_path}")
        print(f"  Episodes数: {len(episodes)}")
        print(f"  Workers数: {self.num_workers}")
        print(f"{'='*60}")
        
        if not LEROBOT_AVAILABLE:
            print("警告: lerobot未安装，将使用简化版转换")
            self._create_simple_dataset(task_output_path, episodes, task_id, task_name)
            return
        
        # 使用LeRobot标准API创建数据集
        # 这里需要实现具体的LeRobot数据集创建逻辑
        # 暂时使用简化版本
        self._create_simple_dataset(task_output_path, episodes, task_id, task_name)

    @staticmethod
    def _new_parquet_buffer() -> Dict[str, list]:
        """创建一个空的 parquet 写入缓冲区。"""
        return {
            'episode_index': [],
            'frame_index': [],
            'timestamp': [],
            'observation.state': [],
            'observation.state_valid_mask': [],
            'valid_mask': [],
            'action': [],
            'action_valid_mask': [],
        }

    @staticmethod
    def _success_marker_path(task_output_path: Path) -> Path:
        """返回任务完成标记文件路径。"""
        return task_output_path / "meta" / "_SUCCESS.json"

    @staticmethod
    def _legacy_task_completion_files(task_output_path: Path) -> List[Path]:
        """旧版本任务输出的关键文件列表。"""
        return [
            task_output_path / "meta" / "info.json",
            task_output_path / "meta" / "stats.json",
            task_output_path / "meta" / "episodes.jsonl",
            task_output_path / "data" / "chunk-000" / "file-000.parquet",
        ]

    def _task_is_completed(self, task_output_path: Path) -> bool:
        """判断任务是否已经完整转换完成。"""
        if self._success_marker_path(task_output_path).exists():
            return True
        legacy_files = self._legacy_task_completion_files(task_output_path)
        return all(path.exists() for path in legacy_files)

    def _write_task_success_marker(self, task_state: Dict[str, Any]) -> None:
        """写入任务完成标记，供 resume 模式快速跳过。"""
        marker_path = self._success_marker_path(task_state["task_output_path"])
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "task_id": task_state["task_id"],
            "task_name": task_state["task_name"],
            "expected_episodes": task_state["expected_episodes"],
            "success_episodes": task_state["success_count"],
            "completed_at": datetime.now().isoformat(timespec="seconds"),
        }
        with open(marker_path, "w") as f:
            json.dump(payload, f, indent=2)

    def _prepare_task_output(self, task_output_path: Path, task_id: str) -> bool:
        """为任务输出目录做准备。

        Returns:
            True 代表需要执行转换；False 代表应直接跳过。
        """
        if self.resume and self._task_is_completed(task_output_path):
            print(f"跳过已完成任务: {task_id}")
            return False

        if task_output_path.exists():
            if self.resume:
                print(f"发现未完成任务输出，准备重跑: {task_id}")
            else:
                print(f"清理已有任务输出，准备重跑: {task_id}")
            shutil.rmtree(task_output_path)

        return True

    def _resolve_start_task(self, tasks: Dict[str, List[Dict]]) -> Dict[str, List[Dict]]:
        """按 start_from_task 过滤任务，支持精确匹配或唯一子串匹配。"""
        if not self.start_from_task:
            return tasks

        task_ids = list(tasks.keys())
        if not task_ids:
            return tasks

        if self.start_from_task in tasks:
            start_index = task_ids.index(self.start_from_task)
            matched_task_id = self.start_from_task
        else:
            partial_matches = [task_id for task_id in task_ids if self.start_from_task in task_id]
            if len(partial_matches) == 1:
                matched_task_id = partial_matches[0]
                start_index = task_ids.index(matched_task_id)
            elif len(partial_matches) > 1:
                preview = ", ".join(partial_matches[:10])
                raise ValueError(
                    f"start_from_task={self.start_from_task!r} 匹配到多个任务，请使用更精确的 task_id。"
                    f" 候选包括: {preview}"
                )
            else:
                preview = ", ".join(task_ids[:10])
                raise ValueError(
                    f"未找到 start_from_task={self.start_from_task!r}。"
                    f" 当前任务示例: {preview}"
                )

        print(f"从任务开始转换: {matched_task_id}")
        filtered_items = list(tasks.items())[start_index:]
        return dict(filtered_items)

    def _init_task_state(
        self,
        task_output_path: Path,
        task_id: str,
        task_name: Optional[str],
        expected_episodes: int,
    ) -> Dict[str, Any]:
        """初始化单个任务的数据聚合状态。"""
        return {
            "task_output_path": task_output_path,
            "task_id": task_id,
            "task_name": task_name or task_id,
            "expected_episodes": expected_episodes,
            "completed_count": 0,
            "success_count": 0,
            "episodes_meta": [],
            "all_states": [],
            "all_actions": [],
            "camera_names": set(),
            "parquet_data": self._new_parquet_buffer(),
        }

    def _process_converted_into_task_state(
        self,
        task_state: Dict[str, Any],
        converted: Dict,
        existing_video_path: Optional[Dict[str, Path] | Path] = None,
    ) -> None:
        """将一个已转换的 episode 聚合进对应 task 的缓冲区。"""
        task_output_path: Path = task_state["task_output_path"]
        success_count = task_state["success_count"]
        num_frames = converted["num_frames"]
        episode_cameras = self._write_converted_videos(
            task_output_path,
            success_count,
            converted,
            existing_video_path,
        )
        task_state["camera_names"].update(episode_cameras)

        states: np.ndarray = np.asarray(converted['observation.state'], dtype=np.float32)
        if states.ndim != 2:
            print(f"警告: episode {converted['episode_id']} 的 state 维度异常 ({states.shape})，跳过")
            return

        state_valid_mask = np.asarray(
            converted.get('observation.state_valid_mask', converted.get('valid_mask')),
            dtype=np.float32,
        )
        if state_valid_mask.shape != states.shape:
            raise ValueError(
                f"episode {converted['episode_id']} state_valid_mask shape "
                f"{state_valid_mask.shape} != state shape {states.shape}"
            )

        # DexJoCo 等带真实控制目标的数据必须保留 converter 提供的 action。
        # 对没有控制 action 的人体数据保留旧语义：下一帧 state 作为未来轨迹目标。
        explicit_actions = converted.get('action')
        if explicit_actions is None:
            actions = np.concatenate([states[1:], states[-1:]], axis=0)
            action_semantics = 'next_observation_state'
        else:
            actions = np.asarray(explicit_actions, dtype=np.float32)
            action_semantics = str(converted.get('action_semantics', 'explicit_action'))
        if actions.shape != states.shape:
            raise ValueError(
                f"episode {converted['episode_id']} action shape {actions.shape} "
                f"!= state shape {states.shape}"
            )
        action_valid_mask = np.asarray(
            converted.get('action_valid_mask', state_valid_mask),
            dtype=np.float32,
        )
        if action_valid_mask.shape != actions.shape:
            raise ValueError(
                f"episode {converted['episode_id']} action_valid_mask shape "
                f"{action_valid_mask.shape} != action shape {actions.shape}"
            )

        parquet_data = task_state["parquet_data"]
        for frame_idx in range(num_frames):
            parquet_data['episode_index'].append(success_count)
            parquet_data['frame_index'].append(frame_idx)
            parquet_data['timestamp'].append(converted['timestamp'][frame_idx])
            parquet_data['observation.state'].append(states[frame_idx])
            parquet_data['observation.state_valid_mask'].append(state_valid_mask[frame_idx])
            # valid_mask 作为旧 loader 的兼容别名，语义固定为 state mask。
            parquet_data['valid_mask'].append(state_valid_mask[frame_idx])
            parquet_data['action'].append(actions[frame_idx])
            parquet_data['action_valid_mask'].append(action_valid_mask[frame_idx])

        task_state["all_states"].append(states)
        task_state["all_actions"].append(actions)
        episode_meta = {
            'episode_index': success_count,
            'episode_id': converted['episode_id'],
            'num_frames': num_frames,
            'task_id': task_state["task_id"],
            'camera_names': episode_cameras,
            'action_semantics': action_semantics,
        }
        if converted.get('episode_metadata'):
            episode_meta['episode_metadata'] = converted['episode_metadata']
        task_state["episodes_meta"].append(episode_meta)
        task_state["success_count"] += 1

    def _finalize_task_state(self, task_state: Dict[str, Any]) -> None:
        """将 task 聚合缓冲区落盘为 LeRobot 数据集。"""
        import pyarrow as pa
        import pyarrow.parquet as pq

        task_output_path: Path = task_state["task_output_path"]
        task_id: str = task_state["task_id"]

        if task_state["success_count"] == 0:
            print(f"⚠️ 任务 {task_id} 没有成功转换的episodes")
            return

        (task_output_path / "meta").mkdir(parents=True, exist_ok=True)
        (task_output_path / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        camera_names = sorted(task_state.get("camera_names") or {"first_person"})
        for camera_name in camera_names:
            (task_output_path / "videos" / "chunk-000" / _camera_feature_key(camera_name)).mkdir(parents=True, exist_ok=True)

        print(f"  写入数据文件: {task_id} ...")
        parquet_path = task_output_path / "data" / "chunk-000" / "file-000.parquet"
        parquet_data = task_state["parquet_data"]
        table = pa.table({
            'episode_index': pa.array(parquet_data['episode_index'], type=pa.int64()),
            'frame_index': pa.array(parquet_data['frame_index'], type=pa.int64()),
            'timestamp': pa.array(parquet_data['timestamp'], type=pa.float32()),
            'observation.state': pa.array([x.tolist() for x in parquet_data['observation.state']], type=pa.list_(pa.float32())),
            'observation.state_valid_mask': pa.array([x.tolist() for x in parquet_data['observation.state_valid_mask']], type=pa.list_(pa.float32())),
            'valid_mask': pa.array([x.tolist() for x in parquet_data['valid_mask']], type=pa.list_(pa.float32())),
            'action': pa.array([x.tolist() for x in parquet_data['action']], type=pa.list_(pa.float32())),
            'action_valid_mask': pa.array([x.tolist() for x in parquet_data['action_valid_mask']], type=pa.list_(pa.float32())),
        })
        pq.write_table(table, parquet_path)

        print(f"  计算统计信息: {task_id} ...")
        all_states_np = np.concatenate(task_state["all_states"], axis=0)
        all_actions_np = np.concatenate(task_state["all_actions"], axis=0)
        stats = {
            "observation.state": {
                "mean": all_states_np.mean(axis=0).tolist(),
                "std": all_states_np.std(axis=0).tolist(),
                "min": all_states_np.min(axis=0).tolist(),
                "max": all_states_np.max(axis=0).tolist()
            },
            "action": {
                "mean": all_actions_np.mean(axis=0).tolist(),
                "std": all_actions_np.std(axis=0).tolist(),
                "min": all_actions_np.min(axis=0).tolist(),
                "max": all_actions_np.max(axis=0).tolist()
            }
        }

        all_data_meta = [
            {'episode_id': m['episode_id'], 'num_frames': m['num_frames']}
            for m in task_state["episodes_meta"]
        ]

        print(f"  保存元数据: {task_id} ...")
        self._save_metadata(
            task_output_path,
            task_id,
            task_state["task_name"],
            all_data_meta,
            task_state["episodes_meta"],
            stats,
            camera_names=camera_names,
        )
        if task_state["success_count"] == task_state["expected_episodes"]:
            self._write_task_success_marker(task_state)
        else:
            print(
                f"警告: 任务 {task_id} 仅成功转换 {task_state['success_count']}/"
                f"{task_state['expected_episodes']} 个 episodes，不写入完成标记"
            )
        print(f"✅ 任务 {task_id} 转换完成: {task_state['success_count']} episodes")
    
    def _create_simple_dataset(
        self,
        task_output_path: Path,
        episodes: List[Dict],
        task_id: str,
        task_name: str = None
    ):
        """创建简化版LeRobot格式数据集（不依赖lerobot库）"""
        task_state = self._init_task_state(
            task_output_path=task_output_path,
            task_id=task_id,
            task_name=task_name,
            expected_episodes=len(episodes),
        )

        if self.num_workers <= 1:
            for episode_info in tqdm(episodes, desc=f"转换 {task_id}"):
                try:
                    converted = self.convert_episode(episode_info, task_id)
                except Exception as e:
                    print(f"警告: 转换episode {episode_info.get('episode_id')} 失败: {e}")
                    import traceback
                    traceback.print_exc()
                    task_state["completed_count"] += 1
                    continue
                self._process_converted_into_task_state(task_state, converted)
                task_state["completed_count"] += 1
                converted.pop('images', None)  # 释放图像内存
                converted.pop('images_by_camera', None)
        else:
            _configure_worker_thread_environment()
            try:
                multiprocessing.set_start_method("spawn")
            except RuntimeError:
                pass
            init_kwargs = self.get_worker_init_kwargs()
            tasks = [(ep_info, task_id) for ep_info in episodes]
            with ProcessPoolExecutor(
                max_workers=self.num_workers,
                initializer=_worker_init,
                initargs=(self.__class__, init_kwargs),
            ) as executor:
                futures = {executor.submit(_convert_episode_worker, t): t for t in tasks}
                for future in tqdm(as_completed(futures), total=len(futures), desc=f"转换 {task_id}"):
                    episode_info, _, converted, temp_video_paths, err = future.result()
                    task_state["completed_count"] += 1
                    if err is not None:
                        print(f"警告: 转换episode {episode_info.get('episode_id')} 失败: {err}")
                        import traceback
                        traceback.print_exc()
                        continue
                    self._process_converted_into_task_state(
                        task_state,
                        converted,
                        existing_video_path=temp_video_paths,
                    )

        self._finalize_task_state(task_state)
    
    def _write_episodes_data(self, task_output_path: Path, all_data: List[Dict]):
        """写入episodes的视频和parquet数据"""
        import pyarrow as pa
        import pyarrow.parquet as pq
        
        # 准备parquet数据
        parquet_data = {
            'episode_index': [],
            'frame_index': [],
            'timestamp': [],
            'observation.state': [],
            'observation.state_valid_mask': [],
            'valid_mask': [],
            'action': [],
            'action_valid_mask': [],
        }
        
        for ep_data in all_data:
            ep_idx = ep_data['episode_index']
            num_frames = ep_data['num_frames']
            
            # 写入视频
            images_by_camera = self._converted_images_by_camera(ep_data)
            for camera_name, images in images_by_camera.items():
                video_path = task_output_path / "videos" / "chunk-000" / _camera_feature_key(camera_name) / f"file-{ep_idx:06d}.mp4"
                self._write_video(images, video_path)
            
            states = np.asarray(ep_data['observation.state'], dtype=np.float32)
            state_mask = np.asarray(
                ep_data.get('observation.state_valid_mask', ep_data['valid_mask']),
                dtype=np.float32,
            )
            explicit_action = ep_data.get('action')
            actions = (
                np.asarray(explicit_action, dtype=np.float32)
                if explicit_action is not None
                else np.concatenate([states[1:], states[-1:]], axis=0)
            )
            action_mask = np.asarray(ep_data.get('action_valid_mask', state_mask), dtype=np.float32)

            # 准备parquet数据
            for frame_idx in range(num_frames):
                parquet_data['episode_index'].append(ep_idx)
                parquet_data['frame_index'].append(frame_idx)
                parquet_data['timestamp'].append(ep_data['timestamp'][frame_idx])
                parquet_data['observation.state'].append(states[frame_idx])
                parquet_data['observation.state_valid_mask'].append(state_mask[frame_idx])
                parquet_data['valid_mask'].append(state_mask[frame_idx])
                parquet_data['action'].append(actions[frame_idx])
                parquet_data['action_valid_mask'].append(action_mask[frame_idx])
        
        # 写入parquet文件
        parquet_path = task_output_path / "data" / "chunk-000" / "file-000.parquet"
        table = pa.table({
            'episode_index': pa.array(parquet_data['episode_index'], type=pa.int64()),
            'frame_index': pa.array(parquet_data['frame_index'], type=pa.int64()),
            'timestamp': pa.array(parquet_data['timestamp'], type=pa.float32()),
            'observation.state': pa.array([x.tolist() for x in parquet_data['observation.state']], type=pa.list_(pa.float32())),
            'observation.state_valid_mask': pa.array([x.tolist() for x in parquet_data['observation.state_valid_mask']], type=pa.list_(pa.float32())),
            'valid_mask': pa.array([x.tolist() for x in parquet_data['valid_mask']], type=pa.list_(pa.float32())),
            'action': pa.array([x.tolist() for x in parquet_data['action']], type=pa.list_(pa.float32())),
            'action_valid_mask': pa.array([x.tolist() for x in parquet_data['action_valid_mask']], type=pa.list_(pa.float32())),
        })
        pq.write_table(table, parquet_path)
    
    def _write_video(self, images: list, video_path: Path):
        """将图像序列写入MP4视频（H.264编码，GOP=2）"""
        if len(images) == 0:
            return
        
        # 确保目录存在
        video_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 获取图像尺寸
        if isinstance(images[0], np.ndarray):
            h, w = images[0].shape[:2]
        else:
            h, w = images[0].size[::-1]
        
        # 创建视频写入器（H.264编码，GOP=2）
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(video_path), fourcc, self.fps, (w, h))
        
        # 写入帧
        for img in images:
            if isinstance(img, np.ndarray):
                # 确保是BGR格式（OpenCV要求）
                if img.shape[2] == 3:
                    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                else:
                    img_bgr = img
                out.write(img_bgr)
        
        out.release()
    
    def _compute_stats(self, all_data: List[Dict]) -> Dict:
        """计算数据集统计信息"""
        # state 与 action 的物理语义不同，必须独立统计。
        all_states = []
        all_actions = []
        for ep_data in all_data:
            all_states.append(ep_data['observation.state'])
            all_actions.append(ep_data['action'])
        
        all_states = np.concatenate(all_states, axis=0)  # [total_frames, 324]
        all_actions = np.concatenate(all_actions, axis=0)  # [total_frames, 324]
        
        # 计算统计量
        stats = {
            "observation.state": {
                "mean": all_states.mean(axis=0).tolist(),
                "std": all_states.std(axis=0).tolist(),
                "min": all_states.min(axis=0).tolist(),
                "max": all_states.max(axis=0).tolist()
            },
            "action": {
                "mean": all_actions.mean(axis=0).tolist(),
                "std": all_actions.std(axis=0).tolist(),
                "min": all_actions.min(axis=0).tolist(),
                "max": all_actions.max(axis=0).tolist()
            }
        }
        
        return stats
    
    def _save_metadata(
        self,
        task_output_path: Path,
        task_id: str,
        task_name: str,
        all_data: List[Dict],
        episodes_meta: List[Dict],
        stats: Dict,
        camera_names: Optional[List[str]] = None,
    ):
        """保存元数据文件"""
        camera_names = list(camera_names or ["first_person"])
        feature_map = {
            "observation.state": {"dtype": "float32", "shape": [324]},
            "observation.state_valid_mask": {"dtype": "float32", "shape": [324]},
            "valid_mask": {"dtype": "float32", "shape": [324]},
            "action": {"dtype": "float32", "shape": [324]},
            "action_valid_mask": {"dtype": "float32", "shape": [324]},
            "episode_index": {"dtype": "int64"},
            "frame_index": {"dtype": "int64"},
            "timestamp": {"dtype": "float32"},
        }
        for camera_name in camera_names:
            feature_map[_camera_feature_key(camera_name)] = {
                "dtype": "video",
                "shape": [3, int(self.target_image_size), int(self.target_image_size)],
            }

        # 1. info.json
        info = {
            "task_id": task_id,
            "task_name": task_name or task_id,
            "num_episodes": len(all_data),
            "total_frames": sum(ep['num_frames'] for ep in all_data),
            "fps": self.fps,
            "camera_names": camera_names,
            "features": feature_map,
            "data_schema": "d324_state_action_v2",
            "camera_alignment": {"enabled": False, "method": "none"}
        }
        
        with open(task_output_path / "meta" / "info.json", 'w') as f:
            json.dump(info, f, indent=2)
        
        # 2. stats.json
        with open(task_output_path / "meta" / "stats.json", 'w') as f:
            json.dump(stats, f, indent=2)
        
        # 3. episodes.jsonl
        with open(task_output_path / "meta" / "episodes.jsonl", 'w') as f:
            for ep_meta in episodes_meta:
                f.write(json.dumps(ep_meta) + '\n')
    
    def save_dataset_meta(self, tasks: Dict[str, List[Dict]]):
        """保存数据集级元数据
        
        Args:
            tasks: 任务字典 {task_id: episodes}
        """
        meta = {
            "dataset_name": self.input_path.name,
            "version": "2.0",
            "task_list": [
                {
                    "task_id": task_id,
                    "num_episodes": len(episodes)
                }
                for task_id, episodes in tasks.items()
            ],
            "total_episodes": sum(len(eps) for eps in tasks.values()),
            "conversion_info": {
                "apply_augmentation": self.apply_augmentation,
                "target_image_size": self.target_image_size,
                "fps": self.fps,
                "parallel_mode": self.parallel_mode,
                "start_from_task": self.start_from_task,
                "resume": self.resume,
            }
        }
        
        meta_path = self.output_path / "dataset_meta.json"
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        
        print(f"\n✅ 数据集元数据已保存: {meta_path}")
        print(f"   总任务数: {len(tasks)}")
        print(f"   总Episodes数: {meta['total_episodes']}")

    def _resolve_parallel_mode(self, tasks: Dict[str, List[Dict]]) -> str:
        """根据任务分布选择实际使用的并行模式。"""
        if self.parallel_mode != "auto":
            return self.parallel_mode

        nonempty_task_count = sum(1 for episodes in tasks.values() if episodes)
        if self.num_workers <= 1:
            return "serial"
        if nonempty_task_count <= 1:
            return "task"
        return "global"

    def _convert_tasks_global_parallel(self, tasks: Dict[str, List[Dict]]) -> None:
        """跨 task 全局并行调度 episode，优先提升多小任务场景的 CPU 利用率。"""
        nonempty_items = []
        for task_id, episodes in tasks.items():
            if not episodes:
                continue
            task_output_path = self.output_path / task_id
            if not self._prepare_task_output(task_output_path, task_id):
                continue
            nonempty_items.append((task_id, episodes))
        if not nonempty_items:
            return

        total_episodes = sum(len(episodes) for _, episodes in nonempty_items)
        worker_thread_count = _configure_worker_thread_environment()
        print(
            f"使用全局并行调度: {len(nonempty_items)} 个任务, "
            f"{total_episodes} 个 episodes, {self.num_workers} 个 workers"
        )
        print(f"每个 worker 内部计算线程: {worker_thread_count}")

        task_states: Dict[str, Dict[str, Any]] = {
            task_id: self._init_task_state(
                task_output_path=self.output_path / task_id,
                task_id=task_id,
                task_name=task_id.replace('_', ' ').title(),
                expected_episodes=len(episodes),
            )
            for task_id, episodes in nonempty_items
        }

        try:
            multiprocessing.set_start_method("spawn")
        except RuntimeError:
            pass

        init_kwargs = self.get_worker_init_kwargs()
        jobs = [
            (episode_info, task_id)
            for task_id, episodes in nonempty_items
            for episode_info in episodes
        ]

        with ProcessPoolExecutor(
            max_workers=self.num_workers,
            initializer=_worker_init,
            initargs=(self.__class__, init_kwargs),
        ) as executor:
            futures = {executor.submit(_convert_episode_worker, job): job for job in jobs}
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"转换 {self.input_path.name}"):
                try:
                    episode_info, task_id, converted, temp_video_paths, err = future.result()
                except BrokenProcessPool as exc:
                    failed_episode_info, failed_task_id = futures.get(future, ({}, "unknown"))
                    raise RuntimeError(
                        "Worker 进程被系统提前终止，常见原因是内存不足、视频解码器 native 崩溃，"
                        "或并发过高。DexJoCo 全量转换时请优先降低 num_workers/parquet_cache_size，"
                        f"当前 workers={self.num_workers}。最近调度的任务: {failed_task_id}, "
                        f"episode={failed_episode_info.get('episode_id', 'unknown')}"
                    ) from exc
                task_state = task_states[task_id]
                task_state["completed_count"] += 1
                if err is not None:
                    print(f"警告: 转换episode {episode_info.get('episode_id')} 失败: {err}")
                    import traceback
                    traceback.print_exc()
                else:
                    self._process_converted_into_task_state(
                        task_state,
                        converted,
                        existing_video_path=temp_video_paths,
                    )

                if task_state["completed_count"] >= task_state["expected_episodes"]:
                    self._finalize_task_state(task_state)
                    del task_states[task_id]

        for task_id, task_state in list(task_states.items()):
            self._finalize_task_state(task_state)
            del task_states[task_id]
    
    def convert_dataset(self):
        """转换整个数据集"""
        print(f"\n{'='*70}")
        print(f"开始转换数据集: {self.input_path.name}")
        print(f"{'='*70}")
        print(f"输入路径: {self.input_path}")
        print(f"输出路径: {self.output_path}")
        print(f"仅分辨率调整+动作提取（无内参变换）")
        print(f"数据增强: {'是' if self.apply_augmentation else '否'}")
        
        # 1. 识别任务分组
        print("\n步骤1: 识别任务...")
        tasks = self.identify_tasks()
        tasks = self._resolve_start_task(tasks)
        print(f"✅ 发现 {len(tasks)} 个任务")
        for task_id, episodes in tasks.items():
            print(f"   - {task_id}: {len(episodes)} episodes")
        
        # 2. 为每个任务创建LeRobot数据集
        print("\n步骤2: 转换各任务数据集...")
        resolved_parallel_mode = self._resolve_parallel_mode(tasks)
        print(f"并行模式: {resolved_parallel_mode} (requested={self.parallel_mode}, workers={self.num_workers})")
        if resolved_parallel_mode == "global":
            self._convert_tasks_global_parallel(tasks)
        else:
            original_num_workers = self.num_workers
            if resolved_parallel_mode == "serial":
                self.num_workers = 1
            try:
                for task_id, episodes in tasks.items():
                    if not episodes:
                        print(f"⚠️ 跳过空任务: {task_id}")
                        continue

                    task_output = self.output_path / task_id
                    if not self._prepare_task_output(task_output, task_id):
                        continue
                    self.create_lerobot_dataset(
                        task_output,
                        episodes,
                        task_id,
                        task_name=task_id.replace('_', ' ').title()
                    )
            finally:
                self.num_workers = original_num_workers
        
        # 3. 保存数据集级元数据
        print("\n步骤3: 保存数据集元数据...")
        self.save_dataset_meta(tasks)
        
        print(f"\n{'='*70}")
        print(f"✅ 数据集转换完成: {self.input_path.name}")
        print(f"{'='*70}")
