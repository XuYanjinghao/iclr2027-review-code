"""
DexJoCo Allegro Hand dataset converter.

This converter reads the DexJoCo LeRobot v3 task folders and writes the
project's simplified task-level LeRobot format with MANO-D324-compatible
state/action vectors. Allegro geometry is reconstructed with MuJoCo FK.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

from .base_converter import BaseDatasetConverter, _camera_feature_key
from .mano_utils import axis_angle_to_6d


MENAGERIE_RAW_BASE = (
    "https://raw.githubusercontent.com/google-deepmind/"
    "mujoco_menagerie/main/wonik_allegro"
)

ALLEGRO_MODEL_FILES = [
    "CHANGELOG.md",
    "LICENSE",
    "README.md",
    "left_hand.xml",
    "right_hand.xml",
]

ALLEGRO_ASSET_FILES = [
    "base_link.stl",
    "base_link_left.stl",
    "link_0.0.stl",
    "link_1.0.stl",
    "link_12.0_left.stl",
    "link_12.0_right.stl",
    "link_13.0.stl",
    "link_14.0.stl",
    "link_15.0.stl",
    "link_15.0_tip.stl",
    "link_2.0.stl",
    "link_3.0.stl",
    "link_3.0_tip.stl",
    "link_4.0.stl",
]

SOURCE_SUBSETS = [
    "dexjoco_lerobot_datasets",
    "dexjoco_lerobot_datasets_rand_full",
]

FINGER_PREFIXES = {
    "index": "ff",
    "middle": "mf",
    "ring": "rf",
    "thumb": "th",
}

# D162 hand_pose_6d order from docs/数据格式与转换方法.md:
# Index, Middle, Pinky, Ring, Thumb; each has MCP/PIP/DIP.
D162_FINGER_SLOT = {
    "index": 0,
    "middle": 3,
    "pinky": 6,
    "ring": 9,
    "thumb": 12,
}

FINGER_QPOS_SLICES = {
    "index": slice(0, 4),
    "middle": slice(4, 8),
    "ring": slice(8, 12),
    "thumb": slice(12, 16),
}

FINGERTIP_OFFSETS = {
    "ff_tip": np.array([0.0, 0.0, 0.0267], dtype=np.float64),
    "mf_tip": np.array([0.0, 0.0, 0.0267], dtype=np.float64),
    "rf_tip": np.array([0.0, 0.0, 0.0267], dtype=np.float64),
    "th_tip": np.array([0.0, 0.0, 0.0423], dtype=np.float64),
}

DEXJOCO_REPRESENTATION = "dexjoco_allegro_fk_d324_v3"
DEXJOCO_ACTION_SEMANTICS = "dexjoco_control_target_d324"
SINGLE_STATE_LAYOUT = "[tcp_pos_3,tcp_quat_wxyz_4,allegro_qpos_16]"
SINGLE_ACTION_LAYOUT = "[tcp_target_pos_3,tcp_target_rotvec_3,allegro_qpos_target_16]"
BIMANUAL_STATE_LAYOUT = (
    "[right_tcp_pose_7,left_tcp_pose_7,right_allegro_qpos_16,"
    "left_allegro_qpos_16]"
)
BIMANUAL_ACTION_LAYOUT = "[right_raw22,left_raw22]"

# Fixed transform used by the DexJoCo robot XMLs, expressed in the
# attachment_site frame (the recorded/controlled TCP).  The site itself has a
# 180-degree Z rotation relative to its parent body, so these values must not be
# copied directly from the allegro_palm body's parent-relative pos/quat.
TCP_TO_ALLEGRO_PALM_POSITION = np.asarray(
    [0.05, 0.0, 0.03], dtype=np.float32
)
TCP_TO_ALLEGRO_PALM_QUAT_WXYZ = np.asarray(
    [0.0, np.sqrt(0.5), 0.0, np.sqrt(0.5)], dtype=np.float32
)


@dataclass(frozen=True)
class ParsedHandFrame:
    wrist_pos: np.ndarray
    wrist_quat_wxyz: np.ndarray
    qpos: np.ndarray


class AllegroFK:
    """Small MuJoCo FK wrapper for official Wonik Allegro MJCF models."""

    def __init__(self, model_dir: Path, hand: str):
        try:
            import mujoco
        except ImportError as exc:
            raise ImportError("mujoco is required for DexJoCo Allegro FK") from exc

        if hand not in {"left", "right"}:
            raise ValueError(f"hand must be 'left' or 'right', got {hand!r}")

        self.mujoco = mujoco
        self.hand = hand
        self.model_path = Path(model_dir) / f"{hand}_hand.xml"
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Missing Allegro {hand} model: {self.model_path}. "
                "Run convert_dexjoco.py with --download_allegro_model first."
            )

        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self._joint_qpos_addr = {
            joint_name: int(self.model.jnt_qposadr[self._joint_id(joint_name)])
            for joint_name in self._joint_names()
        }
        self._joint_axes = {
            joint_name: np.array(self.model.jnt_axis[self._joint_id(joint_name)], dtype=np.float32)
            for joint_name in self._joint_names()
        }
        self._body_ids = {
            body_name: self._body_id(body_name)
            for body_name in self._keypoint_body_names()
        }
        self._palm_body_id = self._body_id("palm")

    @staticmethod
    def _joint_names() -> List[str]:
        return [
            "ffj0", "ffj1", "ffj2", "ffj3",
            "mfj0", "mfj1", "mfj2", "mfj3",
            "rfj0", "rfj1", "rfj2", "rfj3",
            "thj0", "thj1", "thj2", "thj3",
        ]

    @staticmethod
    def _keypoint_body_names() -> List[str]:
        names = ["palm"]
        for prefix in ["th", "ff", "mf", "rf"]:
            names.extend([
                f"{prefix}_base",
                f"{prefix}_proximal",
                f"{prefix}_medial",
                f"{prefix}_distal",
                f"{prefix}_tip",
            ])
        return names

    def _joint_id(self, name: str) -> int:
        joint_id = self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise KeyError(f"Joint {name!r} not found in {self.model_path}")
        return joint_id

    def _body_id(self, name: str) -> int:
        body_id = self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise KeyError(f"Body {name!r} not found in {self.model_path}")
        return body_id

    def forward(self, frame: ParsedHandFrame) -> np.ndarray:
        """Return D162-order 21 keypoints in world coordinates."""
        qpos = np.asarray(frame.qpos, dtype=np.float64)
        if qpos.shape != (16,):
            raise ValueError(f"Expected Allegro qpos shape (16,), got {qpos.shape}")

        self.data.qpos[:] = 0.0

        # The official model has a static palm body. There is no floating root
        # joint, so we FK in palm-local coordinates and transform by wrist pose.
        for joint_name, value in zip(self._joint_names(), qpos):
            self.data.qpos[self._joint_qpos_addr[joint_name]] = value
        self.mujoco.mj_forward(self.model, self.data)

        palm_pos = np.array(self.data.xpos[self._palm_body_id], dtype=np.float64)
        palm_rot = np.array(self.data.xmat[self._palm_body_id], dtype=np.float64).reshape(3, 3)
        wrist_rot = R.from_quat(_quat_wxyz_to_xyzw(frame.wrist_quat_wxyz)).as_matrix()
        wrist_pos = np.asarray(frame.wrist_pos, dtype=np.float64)

        joints = np.zeros((21, 3), dtype=np.float32)
        joints[0] = wrist_pos.astype(np.float32)
        for dst, body_name, local_offset in [
            (1, "th_base", None), (2, "th_medial", None), (3, "th_distal", None), (4, "th_tip", FINGERTIP_OFFSETS["th_tip"]),
            (5, "ff_base", None), (6, "ff_medial", None), (7, "ff_distal", None), (8, "ff_tip", FINGERTIP_OFFSETS["ff_tip"]),
            (9, "mf_base", None), (10, "mf_medial", None), (11, "mf_distal", None), (12, "mf_tip", FINGERTIP_OFFSETS["mf_tip"]),
            (13, "rf_base", None), (14, "rf_medial", None), (15, "rf_distal", None), (16, "rf_tip", FINGERTIP_OFFSETS["rf_tip"]),
        ]:
            body_id = self._body_ids[body_name]
            local_pos = np.array(self.data.xpos[body_id], dtype=np.float64)
            if local_offset is not None:
                body_rot = np.array(self.data.xmat[body_id], dtype=np.float64).reshape(3, 3)
                local_pos = local_pos + body_rot @ local_offset
            palm_local = palm_rot.T @ (local_pos - palm_pos)
            joints[dst] = (wrist_pos + wrist_rot @ palm_local).astype(np.float32)

        # Pinky keypoints stay zero: Allegro has no fifth finger in this mapping.
        return joints

    def finger_rot6d(self, qpos: np.ndarray) -> np.ndarray:
        """Map Allegro 4DoF/finger to D162 hand_pose_6d with merged MCP."""
        qpos = np.asarray(qpos, dtype=np.float32)
        hand_pose = np.zeros(90, dtype=np.float32)
        for finger, q_slice in FINGER_QPOS_SLICES.items():
            prefix = FINGER_PREFIXES[finger]
            q = qpos[q_slice]
            slot = D162_FINGER_SLOT[finger]

            mcp_rot = self._local_joint_rotation(prefix, [0, 1], q[:2])
            pip_rot = self._local_joint_rotation(prefix, [2], q[2:3])
            dip_rot = self._local_joint_rotation(prefix, [3], q[3:4])

            hand_pose[slot * 6:(slot + 1) * 6] = mcp_rot
            hand_pose[(slot + 1) * 6:(slot + 2) * 6] = pip_rot
            hand_pose[(slot + 2) * 6:(slot + 3) * 6] = dip_rot
        return hand_pose

    def _local_joint_rotation(
        self,
        prefix: str,
        joint_indices: Sequence[int],
        joint_values: Sequence[float],
    ) -> np.ndarray:
        rot = R.identity()
        for idx, value in zip(joint_indices, joint_values):
            joint_name = f"{prefix}j{idx}"
            axis = self._joint_axes[joint_name]
            rot = rot * R.from_rotvec(axis * float(value))
        mat = rot.as_matrix().astype(np.float32)
        return mat[:, :2].flatten(order="F").astype(np.float32)


class DexJoCoConverter(BaseDatasetConverter):
    """Convert DexJoCo Allegro LeRobot v3 tasks to project D324 format."""

    def __init__(
        self,
        input_path: str,
        output_path: str,
        allegro_model_path: Optional[str] = None,
        subsets: Optional[Sequence[str]] = None,
        max_episodes_per_task: Optional[int] = None,
        max_frames_per_episode: Optional[int] = None,
        task_filter: Optional[Sequence[str]] = None,
        skip_videos: bool = False,
        parquet_cache_size: int = 2,
        **kwargs: Any,
    ):
        super().__init__(input_path=input_path, output_path=output_path, **kwargs)
        self.subsets = list(subsets or SOURCE_SUBSETS)
        self.max_episodes_per_task = max_episodes_per_task
        self.max_frames_per_episode = max_frames_per_episode
        self.task_filter = set(task_filter or [])
        self.skip_videos = bool(skip_videos)
        self.parquet_cache_size = max(0, int(parquet_cache_size))
        self.allegro_model_path = Path(allegro_model_path) if allegro_model_path else default_allegro_model_path()
        self._fk: Dict[str, AllegroFK] = {}
        self._data_table_cache: "OrderedDict[str, pa.Table]" = OrderedDict()

    def get_worker_init_kwargs(self) -> Dict[str, Any]:
        kwargs = super().get_worker_init_kwargs()
        kwargs.update({
            "allegro_model_path": str(self.allegro_model_path),
            "subsets": self.subsets,
            "max_episodes_per_task": self.max_episodes_per_task,
            "max_frames_per_episode": self.max_frames_per_episode,
            "task_filter": sorted(self.task_filter),
            "skip_videos": self.skip_videos,
            "parquet_cache_size": self.parquet_cache_size,
        })
        return kwargs

    def identify_tasks(self) -> Dict[str, List[Dict]]:
        tasks: Dict[str, List[Dict]] = {}
        for subset in self.subsets:
            subset_dir = self.input_path / subset
            if not subset_dir.exists():
                print(f"警告: 源子集不存在，跳过: {subset_dir}")
                continue
            for task_dir in sorted(p for p in subset_dir.iterdir() if p.is_dir()):
                if self.task_filter and task_dir.name not in self.task_filter:
                    continue
                if not (task_dir / "data" / "chunk-000" / "file-000.parquet").exists():
                    continue
                task_id = task_dir.name
                episodes = self._read_task_episodes(subset, task_dir)
                if self.max_episodes_per_task is not None:
                    remaining = max(0, self.max_episodes_per_task - len(tasks.get(task_id, [])))
                    episodes = episodes[:remaining]
                if episodes:
                    tasks.setdefault(task_id, []).extend(episodes)
        return tasks

    def _read_task_episodes(self, subset: str, task_dir: Path) -> List[Dict[str, Any]]:
        episodes_path = task_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
        if not episodes_path.exists():
            raise FileNotFoundError(f"Missing episodes metadata: {episodes_path}")

        task_name = task_dir.name.replace("_", " ").title()
        tasks_path = task_dir / "meta" / "tasks.parquet"
        if tasks_path.exists():
            task_table = pq.read_table(tasks_path)
            if "__index_level_0__" in task_table.column_names and task_table.num_rows:
                task_name = str(task_table["__index_level_0__"][0].as_py())

        info = {}
        info_path = task_dir / "meta" / "info.json"
        if info_path.exists():
            info = json.loads(info_path.read_text())

        ep_table = pq.read_table(episodes_path)
        episodes: List[Dict[str, Any]] = []
        source_kind = "rand_full" if subset.endswith("rand_full") else "standard"
        camera_map = self._select_camera_map(source_kind, task_dir.name, ep_table.column_names)
        primary_camera_key = camera_map.get("first_person") or next(iter(camera_map.values()))
        for row_idx in range(ep_table.num_rows):
            row = {name: ep_table[name][row_idx].as_py() for name in ep_table.column_names}
            source_episode_index = int(row["episode_index"])
            camera_records: Dict[str, Dict[str, Any]] = {}
            for camera_name, source_camera_key in camera_map.items():
                camera_records[camera_name] = {
                    "source_camera_key": source_camera_key,
                    "video_chunk_index": int(row[f"videos/{source_camera_key}/chunk_index"]),
                    "video_file_index": int(row[f"videos/{source_camera_key}/file_index"]),
                    "video_from_timestamp": float(row[f"videos/{source_camera_key}/from_timestamp"]),
                    "video_to_timestamp": float(row[f"videos/{source_camera_key}/to_timestamp"]),
                }
            episodes.append({
                "episode_id": f"{subset}/{task_dir.name}/{source_episode_index:06d}",
                "source_subset": subset,
                "source_kind": source_kind,
                "source_task": task_dir.name,
                "task_name": task_name,
                "task_dir": str(task_dir),
                "camera_key": primary_camera_key,
                "camera_map": camera_map,
                "camera_records": camera_records,
                "fps": float(info.get("fps", self.fps)),
                "source_episode_index": source_episode_index,
                "dataset_from_index": int(row["dataset_from_index"]),
                "dataset_to_index": int(row["dataset_to_index"]),
                "length": int(row["length"]),
                "video_chunk_index": camera_records["first_person"]["video_chunk_index"] if "first_person" in camera_records else next(iter(camera_records.values()))["video_chunk_index"],
                "video_file_index": camera_records["first_person"]["video_file_index"] if "first_person" in camera_records else next(iter(camera_records.values()))["video_file_index"],
                "video_from_timestamp": camera_records["first_person"]["video_from_timestamp"] if "first_person" in camera_records else next(iter(camera_records.values()))["video_from_timestamp"],
                "video_to_timestamp": camera_records["first_person"]["video_to_timestamp"] if "first_person" in camera_records else next(iter(camera_records.values()))["video_to_timestamp"],
                "metadata": {
                    "source_subset": subset,
                    "source_kind": source_kind,
                    "source_task": task_dir.name,
                    "source_episode_index": source_episode_index,
                    "source_camera_key": primary_camera_key,
                    "source_camera_map": camera_map,
                    "source_video_file_index": int(row[f"videos/{primary_camera_key}/file_index"]),
                    "source_dataset_from_index": int(row["dataset_from_index"]),
                    "source_dataset_to_index": int(row["dataset_to_index"]),
                    "representation": DEXJOCO_REPRESENTATION,
                    "action_semantics": DEXJOCO_ACTION_SEMANTICS,
                },
            })
        return episodes

    @staticmethod
    def _available_camera_keys(columns: Iterable[str]) -> set[str]:
        return {
            col.split("/")[1]
            for col in columns
            if col.startswith("videos/") and col.endswith("/file_index")
        }

    @staticmethod
    def _select_camera_key(source_kind: str, task_name: str, columns: Iterable[str]) -> str:
        candidates = []
        if source_kind == "rand_full":
            candidates.append("observation.images.random_camera")
        elif task_name.startswith("bimanual_"):
            candidates.append("observation.images.ego")
        elif task_name == "click_mouse":
            candidates.append("observation.images.ego_right")
        else:
            candidates.append("observation.images.front")

        available = {
            col.split("/")[1]
            for col in columns
            if col.startswith("videos/") and col.endswith("/file_index")
        }
        for key in candidates:
            if key in available:
                return key
        raise KeyError(f"No supported main camera key found. candidates={candidates}, available={sorted(available)}")

    @classmethod
    def _select_camera_map(cls, source_kind: str, task_name: str, columns: Iterable[str]) -> Dict[str, str]:
        available = cls._available_camera_keys(columns)
        primary = cls._select_camera_key(source_kind, task_name, columns)
        mapping: Dict[str, str] = {"first_person": primary}
        used = {primary}

        # DexJoCo 单臂 23/22 维数据固定表示右臂，通用 wrist 相机因此只属于
        # wrist_right。双臂数据若没有明确左右相机，不能猜测或复制其侧别。
        generic_wrist = "observation.images.wrist"
        is_bimanual = task_name.startswith("bimanual_")
        has_right = any(
            key in available
            for key in ("observation.images.wrist_right", "observation.images.right_wrist")
        )
        if generic_wrist in available and generic_wrist != primary and not is_bimanual and not has_right:
            mapping["wrist_right"] = generic_wrist

        slot_candidates = {
            "wrist_left": [
                "observation.images.wrist_left",
                "observation.images.left_wrist",
                "observation.images.ego_left",
            ],
            "wrist_right": [
                "observation.images.wrist_right",
                "observation.images.right_wrist",
                "observation.images.ego_right",
            ],
            "exterior": [
                "observation.images.front",
                "observation.images.random_camera",
                "observation.images.side",
                "observation.images.third_person",
            ],
        }
        for camera_name, candidates in slot_candidates.items():
            for candidate in candidates:
                if candidate in available and candidate not in used:
                    mapping[camera_name] = candidate
                    used.add(candidate)
                    break
        return mapping

    def load_episode_data(self, episode_info: Dict) -> Dict:
        task_dir = Path(episode_info["task_dir"])
        data_path = task_dir / "data" / "chunk-000" / "file-000.parquet"
        start = episode_info["dataset_from_index"]
        stop = episode_info["dataset_to_index"]
        length = stop - start
        if self.max_frames_per_episode is not None:
            length = min(length, self.max_frames_per_episode)
            stop = start + length

        table = self._read_task_data_table(data_path)
        state_raw = _stack_list_column(table["observation.state"].slice(start, length))
        action_raw = _stack_list_column(table["action"].slice(start, length))
        timestamps = np.asarray(table["timestamp"].slice(start, length).to_pylist(), dtype=np.float32)

        (
            state_d324,
            action_d324,
            state_valid_mask,
            action_valid_mask,
        ) = self._convert_raw_arrays(state_raw, action_raw)
        images_by_camera: Dict[str, np.ndarray] = {}
        camera_records = episode_info.get("camera_records") or {"first_person": {}}
        for camera_name in camera_records:
            if self.skip_videos:
                images = np.zeros(
                    (length, self.target_image_size, self.target_image_size, 3),
                    dtype=np.uint8,
                )
            else:
                images = self._read_episode_frames(episode_info, length, camera_name=camera_name)
            images_by_camera[camera_name] = images

        camera_lengths = [len(images) for images in images_by_camera.values() if len(images) > 0]
        if camera_lengths and min(camera_lengths) != length:
            length = min([length, *camera_lengths])
            state_d324 = state_d324[:length]
            action_d324 = action_d324[:length]
            state_valid_mask = state_valid_mask[:length]
            action_valid_mask = action_valid_mask[:length]
            timestamps = timestamps[:length]
            images_by_camera = {
                camera_name: images[:length]
                for camera_name, images in images_by_camera.items()
                if len(images) >= length
            }

        return {
            "images": images_by_camera.get("first_person", next(iter(images_by_camera.values()))),
            "images_by_camera": images_by_camera,
            "mano_data": {
                "state": state_d324,
                "action": action_d324,
            },
            "state_valid_mask": state_valid_mask,
            "action_valid_mask": action_valid_mask,
            "timestamp": timestamps,
            "metadata": episode_info.get("metadata", {}),
        }

    def _read_task_data_table(self, data_path: Path) -> pa.Table:
        """Read and cache source task parquet inside each converter process.

        DexJoCo stores all episodes of a task in one parquet file. Without this
        cache, every episode rereads the full task table, which is expensive
        under global episode-level parallelism.
        """
        columns = ["observation.state", "action", "timestamp"]
        cache_key = str(data_path)
        if self.parquet_cache_size <= 0:
            return pq.read_table(data_path, columns=columns)

        cached = self._data_table_cache.get(cache_key)
        if cached is not None:
            self._data_table_cache.move_to_end(cache_key)
            return cached

        table = pq.read_table(data_path, columns=columns)
        self._data_table_cache[cache_key] = table
        self._data_table_cache.move_to_end(cache_key)
        while len(self._data_table_cache) > self.parquet_cache_size:
            self._data_table_cache.popitem(last=False)
        return table

    def convert_to_mano_d162(self, mano_data: Dict) -> np.ndarray:
        return np.asarray(mano_data["state"], dtype=np.float32)

    def convert_episode(self, episode_info: Dict, task_id: str) -> Dict:
        episode_data = self.load_episode_data(episode_info)
        processed_images_by_camera = self._resize_images_by_camera(episode_data["images_by_camera"])
        camera_lengths = [len(images) for images in processed_images_by_camera.values() if len(images) > 0]
        if not camera_lengths:
            raise ValueError(f"episode {episode_info.get('episode_id')} has no valid camera frames")
        num_frames = min(
            int(episode_data["mano_data"]["state"].shape[0]),
            int(episode_data["mano_data"]["action"].shape[0]),
            *camera_lengths,
        )
        processed_images_by_camera = {
            camera_name: images[:num_frames]
            for camera_name, images in processed_images_by_camera.items()
            if len(images) >= num_frames
        }
        return {
            "episode_id": episode_info["episode_id"],
            "task_id": task_id,
            "num_frames": num_frames,
            "images": processed_images_by_camera.get("first_person", next(iter(processed_images_by_camera.values()))),
            "images_by_camera": processed_images_by_camera,
            "observation.state": episode_data["mano_data"]["state"][:num_frames].astype(np.float32),
            "action": episode_data["mano_data"]["action"][:num_frames].astype(np.float32),
            "observation.state_valid_mask": episode_data["state_valid_mask"][:num_frames].astype(np.float32),
            "action_valid_mask": episode_data["action_valid_mask"][:num_frames].astype(np.float32),
            "valid_mask": episode_data["state_valid_mask"][:num_frames].astype(np.float32),
            "action_semantics": DEXJOCO_ACTION_SEMANTICS,
            "timestamp": episode_data["timestamp"][:num_frames].astype(np.float32),
            "episode_metadata": self._to_jsonable({
                **episode_info.get("metadata", {}),
                **episode_data.get("metadata", {}),
            }),
        }

    def _convert_raw_arrays(
        self,
        state_raw: np.ndarray,
        action_raw: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if state_raw.ndim != 2 or action_raw.ndim != 2:
            raise ValueError(f"Expected raw arrays [T,D], got state={state_raw.shape}, action={action_raw.shape}")
        if state_raw.shape[0] != action_raw.shape[0]:
            raise ValueError(
                "DexJoCo state/action frame counts differ: "
                f"state={state_raw.shape[0]}, action={action_raw.shape[0]}"
            )

        num_frames = state_raw.shape[0]
        state_out = np.zeros((num_frames, 324), dtype=np.float32)
        action_out = np.zeros((num_frames, 324), dtype=np.float32)
        state_valid_mask = np.zeros((num_frames, 324), dtype=np.float32)
        action_valid_mask = np.zeros((num_frames, 324), dtype=np.float32)
        hand_mask = self._single_hand_valid_mask()

        if state_raw.shape[1] == 23 and action_raw.shape[1] == 22:
            for idx in range(num_frames):
                state_valid = self._single_state_is_valid(state_raw[idx])
                action_valid = self._single_action_is_valid(action_raw[idx])
                if state_valid:
                    state_out[idx, 162:] = self._pack_hand_d162(
                        self._parse_single_state(state_raw[idx]),
                        "right",
                    )
                    state_valid_mask[idx, 162:] = hand_mask
                if action_valid:
                    action_out[idx, 162:] = self._pack_hand_d162(
                        self._parse_single_action(action_raw[idx]),
                        "right",
                    )
                    action_valid_mask[idx, 162:] = hand_mask
        elif state_raw.shape[1] == 46 and action_raw.shape[1] == 44:
            for idx in range(num_frames):
                state_frame = state_raw[idx]
                action_frame = action_raw[idx]
                left_state_valid, right_state_valid = self._bimanual_state_validity(
                    state_frame
                )
                left_action_valid, right_action_valid = self._bimanual_action_validity(
                    action_frame
                )
                if left_state_valid:
                    left_state = self._parse_single_state(
                        np.concatenate([state_frame[7:14], state_frame[30:46]])
                    )
                    state_out[idx, :162] = self._pack_hand_d162(left_state, "left")
                    state_valid_mask[idx, :162] = hand_mask
                if right_state_valid:
                    right_state = self._parse_single_state(
                        np.concatenate([state_frame[0:7], state_frame[14:30]])
                    )
                    state_out[idx, 162:] = self._pack_hand_d162(right_state, "right")
                    state_valid_mask[idx, 162:] = hand_mask
                if left_action_valid:
                    left_action = self._parse_single_action(action_frame[22:44])
                    action_out[idx, :162] = self._pack_hand_d162(left_action, "left")
                    action_valid_mask[idx, :162] = hand_mask
                if right_action_valid:
                    right_action = self._parse_single_action(action_frame[0:22])
                    action_out[idx, 162:] = self._pack_hand_d162(right_action, "right")
                    action_valid_mask[idx, 162:] = hand_mask
        else:
            raise ValueError(
                "Unsupported DexJoCo raw dimensions: "
                f"state={state_raw.shape[1]}, action={action_raw.shape[1]}"
            )

        return state_out, action_out, state_valid_mask, action_valid_mask

    @staticmethod
    def _single_state_is_valid(frame: np.ndarray) -> bool:
        frame = np.asarray(frame, dtype=np.float32)
        return bool(
            frame.shape == (23,)
            and np.all(np.isfinite(frame))
            and np.linalg.norm(frame[0:3]) > 1e-8
            and np.linalg.norm(frame[3:7]) > 1e-8
        )

    @staticmethod
    def _single_action_is_valid(frame: np.ndarray) -> bool:
        """Validate an absolute raw22 control target.

        A zero rotation vector and zero Allegro qpos are both valid commands.
        The TCP target, however, is absolute in DexJoCo and never lies at the
        world origin, so a zero TCP position identifies the empty action rows
        present in a small number of source episodes.
        """
        frame = np.asarray(frame, dtype=np.float32)
        return bool(
            frame.shape == (22,)
            and np.all(np.isfinite(frame))
            and np.linalg.norm(frame[0:3]) > 1e-8
        )

    @classmethod
    def _bimanual_state_validity(cls, frame: np.ndarray) -> Tuple[bool, bool]:
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (46,):
            return False, False
        right = np.concatenate([frame[0:7], frame[14:30]])
        left = np.concatenate([frame[7:14], frame[30:46]])
        return cls._single_state_is_valid(left), cls._single_state_is_valid(right)

    @classmethod
    def _bimanual_action_validity(cls, frame: np.ndarray) -> Tuple[bool, bool]:
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (44,):
            return False, False
        # Source layout is right-first; return order follows canonical D324.
        return (
            cls._single_action_is_valid(frame[22:44]),
            cls._single_action_is_valid(frame[0:22]),
        )

    @staticmethod
    def _parse_single_state(frame: np.ndarray) -> ParsedHandFrame:
        frame = np.asarray(frame, dtype=np.float32)
        return ParsedHandFrame(
            wrist_pos=frame[0:3],
            wrist_quat_wxyz=_normalize_quat_wxyz(frame[3:7]),
            qpos=frame[7:23],
        )

    @staticmethod
    def _parse_single_action(frame: np.ndarray) -> ParsedHandFrame:
        frame = np.asarray(frame, dtype=np.float32)
        return ParsedHandFrame(
            wrist_pos=frame[0:3],
            wrist_quat_wxyz=_rotvec_to_quat_wxyz(frame[3:6]),
            qpos=frame[6:22],
        )

    @staticmethod
    def _parse_bimanual_state(frame: np.ndarray) -> Tuple[ParsedHandFrame, ParsedHandFrame]:
        frame = np.asarray(frame, dtype=np.float32)
        # DexJoCo policy wrapper 的双臂平铺顺序是 right pose、left pose、
        # right hand、left hand；D324 写盘规范仍是 [left_162 | right_162]。
        left = ParsedHandFrame(
            wrist_pos=frame[7:10],
            wrist_quat_wxyz=_normalize_quat_wxyz(frame[10:14]),
            qpos=frame[30:46],
        )
        right = ParsedHandFrame(
            wrist_pos=frame[0:3],
            wrist_quat_wxyz=_normalize_quat_wxyz(frame[3:7]),
            qpos=frame[14:30],
        )
        return left, right

    @staticmethod
    def _parse_bimanual_action(frame: np.ndarray) -> Tuple[ParsedHandFrame, ParsedHandFrame]:
        frame = np.asarray(frame, dtype=np.float32)
        # 源 action 顺序同样是 right raw22 后接 left raw22。
        left = ParsedHandFrame(
            wrist_pos=frame[22:25],
            wrist_quat_wxyz=_rotvec_to_quat_wxyz(frame[25:28]),
            qpos=frame[28:44],
        )
        right = ParsedHandFrame(
            wrist_pos=frame[0:3],
            wrist_quat_wxyz=_rotvec_to_quat_wxyz(frame[3:6]),
            qpos=frame[6:22],
        )
        return left, right

    def _pack_hand_d162(self, frame: ParsedHandFrame, hand: str) -> np.ndarray:
        # Source state/action records the Panda attachment_site TCP, not the
        # Allegro palm root.  Apply the fixed XML mount before Allegro FK.
        frame = _tcp_frame_to_allegro_palm(frame)
        fk = self._get_fk(hand)
        d162 = np.zeros(162, dtype=np.float32)
        d162[0:90] = fk.finger_rot6d(frame.qpos)
        d162[90:96] = _quat_wxyz_to_6d(frame.wrist_quat_wxyz)
        d162[96:99] = np.asarray(frame.wrist_pos, dtype=np.float32)

        joints_abs = fk.forward(frame)
        joints_rel = joints_abs - np.asarray(frame.wrist_pos, dtype=np.float32).reshape(1, 3)
        joints_rel[17:21] = 0.0
        d162[99:162] = joints_rel.reshape(-1)
        return d162

    def _get_fk(self, hand: str) -> AllegroFK:
        if hand not in self._fk:
            self._fk[hand] = AllegroFK(self.allegro_model_path, hand)
        return self._fk[hand]

    @staticmethod
    def _single_hand_valid_mask() -> np.ndarray:
        mask = np.ones(162, dtype=np.float32)
        # Pinky rotations in hand_pose_6d: slots 6,7,8 -> dims 36:54.
        mask[36:54] = 0.0
        # Pinky keypoints in joints_rel: joint ids 17..20 -> dims 99+51:99+63.
        mask[150:162] = 0.0
        return mask

    def _read_episode_frames(self, episode_info: Dict, length: int, *, camera_name: str = "first_person") -> np.ndarray:
        camera_records = episode_info.get("camera_records") or {}
        camera_record = camera_records.get(camera_name)
        if camera_record is None:
            camera_record = {
                "source_camera_key": episode_info["camera_key"],
                "video_chunk_index": episode_info["video_chunk_index"],
                "video_file_index": episode_info["video_file_index"],
                "video_from_timestamp": episode_info["video_from_timestamp"],
            }
        video_path = (
            Path(episode_info["task_dir"])
            / "videos"
            / camera_record["source_camera_key"]
            / f"chunk-{int(camera_record['video_chunk_index']):03d}"
            / f"file-{int(camera_record['video_file_index']):03d}.mp4"
        )
        if not video_path.exists():
            raise FileNotFoundError(f"Missing source video: {video_path}")

        source_fps = float(episode_info.get("fps") or self.fps)
        start_frame = int(round(float(camera_record["video_from_timestamp"]) * source_fps))
        if _find_ffmpeg_executable():
            frames = self._read_frames_ffmpeg(
                video_path,
                start_frame,
                length,
                source_fps,
                target_size=self.target_image_size,
            )
        else:
            frames = self._read_frames_opencv(video_path, start_frame, length)
        if len(frames) == 0:
            raise RuntimeError(
                f"No frames read from {video_path} at frame {start_frame}. "
                "The DexJoCo source videos are AV1-encoded; install a working "
                "AV1 video backend such as system ffmpeg, imageio-ffmpeg/PyAV, "
                "or an OpenCV build with AV1 software decoding. Use --skip_videos "
                "only for FK/parquet smoke tests."
            )
        if len(frames) != length:
            print(
                f"警告: episode {episode_info['episode_id']} 视频帧不足，"
                f"expected={length}, got={len(frames)}"
            )
        return np.asarray(frames)

    @staticmethod
    def _read_frames_opencv(video_path: Path, start_frame: int, length: int) -> List[np.ndarray]:
        frames: List[np.ndarray] = []
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return frames
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            for _ in range(length):
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        return frames

    @staticmethod
    def _read_frames_ffmpeg(
        video_path: Path,
        start_frame: int,
        length: int,
        fps: float,
        target_size: Optional[int] = None,
    ) -> np.ndarray:
        ffmpeg = _find_ffmpeg_executable()
        if not ffmpeg:
            return np.empty((0, 0, 0, 3), dtype=np.uint8)

        width, height = _probe_video_size(video_path)
        if width <= 0 or height <= 0:
            return np.empty((0, 0, 0, 3), dtype=np.uint8)

        output_width, output_height = width, height
        video_filter: List[str] = []
        if target_size is not None and width == height and width != target_size:
            output_width = output_height = int(target_size)
            video_filter = ["-vf", f"scale={output_width}:{output_height}:flags=area"]

        start_ts = start_frame / fps
        frame_bytes = output_width * output_height * 3
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-ss",
            f"{start_ts:.9f}",
            "-frames:v",
            str(length),
            *video_filter,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        frames = np.empty((length, output_height, output_width, 3), dtype=np.uint8)
        frames_read = 0
        assert proc.stdout is not None
        try:
            for _ in range(length):
                raw = proc.stdout.read(frame_bytes)
                if len(raw) != frame_bytes:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(output_height, output_width, 3)
                frames[frames_read] = frame
                frames_read += 1
        finally:
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            proc.wait()
        if frames_read == 0 and stderr:
            print(f"ffmpeg 读取视频失败: {video_path}: {stderr.strip()}")
        if frames_read == 0:
            return np.empty((0, output_height, output_width, 3), dtype=np.uint8)
        return frames[:frames_read]

    def _process_converted_into_task_state(
        self,
        task_state: Dict[str, Any],
        converted: Dict,
        existing_video_path: Optional[Dict[str, Path] | Path] = None,
    ) -> None:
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

        states = np.asarray(converted["observation.state"], dtype=np.float32)
        actions = np.asarray(converted["action"], dtype=np.float32)
        state_valid_mask = np.asarray(
            converted.get("observation.state_valid_mask", converted["valid_mask"]),
            dtype=np.float32,
        )
        action_valid_mask = np.asarray(
            converted.get("action_valid_mask", state_valid_mask),
            dtype=np.float32,
        )
        if states.shape != (num_frames, 324) or actions.shape != (num_frames, 324):
            print(
                f"警告: episode {converted['episode_id']} shape异常，"
                f"state={states.shape}, action={actions.shape}，跳过"
            )
            return
        if state_valid_mask.shape != states.shape or action_valid_mask.shape != actions.shape:
            raise ValueError(
                f"episode {converted['episode_id']} valid mask shape异常: "
                f"state_mask={state_valid_mask.shape}, action_mask={action_valid_mask.shape}"
            )

        parquet_data = task_state["parquet_data"]
        for frame_idx in range(num_frames):
            parquet_data["episode_index"].append(success_count)
            parquet_data["frame_index"].append(frame_idx)
            parquet_data["timestamp"].append(float(converted["timestamp"][frame_idx]))
            parquet_data["observation.state"].append(states[frame_idx])
            parquet_data["observation.state_valid_mask"].append(state_valid_mask[frame_idx])
            # 兼容旧 loader；新代码只使用语义明确的两套 mask。
            parquet_data["valid_mask"].append(state_valid_mask[frame_idx])
            parquet_data["action"].append(actions[frame_idx])
            parquet_data["action_valid_mask"].append(action_valid_mask[frame_idx])

        task_state["all_states"].append(states)
        task_state.setdefault("all_actions", []).append(actions)
        episode_meta = {
            "episode_index": success_count,
            "episode_id": converted["episode_id"],
            "num_frames": num_frames,
            "task_id": task_state["task_id"],
            "camera_names": episode_cameras,
            "action_semantics": str(
                converted.get("action_semantics", DEXJOCO_ACTION_SEMANTICS)
            ),
        }
        if converted.get("episode_metadata"):
            episode_meta["episode_metadata"] = converted["episode_metadata"]
        task_state["episodes_meta"].append(episode_meta)
        task_state["success_count"] += 1

    def _finalize_task_state(self, task_state: Dict[str, Any]) -> None:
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

        parquet_data = task_state["parquet_data"]
        table = pa.table({
            "episode_index": pa.array(parquet_data["episode_index"], type=pa.int64()),
            "frame_index": pa.array(parquet_data["frame_index"], type=pa.int64()),
            "timestamp": pa.array(parquet_data["timestamp"], type=pa.float32()),
            "observation.state": pa.array([x.tolist() for x in parquet_data["observation.state"]], type=pa.list_(pa.float32())),
            "observation.state_valid_mask": pa.array([x.tolist() for x in parquet_data["observation.state_valid_mask"]], type=pa.list_(pa.float32())),
            "valid_mask": pa.array([x.tolist() for x in parquet_data["valid_mask"]], type=pa.list_(pa.float32())),
            "action": pa.array([x.tolist() for x in parquet_data["action"]], type=pa.list_(pa.float32())),
            "action_valid_mask": pa.array([x.tolist() for x in parquet_data["action_valid_mask"]], type=pa.list_(pa.float32())),
        })
        pq.write_table(table, task_output_path / "data" / "chunk-000" / "file-000.parquet")

        all_states_np = np.concatenate(task_state["all_states"], axis=0)
        all_actions_np = np.concatenate(task_state.get("all_actions", task_state["all_states"]), axis=0)
        stats = {
            "observation.state": _stats_for_array(all_states_np),
            "action": _stats_for_array(all_actions_np),
        }
        self._save_metadata(
            task_output_path,
            task_id,
            task_state["task_name"],
            [{"episode_id": m["episode_id"], "num_frames": m["num_frames"]} for m in task_state["episodes_meta"]],
            task_state["episodes_meta"],
            stats,
            camera_names=camera_names,
        )
        info_path = task_output_path / "meta" / "info.json"
        info = json.loads(info_path.read_text())
        info.update({
            "representation": DEXJOCO_REPRESENTATION,
            "action_semantics": DEXJOCO_ACTION_SEMANTICS,
            "canonical_hand_order": ["left", "right"],
        })
        info_path.write_text(json.dumps(info, indent=2))
        self._write_task_success_marker(task_state)
        print(f"✅ 任务 {task_id} 转换完成: {task_state['success_count']} episodes")

    def create_lerobot_dataset(
        self,
        task_output_path: Path,
        episodes: List[Dict],
        task_id: str,
        task_name: str = None,
    ):
        if episodes and not task_name:
            task_name = episodes[0].get("task_name")
        super().create_lerobot_dataset(task_output_path, episodes, task_id, task_name)

    def save_dataset_meta(self, tasks: Dict[str, List[Dict]]):
        meta = {
            "dataset_name": self.input_path.name,
            "version": "2.0",
            "task_list": [
                {"task_id": task_id, "num_episodes": len(episodes)}
                for task_id, episodes in tasks.items()
            ],
            "total_episodes": sum(len(eps) for eps in tasks.values()),
            "conversion_info": {
                "source_subsets": self.subsets,
                "allegro_model_path": str(self.allegro_model_path),
                "allegro_model_source": "google-deepmind/mujoco_menagerie/wonik_allegro",
                "joint_mapping": "merge_first_two_allegro_joints_as_mcp",
                "keypoint_definition": "MCP/PIP/DIP/Tip bodies via MuJoCo FK",
                "source_root_frame": "panda_attachment_site_tcp",
                "d324_root_frame": "allegro_palm",
                "tcp_to_allegro_palm_position": TCP_TO_ALLEGRO_PALM_POSITION.tolist(),
                "tcp_to_allegro_palm_quat_wxyz": TCP_TO_ALLEGRO_PALM_QUAT_WXYZ.tolist(),
                "representation": DEXJOCO_REPRESENTATION,
                "action_semantics": DEXJOCO_ACTION_SEMANTICS,
                "single_state_layout": SINGLE_STATE_LAYOUT,
                "single_action_layout": SINGLE_ACTION_LAYOUT,
                "bimanual_state_layout": BIMANUAL_STATE_LAYOUT,
                "bimanual_action_layout": BIMANUAL_ACTION_LAYOUT,
                "output_hand_order": "[left_162,right_162]",
                "single_hand_output": "right_hand_half",
                "target_image_size": self.target_image_size,
                "fps": self.fps,
                "parallel_mode": self.parallel_mode,
                "start_from_task": self.start_from_task,
                "resume": self.resume,
                "max_episodes_per_task": self.max_episodes_per_task,
                "max_frames_per_episode": self.max_frames_per_episode,
                "skip_videos": self.skip_videos,
                "parquet_cache_size": self.parquet_cache_size,
            },
        }
        meta_path = self.output_path / "dataset_meta.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"\n✅ 数据集元数据已保存: {meta_path}")


def default_allegro_model_path() -> Path:
    return Path(__file__).resolve().parents[2] / "assets" / "robots" / "wonik_allegro"


def download_allegro_model(model_dir: Path, overwrite: bool = False) -> None:
    """Download official MuJoCo Menagerie Wonik Allegro model files."""
    model_dir = Path(model_dir)
    asset_dir = model_dir / "assets"
    asset_dir.mkdir(parents=True, exist_ok=True)

    files = [(name, model_dir / name) for name in ALLEGRO_MODEL_FILES]
    files.extend((f"assets/{name}", asset_dir / name) for name in ALLEGRO_ASSET_FILES)
    for rel_path, dest in tqdm(files, desc="下载 Allegro MJCF"):
        if dest.exists() and not overwrite:
            continue
        url = f"{MENAGERIE_RAW_BASE}/{rel_path}"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        dest.write_bytes(data)


def validate_allegro_model(model_dir: Path) -> None:
    missing = [name for name in ALLEGRO_MODEL_FILES if not (Path(model_dir) / name).exists()]
    missing.extend(
        f"assets/{name}"
        for name in ALLEGRO_ASSET_FILES
        if not (Path(model_dir) / "assets" / name).exists()
    )
    if missing:
        preview = ", ".join(missing[:8])
        raise FileNotFoundError(
            f"Allegro model files are incomplete under {model_dir}. "
            f"Missing: {preview}. Run with --download_allegro_model."
        )


def _stack_list_column(column: pa.ChunkedArray) -> np.ndarray:
    return np.asarray([value.as_py() for value in column], dtype=np.float32)


def _tcp_frame_to_allegro_palm(frame: ParsedHandFrame) -> ParsedHandFrame:
    """Apply the fixed DexJoCo XML mount from attachment-site TCP to palm."""
    tcp_rotation = R.from_quat(_quat_wxyz_to_xyzw(frame.wrist_quat_wxyz))
    tcp_to_palm_rotation = R.from_quat(
        _quat_wxyz_to_xyzw(TCP_TO_ALLEGRO_PALM_QUAT_WXYZ)
    )
    palm_position = (
        np.asarray(frame.wrist_pos, dtype=np.float64)
        + tcp_rotation.apply(TCP_TO_ALLEGRO_PALM_POSITION)
    )
    palm_quat_xyzw = (tcp_rotation * tcp_to_palm_rotation).as_quat()
    palm_quat_wxyz = np.asarray(
        [
            palm_quat_xyzw[3],
            palm_quat_xyzw[0],
            palm_quat_xyzw[1],
            palm_quat_xyzw[2],
        ],
        dtype=np.float32,
    )
    return ParsedHandFrame(
        wrist_pos=palm_position.astype(np.float32),
        wrist_quat_wxyz=palm_quat_wxyz,
        qpos=np.asarray(frame.qpos, dtype=np.float32),
    )


def _normalize_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(quat)
    if norm < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return (quat / norm).astype(np.float32)


def _quat_wxyz_to_xyzw(quat: np.ndarray) -> np.ndarray:
    quat = _normalize_quat_wxyz(quat)
    return np.array([quat[1], quat[2], quat[3], quat[0]], dtype=np.float64)


def _rotvec_to_quat_wxyz(rotvec: np.ndarray) -> np.ndarray:
    quat_xyzw = R.from_rotvec(np.asarray(rotvec, dtype=np.float64)).as_quat()
    return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float32)


def _quat_wxyz_to_6d(quat: np.ndarray) -> np.ndarray:
    rotvec = R.from_quat(_quat_wxyz_to_xyzw(quat)).as_rotvec()
    return axis_angle_to_6d(rotvec.astype(np.float32))


def _stats_for_array(array: np.ndarray) -> Dict[str, List[float]]:
    array = np.asarray(array, dtype=np.float32)
    return {
        "mean": array.mean(axis=0).tolist(),
        "std": array.std(axis=0).tolist(),
        "min": array.min(axis=0).tolist(),
        "max": array.max(axis=0).tolist(),
    }


def _find_ffmpeg_executable() -> Optional[str]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _probe_video_size(video_path: Path) -> Tuple[int, int]:
    width, height = _probe_video_size_pyav(video_path)
    if width > 0 and height > 0:
        return width, height

    width, height = _probe_video_size_ffmpeg(video_path)
    if width > 0 and height > 0:
        return width, height

    return _probe_video_size_opencv(video_path)


def _probe_video_size_pyav(video_path: Path) -> Tuple[int, int]:
    try:
        import av
    except ImportError:
        return 0, 0

    try:
        with av.open(str(video_path)) as container:
            stream = next((s for s in container.streams if s.type == "video"), None)
            if stream is None:
                return 0, 0
            width = int(stream.codec_context.width or stream.width or 0)
            height = int(stream.codec_context.height or stream.height or 0)
            return width, height
    except Exception:
        return 0, 0


def _probe_video_size_ffmpeg(video_path: Path) -> Tuple[int, int]:
    ffmpeg = _find_ffmpeg_executable()
    if not ffmpeg:
        return 0, 0

    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(video_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    output = f"{proc.stdout}\n{proc.stderr}"
    for line in output.splitlines():
        if "Video:" not in line:
            continue
        match = re.search(r"(?<![\dx])(\d{2,5})x(\d{2,5})(?![\dx])", line)
        if match:
            return int(match.group(1)), int(match.group(2))
    return 0, 0


def _probe_video_size_opencv(video_path: Path) -> Tuple[int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, 0
    try:
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()
    return width, height


def smoke_check_output(task_output_path: Path) -> Dict[str, Any]:
    """Lightweight validation for one converted task directory."""
    parquet_path = Path(task_output_path) / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(parquet_path)
    if table.num_rows == 0:
        raise AssertionError(f"No rows in {parquet_path}")

    states = _stack_list_column(table["observation.state"])
    actions = _stack_list_column(table["action"])
    state_masks = _stack_list_column(table["observation.state_valid_mask"])
    action_masks = _stack_list_column(table["action_valid_mask"])
    if (
        states.shape[1] != 324
        or actions.shape[1] != 324
        or state_masks.shape[1] != 324
        or action_masks.shape[1] != 324
    ):
        raise AssertionError(
            "Unexpected shapes: "
            f"state={states.shape}, action={actions.shape}, "
            f"state_mask={state_masks.shape}, action_mask={action_masks.shape}"
        )

    right = states[:, 162:]
    active_hand = right if np.any(np.abs(right) > 1e-6) else states[:, :162]
    keypoints = active_hand[:, 99:162].reshape(-1, 21, 3)
    real_finger_norm = np.linalg.norm(keypoints[:, 1:17], axis=-1).mean()
    pinky_norm = np.linalg.norm(keypoints[:, 17:21], axis=-1).max()
    if real_finger_norm <= 1e-6:
        raise AssertionError("FK keypoints for thumb/index/middle/ring are all zero")
    if pinky_norm > 1e-6:
        raise AssertionError(f"Pinky keypoints should be zero, got max norm {pinky_norm}")

    video_dir = Path(task_output_path) / "videos" / "chunk-000" / "observation.images.first_person"
    if not any(video_dir.glob("file-*.mp4")):
        raise AssertionError(f"No output videos found in {video_dir}")
    return {
        "rows": int(table.num_rows),
        "state_shape": list(states.shape),
        "action_shape": list(actions.shape),
        "state_mask_shape": list(state_masks.shape),
        "action_mask_shape": list(action_masks.shape),
        "real_keypoint_mean_norm": float(real_finger_norm),
        "pinky_keypoint_max_norm": float(pinky_norm),
    }


def convert_one_episode_for_smoke(converter: DexJoCoConverter, task_id: str) -> Path:
    """Convert a single episode through the normal task writer for smoke tests."""
    tasks = converter.identify_tasks()
    if task_id not in tasks or not tasks[task_id]:
        raise KeyError(f"Task {task_id!r} not found for smoke conversion")
    task_output = converter.output_path / task_id
    if task_output.exists():
        shutil.rmtree(task_output)
    converter.create_lerobot_dataset(task_output, tasks[task_id][:1], task_id)
    return task_output
