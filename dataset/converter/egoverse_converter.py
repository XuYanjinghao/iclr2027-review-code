"""Streaming EgoVerse Zarr v3 to Canonical D324 camera-v4 conversion."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np

from .canonical_hand_d324 import REPRESENTATION_NAME
from .egodex_converter import EgoDexConverter, _json_value
from .egodex_geometry import (
    SCHEMA_NAME,
    compute_canonical_quality_flags,
    deterministic_session_split,
    image_resize_crop_parameters,
    probe_video,
    sha256_file,
    transform_intrinsics,
)


REQUIRED_ARRAYS = (
    "images.front_1",
    "left.obs_keypoints",
    "right.obs_keypoints",
    "left.obs_wrist_pose",
    "right.obs_wrist_pose",
    "obs_head_pose",
)

# JPEG payloads are not needed to construct canonical actions.  Keeping the
# image key in REQUIRED_ARRAYS preserves source preflight validation, while
# trajectory reads avoid materializing every compressed frame in memory.
TRAJECTORY_ARRAYS = tuple(
    key for key in REQUIRED_ARRAYS if key != "images.front_1"
)

_EGOVERSE_WORKER_CONVERTER: "EgoVerseConverter | None" = None


def _convert_egoverse_task_worker(
    init_kwargs: dict[str, Any],
    task_id: str,
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    global _EGOVERSE_WORKER_CONVERTER
    if _EGOVERSE_WORKER_CONVERTER is None:
        _EGOVERSE_WORKER_CONVERTER = EgoVerseConverter(**init_kwargs)
    return _EGOVERSE_WORKER_CONVERTER._convert_task(task_id, episodes)


def _unwrap_zarr_bytes(value: Any) -> bytes:
    """Unwrap Zarr v3 VLenBytesCodec's nested zero-dimensional arrays."""
    for _ in range(8):
        if isinstance(value, (bytes, bytearray, memoryview)):
            return bytes(value)
        dtype = getattr(value, "dtype", None)
        if (
            dtype is not None
            and getattr(dtype, "itemsize", 0) == 1
            and getattr(dtype, "kind", "") in ("u", "i", "b")
        ):
            return value.tobytes()
        if not hasattr(value, "item"):
            break
        next_value = value.item()
        if next_value is value:
            break
        value = next_value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    raise TypeError(f"Could not unwrap Zarr byte value of type {type(value)!r}")


def _direct_local_zarr_store(root: Path):
    """Build a read-only Zarr store without ``asyncio.to_thread``.

    Zarr 3's LocalStore delegates every filesystem read to the interpreter's
    default thread executor.  Some of our conversion environments cannot shut
    down or make progress in that executor, which makes otherwise valid local
    EgoVerse episodes hang indefinitely.  The converter is serial and read-only,
    so direct filesystem reads are both safe and sufficient here.
    """
    try:
        import zarr.storage._local as zarr_local
        import zarr.codecs.zstd as zarr_zstd
    except ImportError as exc:
        raise ImportError(
            "EgoVerse conversion requires zarr>=3.1 with LocalStore support"
        ) from exc

    if not getattr(zarr_zstd.ZstdCodec, "_egoverse_direct_decode", False):
        async def _direct_decode_single(codec, chunk_bytes, chunk_spec):
            return zarr_zstd.as_numpy_array_wrapper(
                codec._zstd_codec.decode,
                chunk_bytes,
                chunk_spec.prototype,
            )

        zarr_zstd.ZstdCodec._decode_single = _direct_decode_single
        zarr_zstd.ZstdCodec._egoverse_direct_decode = True

    class _DirectReadLocalStore(zarr_local.LocalStore):
        async def get(self, key, prototype=None, byte_range=None):
            if prototype is None:
                prototype = zarr_local.default_buffer_prototype()
            if not self._is_open:
                await self._open()
            try:
                return zarr_local._get(self.root / key, prototype, byte_range)
            except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
                return None

        async def get_partial_values(self, prototype, key_ranges):
            values = []
            for key, byte_range in key_ranges:
                try:
                    value = zarr_local._get(
                        self.root / key, prototype, byte_range
                    )
                except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
                    value = None
                values.append(value)
            return values

        async def exists(self, key):
            return (self.root / key).is_file()

    return _DirectReadLocalStore(Path(root), read_only=True)


async def _read_zarr_group_arrays(
    root: Path,
    required_keys: tuple[str, ...],
    optional_keys: tuple[str, ...] = (),
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read a local Zarr v3 group without Zarr's synchronous IO thread."""
    try:
        import zarr
    except ImportError as exc:
        raise ImportError("EgoVerse conversion requires zarr>=3.1") from exc

    # Keep the reader easy to unit-test with the lightweight synchronous fake
    # used by converter tests; production Zarr 3 always takes the branch below.
    if not hasattr(zarr, "api"):
        group = zarr.open_group(str(root), mode="r")
        arrays = {}
        for key in required_keys:
            if key not in group:
                raise ValueError(f"{root} is missing required array {key}")
            arrays[key] = np.asarray(group[key][:])
        for key in optional_keys:
            if key in group:
                arrays[key] = np.asarray(group[key][:])
        return dict(group.attrs), arrays

    group = await zarr.api.asynchronous.open_group(
        store=_direct_local_zarr_store(root),
        mode="r",
        use_consolidated=False,
    )
    arrays: dict[str, np.ndarray] = {}
    for key in required_keys:
        node = await group.get(key)
        if node is None:
            raise ValueError(f"{root} is missing required array {key}")
        arrays[key] = np.asarray(await node.getitem(slice(None)))
    for key in optional_keys:
        node = await group.get(key)
        if node is not None:
            arrays[key] = np.asarray(await node.getitem(slice(None)))
    return dict(group.attrs), arrays


async def _read_zarr_array(root: Path) -> np.ndarray:
    """Read one local Zarr v3 array without Zarr's synchronous IO thread."""
    try:
        import zarr
    except ImportError as exc:
        raise ImportError("EgoVerse conversion requires zarr>=3.1") from exc

    if not hasattr(zarr, "api"):
        return np.asarray(zarr.open_array(str(root), mode="r")[:])

    array = await zarr.api.asynchronous.open_array(
        store=_direct_local_zarr_store(root),
        mode="r",
    )
    return np.asarray(await array.getitem(slice(None)))


def _pose_wxyz_to_matrix(poses: np.ndarray) -> np.ndarray:
    """Convert ``[xyz, qw, qx, qy, qz]`` poses to T_world_from_local."""
    from scipy.spatial.transform import Rotation

    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError(f"Expected pose array [T,7], got {poses.shape}")
    matrices = np.broadcast_to(
        np.eye(4, dtype=np.float64), (len(poses), 4, 4)
    ).copy()
    quaternions = poses[:, 3:7]
    norms = np.linalg.norm(quaternions, axis=1)
    valid = np.all(np.isfinite(poses), axis=1) & (norms > 1e-8)
    matrices[:, :3, 3] = np.nan_to_num(poses[:, :3])
    if np.any(valid):
        xyzw = quaternions[valid][:, [1, 2, 3, 0]]
        xyzw /= np.linalg.norm(xyzw, axis=1, keepdims=True)
        matrices[valid, :3, :3] = Rotation.from_quat(xyzw).as_matrix()
    return matrices.astype(np.float32)


def _safe_task_ids(task_names: list[str]) -> dict[str, str]:
    """Create stable filesystem-safe task ids without silently merging tasks."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for task_name in sorted(set(task_names)):
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", task_name.strip()).strip("._-")
        grouped[slug or "unknown_task"].append(task_name)
    result: dict[str, str] = {}
    for slug, originals in grouped.items():
        for original in originals:
            if len(originals) == 1:
                result[original] = slug
            else:
                suffix = hashlib.sha256(original.encode("utf-8")).hexdigest()[:8]
                result[original] = f"{slug}__{suffix}"
    return result


def _decode_annotations(values: Any) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for value in values:
        try:
            payload = json.loads(_unwrap_zarr_bytes(value).decode("utf-8"))
        except (TypeError, ValueError, UnicodeDecodeError):
            continue
        if isinstance(payload, dict):
            records.append(payload)
    return records


def _parse_manifest_value(value: Any) -> Any:
    """Decode JSON-valued CSV cells while leaving ordinary strings unchanged."""
    if not isinstance(value, str) or not value.lstrip().startswith(("[", "{")):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


class EgoVerseConverter(EgoDexConverter):
    """Convert task-stratified EgoVerse human Zarr episodes to camera-v4."""

    def __init__(
        self,
        *args,
        manifest_name: str = "task_stratified_manifest.csv",
        **kwargs,
    ) -> None:
        kwargs.pop("require_all_parts", None)
        super().__init__(*args, require_all_parts=False, **kwargs)
        self.manifest_name = str(manifest_name)

    @property
    def manifest_path(self) -> Path:
        return self.input_path / self.manifest_name

    def _read_manifest(self) -> list[dict[str, str]]:
        if not self.manifest_path.is_file():
            raise FileNotFoundError(
                "EgoVerse conversion requires the fixed selection manifest "
                f"{self.manifest_path}. Re-run sync_s3_stratified.py for this dataset."
            )
        with self.manifest_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        required = {"episode_hash", "task"}
        missing = required.difference(rows[0] if rows else {})
        if missing:
            raise ValueError(
                f"EgoVerse manifest is missing columns: {sorted(missing)}"
            )
        return rows

    def _episode_path(self, episode_hash: str) -> Path:
        direct = self.input_path / episode_hash
        suffixed = self.input_path / f"{episode_hash}.zarr"
        if direct.is_dir():
            return direct
        if suffixed.is_dir():
            return suffixed
        return direct

    def identify_tasks(self) -> Dict[str, list[Dict]]:
        rows = self._read_manifest()
        task_ids = _safe_task_ids([str(row["task"]) for row in rows])
        tasks: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            episode_hash = str(row["episode_hash"]).strip()
            source_task = str(row["task"]).strip()
            episode_path = self._episode_path(episode_hash)
            root_metadata = episode_path / "zarr.json"
            image_metadata = episode_path / "images.front_1" / "zarr.json"
            if not root_metadata.is_file() or not image_metadata.is_file():
                continue
            manifest_metadata = {
                key: _parse_manifest_value(value)
                for key, value in row.items()
                if key not in {"operator"} and value not in (None, "")
            }
            tasks[task_ids[source_task]].append(
                {
                    "episode_id": episode_hash,
                    "source_id": episode_hash,
                    "task_id": task_ids[source_task],
                    "source_task": source_task,
                    "episode_path": str(episode_path),
                    "manifest_metadata": manifest_metadata,
                    # Compatibility aliases used by EgoDex's resume validator.
                    "hdf5_path": str(root_metadata),
                    "video_path": str(image_metadata),
                }
            )
        for task_id in tasks:
            tasks[task_id].sort(key=lambda item: item["source_id"])
            if self.max_episodes_per_task is not None:
                tasks[task_id] = tasks[task_id][: int(self.max_episodes_per_task)]
        return dict(sorted(tasks.items()))

    def _preflight(self) -> None:
        rows = self._read_manifest()
        if not rows:
            raise RuntimeError(f"EgoVerse manifest is empty: {self.manifest_path}")
        manifest_stat = self.manifest_path.stat()
        completed_dir = self.input_path / ".egoverse_state" / "completed"
        completed_count = (
            sum(1 for path in completed_dir.iterdir() if path.is_file())
            if completed_dir.is_dir()
            else None
        )
        cache_path = self.output_path / ".egoverse_preflight_cache.json"
        fingerprint = {
            "manifest_size": manifest_stat.st_size,
            "manifest_mtime_ns": manifest_stat.st_mtime_ns,
            "manifest_rows": len(rows),
            "completed_markers": completed_count,
        }
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            cached = {}
        if cached.get("verified") and cached.get("fingerprint") == fingerprint:
            print(
                f"[EgoVerse preflight] cached source validation OK "
                f"episodes={len(rows)} tasks={cached.get('tasks', '?')}",
                flush=True,
            )
        else:
            errors: list[str] = []
            tasks: set[str] = set()
            for index, row in enumerate(rows, start=1):
                episode_hash = str(row["episode_hash"]).strip()
                tasks.add(str(row["task"]).strip())
                episode_path = self._episode_path(episode_hash)
                missing = [
                    relative
                    for relative in ("zarr.json",)
                    + tuple(f"{key}/zarr.json" for key in REQUIRED_ARRAYS)
                    if not (episode_path / relative).is_file()
                ]
                if completed_dir.is_dir() and not (
                    completed_dir / episode_hash
                ).is_file():
                    missing.append(".egoverse_state/completed marker")
                if missing:
                    errors.append(f"{episode_hash}: missing={missing}")
                if index % 500 == 0 or index == len(rows):
                    print(
                        f"[EgoVerse preflight] {index}/{len(rows)} "
                        f"errors={len(errors)}",
                        flush=True,
                    )
            if errors:
                preview = "; ".join(errors[:10])
                raise RuntimeError(
                    f"EgoVerse source validation failed for {len(errors)} episodes: "
                    f"{preview}"
                )
            self._atomic_json(
                cache_path,
                {
                    "schema_version": 1,
                    "verified": True,
                    "verified_at": datetime.now().isoformat(timespec="seconds"),
                    "source_root": str(self.input_path.resolve()),
                    "tasks": len(tasks),
                    "fingerprint": fingerprint,
                },
            )
        try:
            import zarr
        except ImportError as exc:
            raise ImportError(
                "EgoVerse conversion requires zarr>=3.1 to read Zarr v3 episodes"
            ) from exc
        major = int(str(zarr.__version__).split(".", 1)[0])
        if major < 3:
            raise RuntimeError(
                f"EgoVerse requires zarr>=3.1; found zarr={zarr.__version__}"
            )
        if not self.skip_videos:
            for binary in (self.ffmpeg_binary, self.ffprobe_binary):
                if shutil.which(binary) is None:
                    raise RuntimeError(f"Required video binary is unavailable: {binary}")
        free_gb = shutil.disk_usage(self.output_path).free / 1024**3
        if free_gb < self.min_free_gb:
            raise RuntimeError(
                f"Only {free_gb:.1f} GiB free at {self.output_path}; "
                f"EgoVerse conversion requires at least {self.min_free_gb:.1f} GiB."
            )
        print(
            f"[EgoVerse preflight] complete: episodes={len(rows)} "
            f"free_space={free_gb:.1f} GiB",
            flush=True,
        )

    def load_episode_data(self, episode_info: Dict) -> Dict:
        episode_path = Path(episode_info["episode_path"])
        source_attrs, arrays = asyncio.run(
            _read_zarr_group_arrays(
                episode_path,
                ("obs_head_pose",),
                # A source episode may contain only one tracked hand.  Preserve
                # the observed hand and represent the absent hand through its
                # zero confidence/valid mask instead of dropping the episode.
                optional_keys=(
                    "left.obs_keypoints",
                    "right.obs_keypoints",
                    "left.obs_wrist_pose",
                    "right.obs_wrist_pose",
                    "annotations",
                ),
            )
        )
        attrs = {
            str(key): _json_value(value)
            for key, value in source_attrs.items()
        }

        array_lengths = {
            key: int(arrays[key].shape[0])
            for key in TRAJECTORY_ARRAYS
            if key in arrays
        }
        tracked_hands = {
            hand: (
                f"{hand}.obs_keypoints" in arrays
                and f"{hand}.obs_wrist_pose" in arrays
            )
            for hand in ("left", "right")
        }
        if not any(tracked_hands.values()):
            raise ValueError(f"{episode_path} has no complete tracked hand")
        declared_length = int(attrs.get("total_frames", 0))
        # Hybrid downloads store trajectory arrays in fixed-size physical
        # chunks, so their Zarr shapes may include tail padding (for example,
        # 4,500 stored rows for 4,413 declared/video frames).  The declared
        # logical length is authoritative; reject truncation but safely trim
        # padding below.
        short_arrays = {
            key: length
            for key, length in array_lengths.items()
            if length < declared_length
        }
        if declared_length <= 0 or short_arrays:
            raise ValueError(
                f"{episode_path} has inconsistent lengths: "
                f"declared={declared_length}, arrays={array_lengths}, "
                f"short_arrays={short_arrays}"
            )
        source_fps = float(attrs.get("fps", self.fps))
        if source_fps <= 0:
            raise ValueError(f"{episode_path} has invalid source fps={source_fps}")
        # A minority of official hybrid episodes advertise 20--29 FPS even
        # though their manifest/Zarr logical frame count uses the dataset's
        # canonical 30 FPS action clock.  Keep every logical frame and build
        # timestamps on the configured action clock, matching the retimestamped
        # MP4 produced by convert_egoverse_hybrid_videos.py.
        timeline_fps = float(self.fps)

        head_pose = np.asarray(
            arrays["obs_head_pose"][:declared_length], dtype=np.float32
        )
        head_pose_valid = np.all(np.isfinite(head_pose), axis=1) & (
            np.linalg.norm(head_pose[:, 3:7], axis=1) > 1e-8
        )
        if not np.all(head_pose_valid):
            invalid_count = int(np.count_nonzero(~head_pose_valid))
            raise ValueError(
                f"{episode_path} contains {invalid_count} invalid obs_head_pose frames"
            )
        camera_pose_world = _pose_wxyz_to_matrix(head_pose)
        hand_joints = []
        for hand in ("left", "right"):
            key = f"{hand}.obs_keypoints"
            if tracked_hands[hand]:
                joints = np.asarray(
                    arrays[key][:declared_length], dtype=np.float32
                ).reshape(declared_length, 21, 3)
            else:
                joints = np.zeros((declared_length, 21, 3), dtype=np.float32)
            hand_joints.append(joints)
        joints_world = np.stack(hand_joints, axis=1)
        wrist_pose_arrays = []
        for hand in ("left", "right"):
            if tracked_hands[hand]:
                poses = np.asarray(
                    arrays[f"{hand}.obs_wrist_pose"][:declared_length],
                    dtype=np.float32,
                )
            else:
                poses = np.zeros((declared_length, 7), dtype=np.float32)
            wrist_pose_arrays.append(poses)
        wrist_pose_world = np.stack(
            [_pose_wxyz_to_matrix(values) for values in wrist_pose_arrays],
            axis=1,
        )
        confidence = np.all(np.isfinite(joints_world), axis=-1).astype(np.float32)
        hand_present = np.any(np.abs(np.nan_to_num(joints_world)) > 1e-8, axis=(2, 3))
        confidence *= hand_present[:, :, None].astype(np.float32)

        intrinsics_by_camera = attrs.get("intrinsics")
        if not isinstance(intrinsics_by_camera, Mapping) or "front_1" not in intrinsics_by_camera:
            raise ValueError(f"{episode_path} is missing intrinsics.front_1")
        intrinsic = np.asarray(intrinsics_by_camera["front_1"], dtype=np.float32)
        if intrinsic.shape == (3, 4):
            intrinsic = intrinsic[:, :3]
        if intrinsic.shape != (3, 3):
            raise ValueError(
                f"{episode_path} intrinsics.front_1 must be 3x3 or 3x4, got "
                f"{intrinsic.shape}"
            )
        image_feature = (attrs.get("features") or {}).get("images.front_1") or {}
        image_shape = image_feature.get("shape")
        if not isinstance(image_shape, list) or len(image_shape) != 3:
            raise ValueError(f"{episode_path} has invalid images.front_1 feature metadata")
        annotations = _decode_annotations(arrays.get("annotations", ()))
        return {
            "camera_pose_world": camera_pose_world,
            "wrist_pose_world": wrist_pose_world,
            "joints_world": joints_world,
            "confidence": confidence,
            "intrinsic": intrinsic,
            "timestamps": np.arange(declared_length, dtype=np.float64) / timeline_fps,
            "attrs": attrs,
            "annotations": annotations,
            "image_height": int(image_shape[0]),
            "image_width": int(image_shape[1]),
            "source_fps": source_fps,
            "timeline_fps": timeline_fps,
            "confidence_source": "finite_nonzero_keypoints",
            "missing_hands": [
                hand for hand, tracked in tracked_hands.items() if not tracked
            ],
        }

    def convert_episode(self, episode_info: Dict, task_id: str) -> Dict:
        raw = self.load_episode_data(episode_info)
        length = len(raw["timestamps"])
        if self.max_frames_per_episode is not None:
            length = min(length, int(self.max_frames_per_episode))
        if length <= 0:
            raise ValueError(f"Empty EgoVerse episode: {episode_info['source_id']}")
        for key in (
            "camera_pose_world",
            "wrist_pose_world",
            "joints_world",
            "confidence",
            "timestamps",
        ):
            raw[key] = raw[key][:length]

        state = self.convert_to_canonical_d324(raw)
        canonical = raw["canonical_results"]
        hand_valid = np.asarray(canonical["hand_valid"], dtype=bool)
        state_mask = np.repeat(hand_valid, 162, axis=1).astype(np.float32)
        action = np.concatenate([state[1:], state[-1:]], axis=0)
        action_mask = np.concatenate(
            [state_mask[1:], np.zeros_like(state_mask[-1:])], axis=0
        )
        target_indices = np.minimum(np.arange(length, dtype=np.int64) + 1, length - 1)
        target_timestamps = raw["timestamps"][target_indices]
        canonical_fk_rmse = np.asarray(canonical["fk_rmse"], dtype=np.float32)
        quality_flags = compute_canonical_quality_flags(
            raw["camera_pose_world"],
            raw["wrist_pose_world"],
            raw["timestamps"],
            canonical_fk_rmse,
            canonical["rotation_jump_degrees"],
            max_canonical_fk_rmse_m=self.max_canonical_fk_rmse_m,
            max_rotation_jump_degrees=self.max_rotation_jump_degrees,
        )
        image_parameters = image_resize_crop_parameters(
            raw["image_width"], raw["image_height"], self.target_image_size
        )
        image_parameters["source_fps"] = raw["source_fps"]
        processed_intrinsic = transform_intrinsics(
            raw["intrinsic"], image_parameters
        )
        manifest = dict(episode_info.get("manifest_metadata") or {})
        attrs = raw["attrs"]
        task_description = str(
            manifest.get("task_description")
            or attrs.get("task_description")
            or episode_info.get("source_task")
            or task_id
        )
        split = deterministic_session_split(
            episode_info["source_id"],
            validation_percent=self.validation_percent,
            seed=self.split_seed,
        )

        root_metadata = Path(episode_info["hdf5_path"])
        image_metadata = Path(episode_info["video_path"])
        root_metadata_sha256 = (
            sha256_file(root_metadata) if self.checksum_sources else None
        )
        image_metadata_sha256 = (
            sha256_file(image_metadata) if self.checksum_sources else None
        )
        safe_source_attrs = {
            key: attrs.get(key)
            for key in (
                "embodiment",
                "total_frames",
                "fps",
                "task_name",
                "task_description",
                "duration",
                "environment_id",
                "scene_id",
                "scene_desc",
                "objects",
                "source_frame_start",
                "source_frame_end",
                "source_common_frames",
            )
            if key in attrs
        }
        metadata = {
            "source_id": episode_info["source_id"],
            "source_dataset": "EgoVerse",
            "source_task": episode_info.get("source_task"),
            "source_zarr": str(
                Path(episode_info["episode_path"]).relative_to(self.input_path)
            ),
            "source_metadata_sha256": root_metadata_sha256,
            "source_image_metadata_sha256": image_metadata_sha256,
            # Compatibility keys used by the inherited resume validator.
            "source_hdf5_sha256": root_metadata_sha256,
            "source_video_sha256": image_metadata_sha256,
            "source_hdf5_size": root_metadata.stat().st_size,
            "source_hdf5_mtime_ns": root_metadata.stat().st_mtime_ns,
            "source_video_size": image_metadata.stat().st_size,
            "source_video_mtime_ns": image_metadata.stat().st_mtime_ns,
            "session_id": episode_info["source_id"],
            "split": split,
            "task_description": task_description,
            "scene": manifest.get("scene") or attrs.get("scene_id"),
            "objects": manifest.get("objects") or attrs.get("objects", []),
            "manifest_metadata": manifest,
            "source_attributes": safe_source_attrs,
            "annotations": raw["annotations"],
            "camera_intrinsic_original": raw["intrinsic"].tolist(),
            "camera_intrinsic_processed": processed_intrinsic.tolist(),
            "image_transform": {
                key: _json_value(value)
                for key, value in image_parameters.items()
            },
            "video_source": {
                "storage": "zarr_v3_vlen_jpeg",
                "key": "images.front_1",
                "width": raw["image_width"],
                "height": raw["image_height"],
                "fps": raw["source_fps"],
                "num_frames": len(raw["timestamps"]),
            },
            "video_encoding": {
                "codec": "libx264",
                "crf": self.video_crf,
                "preset": self.video_preset,
                "pixel_format": "yuv420p",
                "gop": self.video_gop,
            },
            "confidence_source": raw["confidence_source"],
            "representation": REPRESENTATION_NAME,
            "canonical_skeleton": self._canonical_metadata(canonical),
            "quality_notes": [
                f"source_{hand}_hand_untracked"
                for hand in raw.get("missing_hands", [])
            ],
            "quality_flagged_ratio": float(np.mean(quality_flags != 0)),
        }
        return {
            "episode_id": episode_info["episode_id"],
            "source_id": episode_info["source_id"],
            "task_id": task_id,
            "num_frames": length,
            "timestamp": raw["timestamps"].astype(np.float32),
            "observation.state": state,
            "observation.state_valid_mask": state_mask,
            "valid_mask": state_mask,
            "action": action,
            "action_valid_mask": action_mask,
            "camera_pose_world": raw["camera_pose_world"],
            "wrist_pose_world": raw["wrist_pose_world"],
            "hand_joints_world": raw["joints_world"].reshape(length, 126),
            "hand_joint_confidence": raw["confidence"].reshape(length, 42),
            "action_target_frame_index": target_indices,
            "action_target_timestamp": target_timestamps.astype(np.float32),
            "canonical_fk_rmse": canonical_fk_rmse,
            "quality_flags": quality_flags,
            "video_source_path": Path(episode_info["episode_path"]),
            "image_parameters": image_parameters,
            "episode_metadata": metadata,
        }

    def _encode_video(
        self,
        source: Path,
        destination: Path,
        frame_count: int,
        parameters: Mapping[str, Any],
    ) -> None:
        if self.skip_videos:
            return
        images = asyncio.run(
            _read_zarr_array(Path(source) / "images.front_1")
        )
        if int(images.shape[0]) < int(frame_count):
            raise ValueError(
                f"{source} contains {images.shape[0]} images, requested {frame_count}"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix=destination.stem + ".",
            suffix=".tmp.mp4",
            dir=destination.parent,
        )
        os.close(fd)
        temporary = Path(temporary_name)
        filter_graph = (
            f"scale={parameters['resized_width']}:{parameters['resized_height']}:"
            "flags=lanczos,"
            f"crop={self.target_image_size}:{self.target_image_size}:"
            f"{parameters['crop_left']}:{parameters['crop_top']}"
        )
        command = [
            self.ffmpeg_binary,
            "-y",
            "-v",
            "error",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-framerate",
            str(parameters.get("source_fps", self.fps)),
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            filter_graph,
            "-frames:v",
            str(frame_count),
            "-c:v",
            "libx264",
            "-crf",
            str(self.video_crf),
            "-preset",
            self.video_preset,
            "-pix_fmt",
            "yuv420p",
            "-g",
            str(self.video_gop),
            "-keyint_min",
            str(self.video_gop),
            "-sc_threshold",
            "0",
            "-movflags",
            "+faststart",
            str(temporary),
        ]
        process = None
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            assert process.stdin is not None
            for frame_index in range(frame_count):
                process.stdin.write(_unwrap_zarr_bytes(images[frame_index]))
            process.stdin.close()
            stderr = (
                process.stderr.read().decode("utf-8", errors="replace")
                if process.stderr is not None
                else ""
            )
            return_code = process.wait()
            if return_code != 0:
                raise RuntimeError(
                    f"ffmpeg failed for {source} with code {return_code}: {stderr}"
                )
            encoded = probe_video(temporary, self.ffprobe_binary)
            if (
                encoded["codec_name"] != "h264"
                or encoded["width"] != self.target_image_size
                or encoded["height"] != self.target_image_size
                or (
                    encoded.get("num_frames") is not None
                    and int(encoded["num_frames"]) != int(frame_count)
                )
            ):
                raise RuntimeError(
                    f"Encoded video verification failed for {source}: {encoded}"
                )
            os.replace(temporary, destination)
        except Exception:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()
            raise
        finally:
            temporary.unlink(missing_ok=True)

    def _save_task_metadata(
        self,
        task_path: Path,
        task_id: str,
        episodes_meta: list[dict[str, Any]],
        state_stats: Any,
        action_stats: Any,
        *,
        completed: bool,
        expected_episodes: int,
    ) -> None:
        super()._save_task_metadata(
            task_path,
            task_id,
            episodes_meta,
            state_stats,
            action_stats,
            completed=completed,
            expected_episodes=expected_episodes,
        )
        task_path = Path(task_path)
        info_path = task_path / "meta" / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info["source_dataset"] = "EgoVerse"
        info["camera_alignment"] = {
            "enabled": False,
            "method": "source_egoverse_head_world",
        }
        self._atomic_json(info_path, info)

    def _task_worker_init_kwargs(self) -> dict[str, Any]:
        return {
            "input_path": str(self.input_path),
            "output_path": str(self.output_path),
            "apply_camera_alignment": False,
            "apply_augmentation": False,
            "target_image_size": self.target_image_size,
            "fps": self.fps,
            "num_workers": 1,
            "worker_device": "cpu",
            "parallel_mode": "serial",
            "start_from_task": None,
            "resume": self.resume,
            "manifest_name": self.manifest_name,
            "max_episodes_per_task": self.max_episodes_per_task,
            "max_frames_per_episode": self.max_frames_per_episode,
            "skip_videos": self.skip_videos,
            "convert_videos": self.convert_videos,
            "convert_actions": self.convert_actions,
            "video_manifest_name": self.video_manifest_name,
            "archive_legacy_actions": self.archive_legacy_actions,
            "shard_max_frames": self.shard_max_frames,
            "shard_max_episodes": self.shard_max_episodes,
            "validation_percent": self.validation_percent,
            "split_seed": self.split_seed,
            "confidence_threshold": self.confidence_threshold,
            "min_valid_joints": self.min_valid_joints,
            "max_canonical_fk_rmse_m": self.max_canonical_fk_rmse_m,
            "max_rotation_jump_degrees": self.max_rotation_jump_degrees,
            "canonical_smoothing_window": self.canonical_smoothing_window,
            "video_crf": self.video_crf,
            "video_preset": self.video_preset,
            "video_gop": self.video_gop,
            "ffmpeg_binary": self.ffmpeg_binary,
            "ffprobe_binary": self.ffprobe_binary,
            "checksum_sources": self.checksum_sources,
            "min_free_gb": self.min_free_gb,
        }

    def _convert_videos_only(
        self,
        tasks: dict[str, list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        from concurrent.futures import ThreadPoolExecutor

        from scripts.convert_egodex_videos_only import append_manifest
        from scripts.convert_egoverse_videos_only import (
            convert_one_video,
            install_indexed_jpeg_reader,
        )

        install_indexed_jpeg_reader()
        manifest_path = self.output_path / self.video_manifest_name
        jobs = [
            (task_id, episode_index, episode)
            for task_id, episodes in tasks.items()
            for episode_index, episode in enumerate(episodes)
        ]
        converted = skipped = completed = 0
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {
                executor.submit(
                    convert_one_video, self, task_id, episode_index, episode
                ): (task_id, episode["source_id"])
                for task_id, episode_index, episode in jobs
            }
            for future in as_completed(futures):
                record = future.result()
                append_manifest(manifest_path, record)
                completed += 1
                converted += int(record["status"] == "converted")
                skipped += int(record["status"] == "skipped")
                if completed % 10 == 0 or completed == len(jobs):
                    print(
                        f"[EgoVerse video-only] {completed}/{len(jobs)} "
                        f"converted={converted} skipped={skipped}",
                        flush=True,
                    )
        self._atomic_json(
            self.output_path / "_VIDEO_ONLY_SUCCESS.json",
            {
                "mode": "video_only",
                "tasks": len(tasks),
                "videos": len(jobs),
                "converted": converted,
                "skipped": skipped,
                "manifest": manifest_path.name,
                "completed_at": datetime.now().isoformat(timespec="seconds"),
            },
        )
        return [
            {
                "task_id": task_id,
                "num_episodes": len(episodes),
                "expected_episodes": len(episodes),
                "complete": True,
            }
            for task_id, episodes in tasks.items()
        ]

    def convert_dataset(self):
        self._preflight()
        tasks = self._resolve_start_task(self.identify_tasks())
        if not tasks:
            raise RuntimeError(
                f"No complete EgoVerse episodes found under {self.input_path}"
            )
        if not self.convert_actions:
            return self._convert_videos_only(tasks)
        self._ensure_output_contract()
        if not self.convert_videos:
            self._attach_existing_video_records(tasks)
        total_episodes = sum(len(episodes) for episodes in tasks.values())
        print(
            f"[EgoVerse conversion] tasks={len(tasks)} episodes={total_episodes} "
            f"output={self.output_path}",
            flush=True,
        )
        summaries_by_task: dict[str, dict[str, Any]] = {}
        use_task_parallel = self.num_workers > 1 and self.parallel_mode != "serial"
        if use_task_parallel:
            workers = min(self.num_workers, len(tasks))
            context = multiprocessing.get_context("spawn")
            init_kwargs = self._task_worker_init_kwargs()
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=context
            ) as executor:
                futures = {
                    executor.submit(
                        _convert_egoverse_task_worker,
                        init_kwargs,
                        task_id,
                        episodes,
                    ): task_id
                    for task_id, episodes in tasks.items()
                }
                for future in as_completed(futures):
                    task_id = futures[future]
                    summary = future.result()
                    summaries_by_task[task_id] = summary
                    print(
                        f"[EgoVerse conversion] completed task={task_id} "
                        f"episodes={summary['num_episodes']}/"
                        f"{summary['expected_episodes']}",
                        flush=True,
                    )
        else:
            for position, (task_id, episodes) in enumerate(tasks.items(), start=1):
                print(
                    f"[EgoVerse conversion] task={position}/{len(tasks)} "
                    f"name={task_id} episodes={len(episodes)}",
                    flush=True,
                )
                summaries_by_task[task_id] = self._convert_task(task_id, episodes)
        summaries = [summaries_by_task[task_id] for task_id in tasks]
        selection_config_path = (
            self.input_path / ".egoverse_state" / "selection_config.json"
        )
        selection_config = (
            json.loads(selection_config_path.read_text(encoding="utf-8"))
            if selection_config_path.is_file()
            else None
        )
        dataset_metadata = {
            "dataset_name": "EgoVerse",
            "version": "4.0",
            "data_schema": SCHEMA_NAME,
            "representation": REPRESENTATION_NAME,
            "task_list": summaries,
            "total_episodes": sum(item["num_episodes"] for item in summaries),
            "conversion_info": {
                "source_format": "egoverse_zarr_v3",
                "source_manifest": self.manifest_name,
                "source_selection": selection_config,
                "resolution": [384, 384],
                "video_codec": "h264",
                "converted_components": {
                    "video": self.convert_videos,
                    "action": self.convert_actions,
                },
                "video_manifest": (
                    self.video_manifest_name if not self.convert_videos else None
                ),
                "action_encoding": "direct_canonical_21_joint_geometry",
                "canonical_smoothing_window": self.canonical_smoothing_window,
                "split": {
                    "method": "episode_sha256",
                    "validation_percent": self.validation_percent,
                    "seed": self.split_seed,
                },
            },
        }
        self._atomic_json(self.output_path / "dataset_meta.json", dataset_metadata)
        success_path = self.output_path / "_SUCCESS.json"
        if all(item["complete"] for item in summaries):
            self._atomic_json(
                success_path,
                {
                    **dataset_metadata,
                    "completed_at": datetime.now().isoformat(timespec="seconds"),
                },
            )
        else:
            success_path.unlink(missing_ok=True)
        return summaries
