"""Streaming EgoDex to task-level LeRobot Canonical D324 camera-v4 conversion."""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np

from .base_converter import BaseDatasetConverter
from .canonical_hand_d324 import (
    REPRESENTATION_NAME,
    CanonicalSkeleton,
    decode_hand_fk,
    encode_bimanual_d324,
    fit_canonical_skeleton,
    rotation_6d_to_matrix,
    temporal_smooth_joints,
)
from .egodex_geometry import (
    SCHEMA_NAME,
    compute_canonical_quality_flags,
    deterministic_session_split,
    egodex_joint_names,
    image_resize_crop_parameters,
    probe_video,
    sha256_file,
    transform_intrinsics,
)


def _convert_egodex_task_worker(
    init_kwargs: dict[str, Any],
    task_id: str,
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Convert one task in an isolated process.

    EgoDex tasks have disjoint output directories, so task-level processes can
    safely own their parquet writers and ffmpeg jobs.
    """
    converter = EgoDexConverter(**init_kwargs)
    return converter._convert_task(task_id, episodes)


def _json_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _json_value(v) for k, v in value.items()}
    return value


class _RunningStats:
    def __init__(self, dim: int = 324, payload: Mapping[str, Any] | None = None):
        self.dim = dim
        self.count = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)
        self.minimum = np.full(dim, np.inf, dtype=np.float64)
        self.maximum = np.full(dim, -np.inf, dtype=np.float64)
        if payload:
            self.count = int(payload.get("count", 0))
            for key, target in (
                ("mean", "mean"), ("m2", "m2"),
                ("minimum", "minimum"), ("maximum", "maximum"),
            ):
                if key in payload:
                    setattr(self, target, np.asarray(payload[key], dtype=np.float64))

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64)
        if len(values) == 0:
            return
        block_count = len(values)
        block_mean = values.mean(axis=0)
        block_m2 = ((values - block_mean) ** 2).sum(axis=0)
        if self.count == 0:
            self.mean = block_mean
            self.m2 = block_m2
        else:
            delta = block_mean - self.mean
            total = self.count + block_count
            self.mean += delta * block_count / total
            self.m2 += block_m2 + delta**2 * self.count * block_count / total
        self.count += block_count
        self.minimum = np.minimum(self.minimum, values.min(axis=0))
        self.maximum = np.maximum(self.maximum, values.max(axis=0))

    def progress(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": self.mean.tolist(),
            "m2": self.m2.tolist(),
            "minimum": self.minimum.tolist(),
            "maximum": self.maximum.tolist(),
        }

    def final(self) -> dict[str, Any]:
        if self.count == 0:
            raise ValueError("Cannot finalize empty statistics")
        return {
            "mean": self.mean.astype(np.float32).tolist(),
            "std": np.sqrt(self.m2 / self.count).astype(np.float32).tolist(),
            "min": self.minimum.astype(np.float32).tolist(),
            "max": self.maximum.astype(np.float32).tolist(),
        }


class EgoDexConverter(BaseDatasetConverter):
    """EgoDex camera-v4 converter with direct Canonical D324 encoding."""

    REQUIRED_PARTS = tuple(f"part{i}" for i in range(1, 6))

    def __init__(
        self,
        *args,
        require_all_parts: bool = True,
        parts: Optional[Iterable[str]] = None,
        max_episodes_per_task: int | None = None,
        max_frames_per_episode: int | None = None,
        skip_videos: bool = False,
        convert_videos: bool = True,
        convert_actions: bool = True,
        video_manifest_name: str = "video_only_conversion_manifest.jsonl",
        archive_legacy_actions: bool = False,
        shard_max_frames: int = 250_000,
        shard_max_episodes: int = 512,
        validation_percent: int = 1,
        split_seed: int = 42,
        confidence_threshold: float = 0.05,
        min_valid_joints: int = 12,
        max_canonical_fk_rmse_m: float = 0.02,
        max_rotation_jump_degrees: float = 90.0,
        canonical_smoothing_window: int = 5,
        # Legacy v3 options are accepted but intentionally unused so old
        # launch commands fail safe into the new representation.
        max_fit_rmse_m: float | None = None,
        mano_batch_size: int | None = None,
        mano_shape_sample_frames: int | None = None,
        mano_shape_iterations: int | None = None,
        mano_pose_iterations: int | None = None,
        video_crf: int = 18,
        video_preset: str = "medium",
        video_gop: int = 30,
        ffmpeg_binary: str = "ffmpeg",
        ffprobe_binary: str = "ffprobe",
        checksum_sources: bool = True,
        min_free_gb: float = 100.0,
        **kwargs,
    ) -> None:
        kwargs["target_image_size"] = int(kwargs.get("target_image_size", 384))
        # Canonical encoding is NumPy geometry and must not initialize CUDA or
        # reserve a GPU merely because the legacy base class supports MANO.
        kwargs["worker_device"] = kwargs.get("worker_device") or "cpu"
        super().__init__(*args, **kwargs)
        if self.target_image_size != 384:
            raise ValueError("EgoDex V-JEPA2.1 conversion requires target_image_size=384")
        self.require_all_parts = bool(require_all_parts)
        self.parts = (
            tuple(dict.fromkeys(str(part) for part in parts))
            if parts is not None
            else None
        )
        invalid_parts = [
            part for part in self.parts or () if part not in self.REQUIRED_PARTS
        ]
        if invalid_parts:
            raise ValueError(
                f"Unsupported EgoDex parts {invalid_parts}; expected a subset of "
                f"{list(self.REQUIRED_PARTS)}"
            )
        if self.parts == ():
            raise ValueError("EgoDex parts cannot be empty")
        self.max_episodes_per_task = max_episodes_per_task
        self.max_frames_per_episode = max_frames_per_episode
        self.skip_videos = bool(skip_videos)
        self.convert_videos = bool(convert_videos) and not self.skip_videos
        self.convert_actions = bool(convert_actions)
        self.video_manifest_name = str(video_manifest_name)
        self.archive_legacy_actions = bool(archive_legacy_actions)
        if not self.convert_videos and not self.convert_actions:
            raise ValueError("At least one of convert_videos/convert_actions must be enabled")
        self.shard_max_frames = int(shard_max_frames)
        self.shard_max_episodes = int(shard_max_episodes)
        self.validation_percent = int(validation_percent)
        self.split_seed = int(split_seed)
        self.confidence_threshold = float(confidence_threshold)
        self.min_valid_joints = int(min_valid_joints)
        self.max_canonical_fk_rmse_m = float(max_canonical_fk_rmse_m)
        self.max_rotation_jump_degrees = float(max_rotation_jump_degrees)
        self.canonical_smoothing_window = int(canonical_smoothing_window)
        if (
            self.canonical_smoothing_window < 1
            or self.canonical_smoothing_window % 2 == 0
        ):
            raise ValueError("canonical_smoothing_window must be a positive odd integer")
        self.video_crf = int(video_crf)
        self.video_preset = str(video_preset)
        self.video_gop = int(video_gop)
        self.ffmpeg_binary = str(ffmpeg_binary)
        self.ffprobe_binary = str(ffprobe_binary)
        self.checksum_sources = bool(checksum_sources)
        self.min_free_gb = float(min_free_gb)

    def _extracted_root(self) -> Path:
        candidate = self.input_path / "extracted"
        return candidate if candidate.is_dir() else self.input_path

    @staticmethod
    def _part_directory_fingerprint(part_dir: Path) -> list[dict[str, Any]]:
        """Cheaply detect task-directory additions, removals, or file-list changes."""
        fingerprint = []
        for task_dir in sorted(path for path in part_dir.iterdir() if path.is_dir()):
            stat = task_dir.stat()
            fingerprint.append(
                {
                    "name": task_dir.name,
                    "mtime_ns": int(stat.st_mtime_ns),
                }
            )
        return fingerprint

    def _load_preflight_cache(self, root: Path) -> dict[str, Any]:
        cache_path = self.output_path / ".egodex_preflight_cache.json"
        try:
            with cache_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError, TypeError):
            return {}
        if (
            payload.get("schema_version") != 1
            or payload.get("source_root") != str(root.resolve())
        ):
            return {}
        return payload

    def _ensure_output_contract(self) -> None:
        """Refuse to mix or overwrite legacy MANO v3 output in-place."""

        for metadata_name in ("dataset_meta.json", "_SUCCESS.json"):
            metadata_path = self.output_path / metadata_name
            if not metadata_path.is_file():
                continue
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError) as exc:
                raise RuntimeError(
                    f"Cannot verify existing output contract: {metadata_path}"
                ) from exc
            schema = metadata.get("data_schema")
            representation = metadata.get("representation")
            if schema != SCHEMA_NAME or representation != REPRESENTATION_NAME:
                if (
                    getattr(self, "archive_legacy_actions", False)
                    and getattr(self, "convert_actions", True)
                    and not getattr(self, "convert_videos", True)
                ):
                    archive = self.output_path / "_legacy_mano_v3" / "_root_metadata"
                    archive.mkdir(parents=True, exist_ok=True)
                    destination = archive / metadata_name
                    if destination.exists():
                        raise RuntimeError(
                            f"Legacy metadata archive already exists: {destination}"
                        )
                    os.replace(metadata_path, destination)
                    continue
                raise RuntimeError(
                    "Existing output uses a different action representation "
                    f"(schema={schema!r}, representation={representation!r}). "
                    "Choose a fresh camera-v4 output directory; legacy MANO v3 "
                    "data will not be overwritten in place."
                )

    def _load_video_manifest_records(self) -> dict[str, dict[str, Any]]:
        """Load the latest committed video record for every source episode."""

        manifest_path = self.output_path / self.video_manifest_name
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Action-only conversion requires video manifest: {manifest_path}"
            )
        records: dict[str, dict[str, Any]] = {}
        with manifest_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                try:
                    record = json.loads(line)
                    source_id = str(record["source_id"])
                    video_file = str(record["video_file"])
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise ValueError(
                        f"Invalid video manifest record at "
                        f"{manifest_path}:{line_number}"
                    ) from exc
                if record.get("status") in {"converted", "skipped"}:
                    record["source_id"] = source_id
                    record["video_file"] = video_file
                    records[source_id] = record
        return records

    def _attach_existing_video_records(
        self,
        tasks: Mapping[str, list[dict[str, Any]]],
    ) -> None:
        """Attach stable video episode ids to action-only conversion jobs."""

        records = self._load_video_manifest_records()
        missing: list[str] = []
        seen_indices: dict[str, dict[int, str]] = defaultdict(dict)
        for task_id, episodes in tasks.items():
            for episode in episodes:
                source_id = str(episode["source_id"])
                record = records.get(source_id)
                if record is None:
                    missing.append(source_id)
                    continue
                if str(record.get("task_id")) != task_id:
                    raise ValueError(
                        f"Video manifest task mismatch for {source_id}: "
                        f"{record.get('task_id')!r} != {task_id!r}"
                    )
                episode_index = int(record["episode_index"])
                previous = seen_indices[task_id].get(episode_index)
                if previous is not None and previous != source_id:
                    raise ValueError(
                        f"Video manifest index collision in {task_id}: "
                        f"{episode_index} is used by {previous} and {source_id}"
                    )
                seen_indices[task_id][episode_index] = source_id
                relative_video = Path(str(record["video_file"]))
                if relative_video.is_absolute() or ".." in relative_video.parts:
                    raise ValueError(
                        f"Unsafe video path in manifest for {source_id}: "
                        f"{relative_video}"
                    )
                episode["_output_episode_index"] = episode_index
                episode["_existing_video_file"] = str(relative_video)
                episode["_existing_video_num_frames"] = int(record["num_frames"])
        if missing:
            preview = ", ".join(missing[:8])
            raise RuntimeError(
                f"Action-only conversion is missing {len(missing)} committed "
                f"videos in {self.video_manifest_name}; examples: {preview}"
            )

    def _archive_incompatible_task_actions(self, task_path: Path) -> None:
        """Move legacy action/parquet state aside while preserving videos."""

        data_path = task_path / "data"
        meta_path = task_path / "meta"
        info_path = meta_path / "info.json"
        incompatible = False
        if info_path.is_file():
            info = json.loads(info_path.read_text(encoding="utf-8"))
            incompatible = (
                info.get("data_schema") != SCHEMA_NAME
                or info.get("representation") != REPRESENTATION_NAME
            )
        elif data_path.exists() or meta_path.exists():
            incompatible = True
        if not incompatible:
            return
        if not self.archive_legacy_actions:
            raise RuntimeError(
                f"{task_path} contains legacy action data. Enable "
                "archive_legacy_actions to preserve it before v4 conversion."
            )
        archive = self.output_path / "_legacy_mano_v3" / task_path.name
        if archive.exists():
            # A failed/interrupted v4 attempt may already have archived the
            # legacy tree and then created fresh data/meta directories before
            # it reached the first committed parquet shard.  Do not try to
            # archive those directories a second time.  _load_task_progress()
            # below remains responsible for rejecting mixed or non-canonical
            # records, so this is resumable without weakening the contract.
            if (archive / "data").exists() or (archive / "meta").exists():
                return
            raise RuntimeError(f"Legacy action archive is incomplete: {archive}")
        archive.mkdir(parents=True)
        for source in (data_path, meta_path):
            if source.exists():
                shutil.move(str(source), str(archive / source.name))

    def _preflight(self) -> None:
        root = self._extracted_root()
        selected_parts = getattr(self, "parts", None)
        present = {path.name for path in root.glob("part*") if path.is_dir()}
        required = selected_parts or self.REQUIRED_PARTS
        missing = [part for part in required if part not in present]
        print(
            f"[EgoDex preflight] root={root} present={sorted(present)} "
            f"selected={list(selected_parts) if selected_parts else 'all'} "
            f"missing={missing} require_all_parts={self.require_all_parts}",
            flush=True,
        )
        if missing and (selected_parts is not None or self.require_all_parts):
            raise RuntimeError(
                f"Required EgoDex source parts are missing: {missing}."
            )
        cache = self._load_preflight_cache(root)
        cached_parts = cache.get("parts", {})
        verified_parts: dict[str, Any] = dict(cached_parts)
        pairing_errors = []
        part_dirs = sorted(
            path
            for path in root.glob("part*")
            if path.is_dir()
            and (selected_parts is None or path.name in selected_parts)
        )
        for part_dir in part_dirs:
            fingerprint = self._part_directory_fingerprint(part_dir)
            cached = cached_parts.get(part_dir.name, {})
            if (
                cached.get("verified")
                and cached.get("directory_fingerprint") == fingerprint
            ):
                verified_parts[part_dir.name] = cached
                print(
                    f"[EgoDex preflight] {part_dir.name}: cached pairing/signatures OK "
                    f"hdf5={cached.get('hdf5_count', '?')} "
                    f"mp4={cached.get('mp4_count', '?')}",
                    flush=True,
                )
                continue
            hdf5_paths = sorted(part_dir.glob("*/*.hdf5"))
            video_paths = sorted(part_dir.glob("*/*.mp4"))
            print(
                f"[EgoDex preflight] {part_dir.name}: "
                f"hdf5={len(hdf5_paths)} mp4={len(video_paths)}",
                flush=True,
            )
            hdf5 = {path.relative_to(part_dir).with_suffix("") for path in hdf5_paths}
            videos = {path.relative_to(part_dir).with_suffix("") for path in video_paths}
            missing_video = sorted(hdf5 - videos)
            missing_annotation = sorted(videos - hdf5)
            unreadable_hdf5 = 0
            unreadable_video = 0
            for index, path in enumerate(hdf5_paths, start=1):
                try:
                    with path.open("rb") as handle:
                        unreadable_hdf5 += handle.read(8) != b"\x89HDF\r\n\x1a\n"
                except OSError:
                    unreadable_hdf5 += 1
                if index % 5000 == 0 or index == len(hdf5_paths):
                    print(
                        f"[EgoDex preflight] {part_dir.name} HDF5 "
                        f"{index}/{len(hdf5_paths)} unreadable={unreadable_hdf5}",
                        flush=True,
                    )
            for index, path in enumerate(video_paths, start=1):
                try:
                    with path.open("rb") as handle:
                        unreadable_video += handle.read(12)[4:8] != b"ftyp"
                except OSError:
                    unreadable_video += 1
                if index % 5000 == 0 or index == len(video_paths):
                    print(
                        f"[EgoDex preflight] {part_dir.name} MP4 "
                        f"{index}/{len(video_paths)} unreadable={unreadable_video}",
                        flush=True,
                    )
            if (
                missing_video
                or missing_annotation
                or unreadable_hdf5
                or unreadable_video
            ):
                pairing_errors.append(
                    f"{part_dir.name}: missing_video={len(missing_video)}, "
                    f"missing_hdf5={len(missing_annotation)}, "
                    f"unreadable_hdf5={unreadable_hdf5}, "
                    f"unreadable_video={unreadable_video}"
                )
            else:
                verified_parts[part_dir.name] = {
                    "verified": True,
                    "hdf5_count": len(hdf5_paths),
                    "mp4_count": len(video_paths),
                    "directory_fingerprint": fingerprint,
                    "verified_at": datetime.now().isoformat(timespec="seconds"),
                }
                print(
                    f"[EgoDex preflight] {part_dir.name}: pairing/signatures OK",
                    flush=True,
                )
        if pairing_errors and self.require_all_parts:
            raise RuntimeError(
                "EgoDex HDF5/MP4 pairing preflight failed: " + "; ".join(pairing_errors)
            )
        if pairing_errors:
            print(
                "[EgoDex preflight] WARNING: " + "; ".join(pairing_errors),
                flush=True,
            )
        self._atomic_json(
            self.output_path / ".egodex_preflight_cache.json",
            {
                "schema_version": 1,
                "source_root": str(root.resolve()),
                "parts": verified_parts,
                "note": (
                    "A part is revalidated when its task-directory list or directory "
                    "mtime changes. Delete this file to force a full signature scan."
                ),
            },
        )
        if getattr(self, "convert_videos", not self.skip_videos):
            for binary in (self.ffmpeg_binary, self.ffprobe_binary):
                if shutil.which(binary) is None:
                    raise RuntimeError(f"Required video binary is unavailable: {binary}")
        free_gb = shutil.disk_usage(self.output_path).free / 1024**3
        if free_gb < self.min_free_gb:
            raise RuntimeError(
                f"Only {free_gb:.1f} GiB free at {self.output_path}; "
                f"EgoDex conversion requires at least {self.min_free_gb:.1f} GiB."
            )
        print(
            f"[EgoDex preflight] complete: free_space={free_gb:.1f} GiB",
            flush=True,
        )

    def identify_tasks(self) -> Dict[str, List[Dict]]:
        tasks: dict[str, list[dict[str, Any]]] = defaultdict(list)
        root = self._extracted_root()
        selected_parts = getattr(self, "parts", None)
        for part_dir in sorted(
            path
            for path in root.glob("part*")
            if path.is_dir()
            and (selected_parts is None or path.name in selected_parts)
        ):
            for hdf5_path in sorted(part_dir.glob("*/*.hdf5")):
                video_path = hdf5_path.with_suffix(".mp4")
                if not video_path.exists():
                    continue
                task_id = hdf5_path.parent.name
                source_id = f"{part_dir.name}/{task_id}/{hdf5_path.stem}"
                tasks[task_id].append(
                    {
                        "episode_id": source_id.replace("/", "__"),
                        "source_id": source_id,
                        "part": part_dir.name,
                        "task_id": task_id,
                        "hdf5_path": str(hdf5_path),
                        "video_path": str(video_path),
                    }
                )
        if self.max_episodes_per_task is not None:
            tasks = {
                task: episodes[: int(self.max_episodes_per_task)]
                for task, episodes in tasks.items()
            }
        return dict(sorted(tasks.items()))

    def _read_hand(
        self,
        handle: Any,
        hand: str,
        length: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        names = egodex_joint_names(hand)
        positions = np.zeros((length, 21, 3), dtype=np.float32)
        confidence = np.zeros((length, 21), dtype=np.float32)
        confidence_group = handle.get("confidences")
        for index, name in enumerate(names):
            transform = np.asarray(handle[f"transforms/{name}"][:length], dtype=np.float32)
            positions[:, index] = transform[:, :3, 3]
            if confidence_group is not None and name in confidence_group:
                confidence[:, index] = np.asarray(confidence_group[name][:length], dtype=np.float32)
            else:
                confidence[:, index] = np.all(np.isfinite(positions[:, index]), axis=-1).astype(np.float32)
        return positions, confidence

    def load_episode_data(self, episode_info: Dict) -> Dict:
        try:
            import h5py
        except ImportError as exc:
            raise ImportError("EgoDex conversion requires h5py") from exc
        hdf5_path = Path(episode_info["hdf5_path"])
        with h5py.File(hdf5_path, "r") as handle:
            camera = np.asarray(handle["transforms/camera"], dtype=np.float32)
            length = len(camera)
            intrinsic, intrinsic_note = self._normalize_camera_intrinsic(
                np.asarray(handle["camera/intrinsic"], dtype=np.float32)
            )
            left_joints, left_conf = self._read_hand(handle, "left", length)
            right_joints, right_conf = self._read_hand(handle, "right", length)
            wrists = np.stack(
                [
                    np.asarray(handle["transforms/leftHand"][:length], dtype=np.float32),
                    np.asarray(handle["transforms/rightHand"][:length], dtype=np.float32),
                ],
                axis=1,
            )
            attrs = {str(key): _json_value(value) for key, value in handle.attrs.items()}
            confidence_source = "hdf5" if "confidences" in handle else "missing"
        fps = float(self.fps)
        timestamps = np.arange(length, dtype=np.float64) / fps
        return {
            "camera_pose_world": camera,
            "wrist_pose_world": wrists,
            "joints_world": np.stack([left_joints, right_joints], axis=1),
            "confidence": np.stack([left_conf, right_conf], axis=1),
            "intrinsic": intrinsic,
            "intrinsic_note": intrinsic_note,
            "timestamps": timestamps,
            "attrs": attrs,
            "confidence_source": confidence_source,
        }

    @staticmethod
    def _normalize_camera_intrinsic(
        intrinsic: np.ndarray,
    ) -> tuple[np.ndarray, str | None]:
        """Normalize the rare row-vector/transposed EgoDex intrinsic layout."""

        matrix = np.asarray(intrinsic, dtype=np.float32)
        if matrix.shape != (3, 3):
            raise ValueError(
                f"EgoDex camera intrinsic must have shape (3, 3), got {matrix.shape}"
            )
        standard_principal = matrix[:2, 2]
        transposed_principal = matrix[2, :2]
        standard_valid = bool(
            np.all(np.isfinite(standard_principal))
            and np.all(standard_principal > 0)
        )
        transposed_valid = bool(
            np.all(np.isfinite(transposed_principal))
            and np.all(transposed_principal > 0)
        )
        if not standard_valid and transposed_valid:
            return (
                matrix.T.copy(),
                "camera_intrinsic_transposed_source_corrected",
            )
        return matrix, None

    @staticmethod
    def _world_points_to_camera(
        points_world: np.ndarray,
        camera_pose_world: np.ndarray,
    ) -> np.ndarray:
        rotation = camera_pose_world[:, :3, :3]
        translation = camera_pose_world[:, :3, 3]
        return np.einsum(
            "nij,nkj->nki",
            np.transpose(rotation, (0, 2, 1)),
            points_world - translation[:, None],
        ).astype(np.float32)

    @staticmethod
    def _rotation_jump_degrees(
        d162: np.ndarray,
        valid: np.ndarray,
    ) -> np.ndarray:
        """Maximum geodesic rotation delta across palm and 15 finger joints."""

        values = np.asarray(d162, dtype=np.float32)
        valid = np.asarray(valid, dtype=bool)
        rotations_6d = np.concatenate(
            [
                values[:, :90].reshape(len(values), 15, 6),
                values[:, 90:96, None].transpose(0, 2, 1),
            ],
            axis=1,
        )
        rotations = rotation_6d_to_matrix(rotations_6d)
        jumps = np.full(len(values), np.nan, dtype=np.float32)
        if len(values) == 0:
            return jumps
        jumps[0] = 0.0 if valid[0] else np.nan
        pair_valid = valid[1:] & valid[:-1]
        if np.any(pair_valid):
            relative = np.einsum(
                "tnji,tnjk->tnik",
                rotations[:-1][pair_valid],
                rotations[1:][pair_valid],
            )
            cosine = np.clip(
                (np.trace(relative, axis1=-2, axis2=-1) - 1.0) * 0.5,
                -1.0,
                1.0,
            )
            deltas = np.degrees(np.arccos(cosine))
            jumps[np.flatnonzero(pair_valid) + 1] = np.max(deltas, axis=1)
        return jumps

    @staticmethod
    def _empty_canonical_skeleton() -> CanonicalSkeleton:
        return CanonicalSkeleton(
            mcp_offsets=np.zeros((5, 3), dtype=np.float32),
            phalanx_lengths=np.zeros((5, 3), dtype=np.float32),
        )

    def convert_to_canonical_d324(self, hand_data: Dict) -> np.ndarray:
        """Directly encode source 21-joint geometry without MANO optimization."""

        camera = np.asarray(hand_data["camera_pose_world"], dtype=np.float32)
        joints_world = np.asarray(hand_data["joints_world"], dtype=np.float32)
        confidence = np.asarray(hand_data["confidence"], dtype=np.float32)
        joints_camera = np.stack(
            [
                self._world_points_to_camera(joints_world[:, hand_index], camera)
                for hand_index in range(2)
            ],
            axis=1,
        )
        finite = np.all(np.isfinite(joints_camera), axis=-1)
        nonzero = np.linalg.norm(joints_camera, axis=-1) > 1e-8
        confident = np.isfinite(confidence) & (
            confidence >= self.confidence_threshold
        )
        source_joint_valid = finite & nonzero & confident
        candidate_valid = (
            np.sum(source_joint_valid, axis=-1) >= self.min_valid_joints
        )

        rotation_joints = np.stack(
            [
                temporal_smooth_joints(
                    joints_camera[:, hand_index],
                    candidate_valid[:, hand_index],
                    median_window=self.canonical_smoothing_window,
                )
                for hand_index in range(2)
            ],
            axis=1,
        )
        state, hand_valid = encode_bimanual_d324(
            joints_camera,
            candidate_valid,
            rotation_joints,
        )

        skeletons: list[CanonicalSkeleton] = []
        reconstructed = np.zeros_like(joints_camera)
        fk_rmse = np.full((len(state), 2), np.nan, dtype=np.float32)
        rotation_jumps = np.full((len(state), 2), np.nan, dtype=np.float32)
        for hand_index in range(2):
            if np.any(hand_valid[:, hand_index]):
                skeleton = fit_canonical_skeleton(
                    rotation_joints[:, hand_index],
                    hand_valid[:, hand_index],
                )
                decoded, decoded_valid = decode_hand_fk(
                    state[:, hand_index * 162 : (hand_index + 1) * 162],
                    skeleton,
                )
                valid = hand_valid[:, hand_index] & decoded_valid
                reconstructed[:, hand_index] = decoded
                error = np.linalg.norm(
                    decoded[valid] - joints_camera[valid, hand_index],
                    axis=-1,
                )
                fk_rmse[valid, hand_index] = np.sqrt(
                    np.mean(np.square(error), axis=1)
                )
            else:
                skeleton = self._empty_canonical_skeleton()
            skeletons.append(skeleton)
            rotation_jumps[:, hand_index] = self._rotation_jump_degrees(
                state[:, hand_index * 162 : (hand_index + 1) * 162],
                hand_valid[:, hand_index],
            )

        hand_data["canonical_results"] = {
            "joints_camera": joints_camera,
            "rotation_joints_camera": rotation_joints,
            "source_joint_valid": source_joint_valid,
            "hand_valid": hand_valid,
            "skeletons": skeletons,
            "reconstructed_joints_camera": reconstructed,
            "fk_rmse": fk_rmse,
            "rotation_jump_degrees": rotation_jumps,
        }
        return state

    def convert_to_mano_d162(self, mano_data: Dict) -> np.ndarray:
        """Satisfy the legacy base-class API with the v4 canonical encoder.

        Production code calls :meth:`convert_to_canonical_d324` explicitly.
        The historical method name remains only because it is still abstract on
        ``BaseDatasetConverter`` and is not a claim that this output is MANO.
        """

        return self.convert_to_canonical_d324(mano_data)

    @staticmethod
    def _canonical_metadata(results: Mapping[str, Any]) -> dict[str, Any]:
        def finite_stat(values: np.ndarray, percentile: float) -> float | None:
            finite = np.asarray(values, dtype=np.float32)
            finite = finite[np.isfinite(finite)]
            return (
                float(np.percentile(finite, percentile))
                if len(finite)
                else None
            )

        hand_valid = np.asarray(results["hand_valid"], dtype=bool)
        fk_rmse = np.asarray(results["fk_rmse"], dtype=np.float32)
        jumps = np.asarray(results["rotation_jump_degrees"], dtype=np.float32)
        skeletons: list[CanonicalSkeleton] = list(results["skeletons"])
        return {
            "representation": REPRESENTATION_NAME,
            "rotation_source": "smoothed_21_joint_geometry",
            "position_source": "raw_21_joint_geometry",
            "twist_convention": "parallel_transport",
            "smoothing": "robust_median_then_triangular",
            "hands": {
                hand: {
                    "mcp_offsets": skeletons[index].mcp_offsets.tolist(),
                    "phalanx_lengths": skeletons[index].phalanx_lengths.tolist(),
                    "valid_ratio": float(np.mean(hand_valid[:, index])),
                    "fk_rmse_median_m": finite_stat(fk_rmse[:, index], 50),
                    "fk_rmse_p95_m": finite_stat(fk_rmse[:, index], 95),
                    "rotation_jump_p95_degrees": finite_stat(
                        jumps[:, index], 95
                    ),
                    "rotation_jump_max_degrees": finite_stat(
                        jumps[:, index], 100
                    ),
                }
                for index, hand in enumerate(("left", "right"))
            },
        }

    def _align_video_length(
        self,
        video_path: Path,
        annotation_frames: int,
        *,
        existing_video_frames: int | None = None,
        intrinsic: np.ndarray | None = None,
    ) -> tuple[dict[str, Any], int, list[str]]:
        if existing_video_frames is not None:
            difference = int(existing_video_frames) - int(annotation_frames)
            if abs(difference) > 1:
                raise ValueError(
                    f"existing video/annotation frame mismatch for {video_path}: "
                    f"video={existing_video_frames}, annotation={annotation_frames}"
                )
            intrinsic_array = np.asarray(intrinsic, dtype=np.float32)
            width = int(round(2.0 * float(intrinsic_array[0, 2])))
            height = int(round(2.0 * float(intrinsic_array[1, 2])))
            notes = [] if difference == 0 else [
                f"trimmed_tail_frame_difference={difference}"
            ]
            if width <= 0 or height <= 0:
                source_probe = probe_video(video_path, self.ffprobe_binary)
                width = int(source_probe["width"])
                height = int(source_probe["height"])
                notes.append(
                    "source_video_dimensions_probed_invalid_intrinsic_principal_point"
                )
            return (
                {
                    "width": width,
                    "height": height,
                    "fps": float(self.fps),
                    "num_frames": int(existing_video_frames),
                    "codec_name": "h264_reused",
                },
                min(int(existing_video_frames), int(annotation_frames)),
                notes,
            )
        if self.skip_videos:
            return {
                "width": 1920, "height": 1080, "fps": float(self.fps),
                "num_frames": annotation_frames, "codec_name": "skipped",
            }, annotation_frames, ["video_skipped"]
        probe = probe_video(video_path, self.ffprobe_binary)
        video_frames = probe.get("num_frames")
        if video_frames is None:
            raise ValueError(f"Could not determine frame count for {video_path}")
        difference = int(video_frames) - int(annotation_frames)
        if abs(difference) > 1:
            raise ValueError(
                f"video/annotation frame mismatch for {video_path}: "
                f"video={video_frames}, annotation={annotation_frames}"
            )
        aligned = min(int(video_frames), int(annotation_frames))
        notes = [] if difference == 0 else [f"trimmed_tail_frame_difference={difference}"]
        return probe, aligned, notes

    def _encode_video(
        self,
        source: Path,
        destination: Path,
        frame_count: int,
        parameters: Mapping[str, Any],
    ) -> None:
        if not getattr(self, "convert_videos", True) or self.skip_videos:
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix=destination.stem + ".", suffix=".tmp.mp4", dir=destination.parent
        )
        os.close(fd)
        temporary = Path(temporary_name)
        filter_graph = (
            f"scale={parameters['resized_width']}:{parameters['resized_height']}:flags=lanczos,"
            f"crop={self.target_image_size}:{self.target_image_size}:"
            f"{parameters['crop_left']}:{parameters['crop_top']}"
        )
        command = [
            self.ffmpeg_binary, "-y", "-v", "error", "-i", str(source),
            "-map", "0:v:0", "-an", "-vf", filter_graph,
            "-frames:v", str(frame_count), "-c:v", "libx264",
            "-crf", str(self.video_crf), "-preset", self.video_preset,
            "-pix_fmt", "yuv420p", "-g", str(self.video_gop),
            "-keyint_min", str(self.video_gop), "-sc_threshold", "0",
            "-vsync", "0", "-movflags", "+faststart", str(temporary),
        ]
        try:
            subprocess.run(command, check=True)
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
        finally:
            temporary.unlink(missing_ok=True)

    def convert_episode(self, episode_info: Dict, task_id: str) -> Dict:
        raw = self.load_episode_data(episode_info)
        video_path = Path(episode_info["video_path"])
        if "_existing_video_num_frames" in episode_info:
            video_probe, length, qc_notes = self._align_video_length(
                video_path,
                len(raw["timestamps"]),
                existing_video_frames=episode_info["_existing_video_num_frames"],
                intrinsic=raw["intrinsic"],
            )
        else:
            video_probe, length, qc_notes = self._align_video_length(
                video_path, len(raw["timestamps"])
            )
        if raw.get("intrinsic_note"):
            qc_notes.append(str(raw["intrinsic_note"]))
        max_frames = getattr(self, "max_frames_per_episode", None)
        if max_frames is not None:
            length = min(length, int(max_frames))
        for key in ("camera_pose_world", "wrist_pose_world", "joints_world", "confidence", "timestamps"):
            raw[key] = raw[key][:length]
        source_fps = float(video_probe.get("fps") or self.fps)
        raw["timestamps"] = np.arange(length, dtype=np.float64) / source_fps
        raw["video_probe"] = video_probe
        state = self.convert_to_canonical_d324(raw)
        canonical = raw["canonical_results"]
        hand_valid = np.asarray(canonical["hand_valid"], dtype=bool)
        state_mask = np.repeat(hand_valid, 162, axis=1).astype(np.float32)
        action = np.concatenate([state[1:], state[-1:]], axis=0)
        action_mask = np.concatenate([state_mask[1:], np.zeros_like(state_mask[-1:])], axis=0)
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
        params = image_resize_crop_parameters(
            int(video_probe["width"]), int(video_probe["height"]), self.target_image_size
        )
        processed_intrinsic = transform_intrinsics(raw["intrinsic"], params)
        attrs = raw["attrs"]
        selected = str(attrs.get("which_llm_description", "1")).strip()
        task_description = attrs.get(
            "llm_description2" if selected == "2" else "llm_description",
            attrs.get("description2" if selected == "2" else "description", task_id),
        )
        session_id = str(attrs.get("session_name", episode_info["source_id"]))
        split = deterministic_session_split(
            session_id,
            validation_percent=self.validation_percent,
            seed=self.split_seed,
        )

        metadata = {
            "source_id": episode_info["source_id"],
            "source_part": episode_info["part"],
            "source_hdf5": str(Path(episode_info["hdf5_path"]).relative_to(self.input_path)),
            "source_video": str(video_path.relative_to(self.input_path)),
            "source_hdf5_sha256": sha256_file(episode_info["hdf5_path"]) if self.checksum_sources else None,
            "source_video_sha256": sha256_file(video_path) if self.checksum_sources else None,
            "source_hdf5_size": Path(episode_info["hdf5_path"]).stat().st_size,
            "source_hdf5_mtime_ns": Path(episode_info["hdf5_path"]).stat().st_mtime_ns,
            "source_video_size": video_path.stat().st_size,
            "source_video_mtime_ns": video_path.stat().st_mtime_ns,
            "session_id": session_id,
            "split": split,
            "task_description": task_description,
            "llm_description": attrs.get("llm_description"),
            "llm_description2": attrs.get("llm_description2"),
            "which_llm_description": selected,
            "objects": attrs.get("llm_objects", []),
            "verbs": attrs.get("llm_verbs", []),
            "environment": attrs.get("environment"),
            "source_attributes": attrs,
            "camera_intrinsic_original": raw["intrinsic"].tolist(),
            "camera_intrinsic_processed": processed_intrinsic.tolist(),
            "image_transform": {
                key: _json_value(value)
                for key, value in params.items()
            },
            "video_source": video_probe,
            "video_encoding": {
                "codec": "libx264", "crf": self.video_crf,
                "preset": self.video_preset, "pixel_format": "yuv420p",
                "gop": self.video_gop,
            },
            "confidence_source": raw["confidence_source"],
            "representation": REPRESENTATION_NAME,
            "canonical_skeleton": self._canonical_metadata(canonical),
            "quality_notes": qc_notes,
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
            "video_source_path": video_path,
            "image_parameters": params,
            "episode_metadata": metadata,
        }

    @staticmethod
    def _parquet_schema():
        import pyarrow as pa

        vector = lambda size: pa.list_(pa.float32(), size)
        return pa.schema(
            [
                ("episode_index", pa.int64()),
                ("frame_index", pa.int64()),
                ("timestamp", pa.float32()),
                ("observation.state", vector(324)),
                ("observation.state_valid_mask", vector(324)),
                ("valid_mask", vector(324)),
                ("action", vector(324)),
                ("action_valid_mask", vector(324)),
                ("observation.camera_pose_world", vector(16)),
                ("observation.left_wrist_pose_world", vector(16)),
                ("observation.right_wrist_pose_world", vector(16)),
                ("observation.hand_joints_world", vector(126)),
                ("observation.hand_joint_confidence", vector(42)),
                ("observation.canonical_fk_rmse", vector(2)),
                ("quality.flags", pa.int32()),
                ("action_target_frame_index", pa.int64()),
                ("action_target_timestamp", pa.float32()),
            ]
        )

    @classmethod
    def _episode_table(cls, converted: Mapping[str, Any], episode_index: int):
        import pyarrow as pa

        schema = cls._parquet_schema()
        length = int(converted["num_frames"])
        wrists = np.asarray(converted["wrist_pose_world"])
        values = {
            "episode_index": np.full(length, episode_index, dtype=np.int64),
            "frame_index": np.arange(length, dtype=np.int64),
            "timestamp": converted["timestamp"],
            "observation.state": converted["observation.state"],
            "observation.state_valid_mask": converted["observation.state_valid_mask"],
            "valid_mask": converted["valid_mask"],
            "action": converted["action"],
            "action_valid_mask": converted["action_valid_mask"],
            "observation.camera_pose_world": np.asarray(converted["camera_pose_world"]).reshape(length, 16),
            "observation.left_wrist_pose_world": wrists[:, 0].reshape(length, 16),
            "observation.right_wrist_pose_world": wrists[:, 1].reshape(length, 16),
            "observation.hand_joints_world": converted["hand_joints_world"],
            "observation.hand_joint_confidence": converted["hand_joint_confidence"],
            "observation.canonical_fk_rmse": converted["canonical_fk_rmse"],
            "quality.flags": converted["quality_flags"],
            "action_target_frame_index": converted["action_target_frame_index"],
            "action_target_timestamp": converted["action_target_timestamp"],
        }
        arrays = []
        for field in schema:
            value = values[field.name]
            if pa.types.is_fixed_size_list(field.type):
                arrays.append(pa.array(np.asarray(value).tolist(), type=field.type))
            else:
                arrays.append(pa.array(value, type=field.type))
        return pa.Table.from_arrays(arrays, schema=schema)

    @staticmethod
    def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(_json_value(payload), handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)

    @staticmethod
    def _append_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(_json_value(record), ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    @staticmethod
    def _atomic_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(_json_value(record), ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)

    @staticmethod
    def _source_file_matches(
        path: Path,
        metadata: Mapping[str, Any],
        *,
        checksum_key: str,
        size_key: str,
        mtime_key: str,
    ) -> bool:
        if not path.is_file():
            return False
        stat = path.stat()
        saved_size = metadata.get(size_key)
        saved_mtime = metadata.get(mtime_key)
        if (
            saved_size is not None
            and saved_mtime is not None
            and int(saved_size) == int(stat.st_size)
            and int(saved_mtime) == int(stat.st_mtime_ns)
        ):
            return True
        saved_checksum = metadata.get(checksum_key)
        return bool(saved_checksum) and sha256_file(path) == str(saved_checksum)

    def _recompute_committed_stats(
        self,
        shard_paths: Iterable[Path],
    ) -> tuple[_RunningStats, _RunningStats]:
        import pyarrow.parquet as pq

        state_stats = _RunningStats()
        action_stats = _RunningStats()
        for shard_path in sorted(shard_paths):
            table = pq.read_table(
                shard_path,
                columns=["observation.state", "action"],
            )
            state_stats.update(
                np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            )
            action_stats.update(
                np.asarray(table["action"].to_pylist(), dtype=np.float32)
            )
        return state_stats, action_stats

    def _load_task_progress(
        self,
        task_path: Path,
        current_episodes: Iterable[Mapping[str, Any]],
    ):
        import pyarrow.parquet as pq

        progress_path = task_path / "meta" / "_PROGRESS.json"
        if progress_path.exists():
            payload = json.loads(progress_path.read_text(encoding="utf-8"))
        else:
            payload = {}
        completed: set[str] = set()
        episodes_path = task_path / "meta" / "episodes.jsonl"
        episodes_meta: list[dict[str, Any]] = []
        truncated_episode_manifest = False
        if episodes_path.exists():
            for line in episodes_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        truncated_episode_manifest = True
                        break
                    episodes_meta.append(record)
        if truncated_episode_manifest:
            self._atomic_jsonl(episodes_path, episodes_meta)
        info_path = task_path / "meta" / "info.json"
        if info_path.is_file():
            info = json.loads(info_path.read_text(encoding="utf-8"))
            if (
                info.get("data_schema") != SCHEMA_NAME
                or info.get("representation") != REPRESENTATION_NAME
            ):
                raise RuntimeError(
                    f"Task output {task_path} is not {SCHEMA_NAME}/"
                    f"{REPRESENTATION_NAME}; use a fresh camera-v4 output path."
                )
        incompatible_records = [
            record
            for record in episodes_meta
            if (record.get("episode_metadata") or {}).get("representation")
            != REPRESENTATION_NAME
        ]
        if incompatible_records:
            raise RuntimeError(
                f"Task output {task_path} contains legacy or mixed episode "
                "representations; use a fresh camera-v4 output path."
            )
        current_by_source = {
            str(item["source_id"]): item
            for item in current_episodes
        }
        shard_dir = task_path / "data" / "chunk-000"
        video_dir = (
            task_path
            / "videos"
            / "chunk-000"
            / "observation.images.first_person"
        )
        all_shards = set(shard_dir.glob("file-*.parquet"))
        records_by_shard: dict[str, list[dict[str, Any]]] = defaultdict(list)
        invalid_shards: set[str] = set()
        for record in episodes_meta:
            shard_name = record.get("parquet_shard")
            if not shard_name:
                invalid_shards.update(path.name for path in all_shards)
                continue
            records_by_shard[str(shard_name)].append(record)
            shard_path = shard_dir / str(shard_name)
            video_name = str(
                record.get("video_file", f"file-{int(record['episode_index']):06d}.mp4")
            )
            video_path = video_dir / video_name
            source = current_by_source.get(str(record["source_id"]))
            metadata = record.get("episode_metadata") or {}
            valid = (
                source is not None
                and shard_path.is_file()
                and metadata.get("representation") == REPRESENTATION_NAME
                and (
                    self.skip_videos
                    or (video_path.is_file() and video_path.stat().st_size > 0)
                )
            )
            if valid and self.checksum_sources:
                valid = self._source_file_matches(
                    Path(source["hdf5_path"]),
                    metadata,
                    checksum_key="source_hdf5_sha256",
                    size_key="source_hdf5_size",
                    mtime_key="source_hdf5_mtime_ns",
                ) and self._source_file_matches(
                    Path(source["video_path"]),
                    metadata,
                    checksum_key="source_video_sha256",
                    size_key="source_video_size",
                    mtime_key="source_video_mtime_ns",
                )
            if not valid:
                invalid_shards.add(str(shard_name))

        for shard_name, records in records_by_shard.items():
            if shard_name in invalid_shards:
                continue
            shard_path = shard_dir / shard_name
            try:
                expected_rows = sum(int(item["num_frames"]) for item in records)
                if int(pq.ParquetFile(shard_path).metadata.num_rows) != expected_rows:
                    invalid_shards.add(shard_name)
            except Exception:
                invalid_shards.add(shard_name)

        referenced_shards = set(records_by_shard)
        for orphan in all_shards:
            if orphan.name not in referenced_shards or orphan.name in invalid_shards:
                orphan.unlink(missing_ok=True)
        if invalid_shards:
            invalid_records = [
                record
                for record in episodes_meta
                if str(record.get("parquet_shard", "")) in invalid_shards
                or not record.get("parquet_shard")
            ]
            # A damaged action shard must never remove a video that was
            # produced by an earlier video-only run. Only videos owned by the
            # current conversion are eligible for cleanup.
            if getattr(self, "convert_videos", True):
                for record in invalid_records:
                    video_name = str(
                        record.get(
                            "video_file",
                            f"file-{int(record['episode_index']):06d}.mp4",
                        )
                    )
                    (video_dir / video_name).unlink(missing_ok=True)
            episodes_meta = [
                record
                for record in episodes_meta
                if str(record.get("parquet_shard", "")) not in invalid_shards
                and record.get("parquet_shard")
            ]
            self._atomic_jsonl(episodes_path, episodes_meta)
            self._atomic_jsonl(
                task_path / "meta" / "conversion_manifest.jsonl",
                [
                    {
                        "status": "complete",
                        "source_id": record["source_id"],
                        "episode_index": record["episode_index"],
                        "parquet_shard": record["parquet_shard"],
                    }
                    for record in episodes_meta
                ],
            )
            (task_path / "meta" / "_SUCCESS.json").unlink(missing_ok=True)
            if not episodes_meta:
                for stale_name in ("info.json", "stats.json", "_PROGRESS.json"):
                    (task_path / "meta" / stale_name).unlink(missing_ok=True)

        completed.update(str(record["source_id"]) for record in episodes_meta)
        committed_shards = sorted(
            shard_dir / shard_name
            for shard_name in {str(item["parquet_shard"]) for item in episodes_meta}
        )
        expected_frames = sum(int(item["num_frames"]) for item in episodes_meta)
        state_payload = payload.get("state_stats")
        action_payload = payload.get("action_stats")
        progress_is_current = (
            payload.get("data_schema") == SCHEMA_NAME
            and payload.get("representation") == REPRESENTATION_NAME
            and state_payload is not None
            and action_payload is not None
            and int(state_payload.get("count", -1)) == expected_frames
            and int(action_payload.get("count", -1)) == expected_frames
            and not invalid_shards
        )
        if progress_is_current:
            state_stats = _RunningStats(payload=state_payload)
            action_stats = _RunningStats(payload=action_payload)
        else:
            state_stats, action_stats = self._recompute_committed_stats(committed_shards)
        next_episode = max((int(item["episode_index"]) for item in episodes_meta), default=-1) + 1
        shard_indices = [
            int(path.stem.split("-")[-1])
            for path in committed_shards
        ]
        next_shard = max(shard_indices, default=-1) + 1
        return completed, episodes_meta, state_stats, action_stats, next_episode, next_shard

    def _save_task_metadata(
        self,
        task_path: Path,
        task_id: str,
        episodes_meta: list[dict[str, Any]],
        state_stats: _RunningStats,
        action_stats: _RunningStats,
        *,
        completed: bool,
        expected_episodes: int,
    ) -> None:
        meta_dir = task_path / "meta"
        features = {
            "observation.state": {"dtype": "float32", "shape": [324]},
            "observation.state_valid_mask": {"dtype": "float32", "shape": [324]},
            "valid_mask": {"dtype": "float32", "shape": [324]},
            "action": {"dtype": "float32", "shape": [324]},
            "action_valid_mask": {"dtype": "float32", "shape": [324]},
            "observation.camera_pose_world": {"dtype": "float32", "shape": [16]},
            "observation.left_wrist_pose_world": {"dtype": "float32", "shape": [16]},
            "observation.right_wrist_pose_world": {"dtype": "float32", "shape": [16]},
            "observation.hand_joints_world": {"dtype": "float32", "shape": [126]},
            "observation.hand_joint_confidence": {"dtype": "float32", "shape": [42]},
            "observation.canonical_fk_rmse": {"dtype": "float32", "shape": [2]},
            "quality.flags": {"dtype": "int32"},
            "action_target_frame_index": {"dtype": "int64"},
            "action_target_timestamp": {"dtype": "float32"},
            "observation.images.first_person": {
                "dtype": "video", "shape": [3, 384, 384], "codec": "h264"
            },
        }
        info = {
            "task_id": task_id,
            "task_name": task_id,
            "num_episodes": len(episodes_meta),
            "total_frames": sum(int(item["num_frames"]) for item in episodes_meta),
            "fps": self.fps,
            "camera_names": ["first_person"],
            "features": features,
            "data_schema": SCHEMA_NAME,
            "representation": REPRESENTATION_NAME,
            "action_semantics": "next_observation_state",
            "camera_pose_convention": "T_world_from_camera",
            "camera_alignment": {"enabled": False, "method": "source_arkit_world"},
        }
        self._atomic_json(meta_dir / "info.json", info)
        self._atomic_json(
            meta_dir / "stats.json",
            {
                "observation.state": state_stats.final(),
                "action": action_stats.final(),
            },
        )
        self._atomic_json(
            meta_dir / "_PROGRESS.json",
            {
                "completed_episodes": len(episodes_meta),
                "expected_episodes": expected_episodes,
                "data_schema": SCHEMA_NAME,
                "representation": REPRESENTATION_NAME,
                "state_stats": state_stats.progress(),
                "action_stats": action_stats.progress(),
            },
        )
        if completed:
            self._atomic_json(
                meta_dir / "_SUCCESS.json",
                {
                    "task_id": task_id,
                    "expected_episodes": expected_episodes,
                    "success_episodes": len(episodes_meta),
                    "data_schema": SCHEMA_NAME,
                    "representation": REPRESENTATION_NAME,
                    "completed_at": datetime.now().isoformat(timespec="seconds"),
                },
            )

    def _convert_task(self, task_id: str, episodes: list[dict[str, Any]]) -> dict[str, Any]:
        import pyarrow.parquet as pq

        task_path = self.output_path / task_id
        self._archive_incompatible_task_actions(task_path)
        data_dir = task_path / "data" / "chunk-000"
        video_dir = task_path / "videos" / "chunk-000" / "observation.images.first_person"
        meta_dir = task_path / "meta"
        for directory in (data_dir, video_dir, meta_dir):
            directory.mkdir(parents=True, exist_ok=True)
        for stale in data_dir.glob("*.tmp.parquet"):
            stale.unlink()

        completed, episodes_meta, state_stats, action_stats, episode_index, shard_index = (
            self._load_task_progress(task_path, episodes) if self.resume
            else (set(), [], _RunningStats(), _RunningStats(), 0, 0)
        )
        print(
            f"[EgoDex task] {task_id}: expected={len(episodes)} "
            f"resumed={len(completed)} pending={len(episodes) - len(completed)} "
            f"next_episode={episode_index} next_shard={shard_index}",
            flush=True,
        )
        if not self.resume and (
            any(data_dir.glob("*.parquet"))
            or (meta_dir / "episodes.jsonl").exists()
        ):
            raise RuntimeError(
                f"{task_path} already contains action data. Use resume=true or "
                "a fresh output directory; videos are never deleted implicitly."
            )
        pending_meta: list[dict[str, Any]] = []
        writer = None
        temporary_parquet = None
        final_parquet = None
        shard_frames = shard_episodes = 0
        converted_count = len(completed)

        def open_writer():
            nonlocal writer, temporary_parquet, final_parquet
            final_parquet = data_dir / f"file-{shard_index:03d}.parquet"
            temporary_parquet = data_dir / f"file-{shard_index:03d}.tmp.parquet"
            writer = pq.ParquetWriter(
                temporary_parquet, self._parquet_schema(), compression="zstd"
            )

        def commit_shard():
            nonlocal writer, temporary_parquet, final_parquet
            nonlocal pending_meta, shard_frames, shard_episodes, shard_index
            if writer is None:
                return
            writer.close()
            os.replace(temporary_parquet, final_parquet)
            for record in pending_meta:
                record["parquet_shard"] = final_parquet.name
            self._append_jsonl(meta_dir / "episodes.jsonl", pending_meta)
            self._append_jsonl(
                meta_dir / "conversion_manifest.jsonl",
                [
                    {
                        "status": "complete",
                        "source_id": record["source_id"],
                        "episode_index": record["episode_index"],
                        "parquet_shard": final_parquet.name,
                        "completed_at": datetime.now().isoformat(timespec="seconds"),
                    }
                    for record in pending_meta
                ],
            )
            episodes_meta.extend(pending_meta)
            self._save_task_metadata(
                task_path, task_id, episodes_meta, state_stats, action_stats,
                completed=False, expected_episodes=len(episodes),
            )
            print(
                f"[EgoDex shard] {task_id}/{final_parquet.name}: "
                f"episodes={len(pending_meta)} total_committed={len(episodes_meta)} "
                f"frames={shard_frames}",
                flush=True,
            )
            pending_meta = []
            shard_frames = shard_episodes = 0
            shard_index += 1
            writer = temporary_parquet = final_parquet = None

        try:
            for source_position, episode in enumerate(episodes, start=1):
                if episode["source_id"] in completed:
                    continue
                converted = self.convert_episode(episode, task_id)
                length = int(converted["num_frames"])
                if writer is not None and (
                    shard_episodes >= self.shard_max_episodes
                    or shard_frames + length > self.shard_max_frames
                ):
                    commit_shard()
                if writer is None:
                    open_writer()
                output_episode_index = int(
                    episode.get("_output_episode_index", episode_index)
                )
                existing_video_file = episode.get("_existing_video_file")
                destination = (
                    self.output_path / str(existing_video_file)
                    if existing_video_file
                    else video_dir / f"file-{output_episode_index:06d}.mp4"
                )
                if not self.convert_videos:
                    expected_video_frames = int(
                        episode.get("_existing_video_num_frames", -1)
                    )
                    if (
                        not destination.is_file()
                        or destination.stat().st_size <= 0
                        or expected_video_frames != length
                    ):
                        raise RuntimeError(
                            f"Cannot reuse video for {episode['source_id']}: "
                            f"path={destination}, manifest_frames="
                            f"{expected_video_frames}, action_frames={length}"
                        )
                self._encode_video(
                    converted["video_source_path"],
                    destination,
                    length,
                    converted["image_parameters"],
                )
                table = self._episode_table(converted, output_episode_index)
                writer.write_table(table)
                state_stats.update(converted["observation.state"])
                action_stats.update(converted["action"])
                pending_meta.append(
                    {
                        "episode_index": output_episode_index,
                        "episode_id": converted["episode_id"],
                        "source_id": converted["source_id"],
                        "num_frames": length,
                        "task_id": task_id,
                        "camera_names": ["first_person"],
                        "action_semantics": "next_observation_state",
                        "video_file": destination.name,
                        "episode_metadata": converted["episode_metadata"],
                    }
                )
                episode_index = max(episode_index, output_episode_index + 1)
                converted_count += 1
                shard_frames += length
                shard_episodes += 1
                if (
                    source_position % 25 == 0
                    or source_position == len(episodes)
                ):
                    print(
                        f"[EgoDex episode] {task_id}: source={source_position}/{len(episodes)} "
                        f"converted={converted_count} frames={length} "
                        f"id={episode['source_id']}",
                        flush=True,
                    )
            commit_shard()
        except Exception:
            if writer is not None:
                writer.close()
            if temporary_parquet is not None:
                temporary_parquet.unlink(missing_ok=True)
            raise

        complete = len(episodes_meta) == len(episodes)
        if episodes_meta:
            self._save_task_metadata(
                task_path, task_id, episodes_meta, state_stats, action_stats,
                completed=complete, expected_episodes=len(episodes),
            )
        return {
            "task_id": task_id,
            "num_episodes": len(episodes_meta),
            "expected_episodes": len(episodes),
            "complete": complete,
        }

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
            "require_all_parts": self.require_all_parts,
            "parts": self.parts,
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
        """Run the established video-only implementation from the unified CLI."""

        from concurrent.futures import ThreadPoolExecutor

        from scripts.convert_egodex_videos_only import (
            append_manifest,
            convert_one_video,
            load_manifest_records,
            plan_unconverted_videos,
        )

        manifest_path = self.output_path / self.video_manifest_name
        manifest_records = load_manifest_records(manifest_path)
        jobs_by_task, already_converted = plan_unconverted_videos(
            tasks, self.output_path, manifest_records
        )
        pending = sum(len(jobs) for jobs in jobs_by_task.values())
        converted = skipped = completed = 0
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            for task_id, jobs in jobs_by_task.items():
                futures = {
                    executor.submit(
                        convert_one_video, self, task_id, index, episode
                    ): episode["source_id"]
                    for index, episode in jobs
                }
                for future in as_completed(futures):
                    record = future.result()
                    append_manifest(manifest_path, record)
                    completed += 1
                    converted += int(record["status"] == "converted")
                    skipped += int(record["status"] == "skipped")
                    if completed % 25 == 0 or completed == pending:
                        print(
                            f"[EgoDex video-only] {completed}/{pending} "
                            f"converted={converted} skipped={skipped}",
                            flush=True,
                        )
        summary = {
            "mode": "video_only",
            "tasks": len(tasks),
            "videos": sum(len(items) for items in tasks.values()),
            "already_converted": already_converted,
            "pending_videos": pending,
            "converted": converted,
            "skipped": skipped,
            "resolution": [self.target_image_size, self.target_image_size],
            "codec": "h264",
            "manifest": manifest_path.name,
            "completed_at": datetime.now().isoformat(timespec="seconds"),
        }
        self._atomic_json(self.output_path / "_VIDEO_ONLY_SUCCESS.json", summary)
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
            raise RuntimeError(f"No paired EgoDex HDF5/MP4 episodes found under {self.input_path}")
        if not self.convert_actions:
            return self._convert_videos_only(tasks)
        self._ensure_output_contract()
        if not self.convert_videos:
            self._attach_existing_video_records(tasks)
        total_episodes = sum(len(episodes) for episodes in tasks.values())
        print(
            f"[EgoDex conversion] tasks={len(tasks)} episodes={total_episodes} "
            f"output={self.output_path}",
            flush=True,
        )
        summaries_by_task: dict[str, dict[str, Any]] = {}
        use_task_parallel = self.num_workers > 1 and self.parallel_mode != "serial"
        if use_task_parallel:
            workers = min(self.num_workers, len(tasks))
            print(
                f"[EgoDex conversion] task_parallel workers={workers} "
                f"representation={REPRESENTATION_NAME}",
                flush=True,
            )
            context = multiprocessing.get_context("spawn")
            init_kwargs = self._task_worker_init_kwargs()
            with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
                futures = {}
                for task_position, (task_id, episodes) in enumerate(tasks.items(), start=1):
                    print(
                        f"[EgoDex conversion] submit task={task_position}/{len(tasks)} "
                        f"name={task_id} episodes={len(episodes)}",
                        flush=True,
                    )
                    future = executor.submit(
                        _convert_egodex_task_worker,
                        init_kwargs,
                        task_id,
                        episodes,
                    )
                    futures[future] = task_id
                for future in as_completed(futures):
                    task_id = futures[future]
                    summary = future.result()
                    summaries_by_task[task_id] = summary
                    print(
                        f"[EgoDex conversion] completed task={task_id} "
                        f"episodes={summary['num_episodes']}/{summary['expected_episodes']}",
                        flush=True,
                    )
        else:
            for task_position, (task_id, episodes) in enumerate(tasks.items(), start=1):
                print(
                    f"[EgoDex conversion] task={task_position}/{len(tasks)} "
                    f"name={task_id} episodes={len(episodes)}",
                    flush=True,
                )
                summaries_by_task[task_id] = self._convert_task(task_id, episodes)
        summaries = [summaries_by_task[task_id] for task_id in tasks]
        dataset_metadata = {
            "dataset_name": "EgoDex",
            "version": "4.0",
            "data_schema": SCHEMA_NAME,
            "representation": REPRESENTATION_NAME,
            "task_list": summaries,
            "total_episodes": sum(item["num_episodes"] for item in summaries),
            "conversion_info": {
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
                    "method": "session_sha256",
                    "validation_percent": self.validation_percent,
                    "seed": self.split_seed,
                },
            },
        }
        self._atomic_json(
            self.output_path / "dataset_meta.json",
            dataset_metadata,
        )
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
