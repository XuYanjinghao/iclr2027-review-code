#!/usr/bin/env python
"""Visualize v2 Stage-1 action encoder/decoder reconstruction on source video.

The output is a three-panel MP4:
  raw source frame | ground-truth action overlay | reconstructed action overlay

It also writes a JSON report with normalized-action errors and camera-space
joint/wrist errors.  The script supports the Action-Query Stage-1 views used
during training: clean, partial, and video_only.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.action_preprocessing import unnormalize_action_norm
from dataset.dexjoco_native import native_action_to_state, unnormalize_native
from dataset.lerobot_dataset import DataCollatorForHumanDemo
from dataset.task_lerobot_dataset import MultiTaskLeRobotDataset
from dataset.temporal_sampling import normalize_temporal_sampling_config
from dex_runtime.windows_local.d324_adapter import D324AdapterConfig, DexJoCoD324Adapter
from train.common.config import build_model_from_config
from train.common.config_loader import load_config
from train.train import _resolve_dataset_path_entries, _v2_visual_feature_cache_cfg


FINGER_CHAINS = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16),
    (0, 17, 18, 19, 20),
)
PALM_EDGES = ((1, 5), (5, 9), (9, 13), (13, 17), (17, 1))
GT_COLORS = ((255, 220, 40), (50, 220, 80))  # BGR: left, right
PRED_COLORS = ((255, 70, 220), (30, 150, 255))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="将 v2 Stage-1 编解码动作回投影到原视频，输出 GT/重建三联画。"
    )
    parser.add_argument("--config", required=True, help="Stage-1 训练 YAML（支持 extends）。")
    parser.add_argument("--checkpoint", required=True, help="Stage-1 checkpoint/EMA checkpoint。")
    parser.add_argument(
        "--use-checkpoint-config",
        action="store_true",
        help="使用 checkpoint 内嵌的训练配置，避免当前 YAML 已被后续实验修改。",
    )
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="只加载指定 data.dataset_paths 条目，sample-index 随之按该数据集单独计数。",
    )
    parser.add_argument("--output", required=True, help="输出 MP4 路径。")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--sample-index", type=int, default=0, help="split 内的 episode 索引。")
    parser.add_argument(
        "--source-kind",
        choices=("standard", "randobj"),
        default=None,
        help="可选的 DexJoCo 相机来源过滤；standard 具有可恢复的精确相机外参。",
    )
    parser.add_argument(
        "--action-view",
        choices=("clean", "partial", "video_only"),
        default="clean",
        help="clean=完整动作自编码；partial=训练式遮挡；video_only=只靠视频重建。",
    )
    parser.add_argument("--device", default="cuda", help="例如 cuda、cuda:1 或 cpu。")
    parser.add_argument("--weights", choices=("ema", "model"), default="ema")
    parser.add_argument("--camera", default="first_person", help="作为背景的相机槽位。")
    parser.add_argument("--fps", type=float, default=0.0, help="输出 FPS；0 使用 action_fps。")
    parser.add_argument("--max-frames", type=int, default=0, help="最多渲染多少动作帧；0 不限制。")
    parser.add_argument("--fx", type=float, default=None)
    parser.add_argument("--fy", type=float, default=None)
    parser.add_argument("--cx", type=float, default=None)
    parser.add_argument("--cy", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42, help="partial mask 的随机种子。")
    parser.add_argument("--no-amp", action="store_true", help="关闭 CUDA bfloat16 autocast。")
    return parser.parse_args()


def _build_dataset(
    cfg: Mapping[str, Any],
    split: str,
    dataset_name: str | None = None,
    source_kind: str | None = None,
) -> torch.utils.data.Dataset:
    common_cfg = dict(cfg.get("common", {}))
    model_cfg = dict(cfg.get("model", {}))
    data_cfg = dict(cfg.get("data", {}))
    visual_cfg = dict(dict(model_cfg.get("intent_encoder", {})).get("visual_encoder", {}))
    path_entries = list(data_cfg.get("dataset_paths", []))
    if dataset_name is not None:
        wanted = dataset_name.strip().lower()
        path_entries = [
            entry
            for entry in path_entries
            if isinstance(entry, Mapping)
            and str(entry.get("name", "")).strip().lower() == wanted
        ]
        if not path_entries:
            available = [
                str(entry.get("name"))
                for entry in data_cfg.get("dataset_paths", [])
                if isinstance(entry, Mapping) and entry.get("name")
            ]
            raise ValueError(
                f"dataset-name={dataset_name!r} 不存在；可选值: {available}"
            )
    paths = _resolve_dataset_path_entries(path_entries)
    native_action_blocks = data_cfg.get("dataset_variant") == "dexjoco_native44_action_blocks"
    dataset = MultiTaskLeRobotDataset(
        dataset_paths=paths,
        n_obs_steps=int(data_cfg.get("n_obs_steps", 64)),
        sparse_sample_rate=int(data_cfg.get("sparse_sample_rate", 8)),
        image_size=int(common_cfg.get("image_size", 224)),
        split=split,
        val_ratio=float(data_cfg.get("val_ratio", 0.1)),
        stage="stage1",
        augment=False,
        augmentation_config={},
        split_by_task=bool(data_cfg.get("split_by_task", False)),
        task_split_file=data_cfg.get("task_split_file"),
        video_cache_size=0,
        parquet_cache_size=int(data_cfg.get("parquet_cache_size", 8)),
        episode_cache_size=1,
        video_decode_threads=int(data_cfg.get("video_decode_threads", 1)),
        max_episode_frames=int(data_cfg.get("max_episode_frames", 0)),
        max_episode_duration_seconds=float(data_cfg.get("max_episode_duration_seconds", 0.0)),
        include_max_episode_duration=bool(data_cfg.get("include_max_episode_duration", True)),
        random_crop_long_episodes=False,
        temporal_sampling=normalize_temporal_sampling_config(data_cfg.get("temporal_sampling")),
        camera_names=list(data_cfg.get("camera_names", ["first_person"])),
        visual_feature_cache=_v2_visual_feature_cache_cfg(data_cfg, visual_cfg),
        statistics_path=(
            data_cfg.get("source_d324_action_statistics_path")
            if native_action_blocks
            else data_cfg.get("statistics_path")
        ),
        action_normalizer_representation="absolute_d324",
        auto_fit_normalizer=bool(data_cfg.get("auto_fit_normalizer", False)),
        normalizer_max_samples=int(data_cfg.get("normalizer_max_samples", 200_000)),
        required_data_schema=data_cfg.get("required_data_schema"),
        index_build_workers=int(data_cfg.get("index_build_workers", 0)),
        compact_spawn_state=False,
        worker_task_cache_size=1,
        source_kind_filter=[source_kind] if source_kind else None,
    )
    if native_action_blocks:
        from dataset.v2.native_action_block_dataset import DexJoCoNativeActionBlockDataset

        statistics_path = data_cfg.get(
            "native_action_statistics_path", data_cfg.get("statistics_path")
        )
        if not statistics_path:
            raise ValueError("native44 Stage-1 配置缺少 native_action_statistics_path。")
        statistics_path = Path(str(statistics_path)).expanduser()
        if not statistics_path.is_absolute():
            statistics_path = PROJECT_ROOT / statistics_path
        dataset = DexJoCoNativeActionBlockDataset(
            dataset,
            statistics_path=statistics_path,
            split=split,
            auto_fit=False,
            allegro_model_path=data_cfg.get("allegro_model_path"),
        )
    return dataset


def _checkpoint_state(checkpoint: Any, weights: str) -> tuple[dict[str, torch.Tensor], str]:
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint 必须是包含 model_state_dict 的字典。")
    model_state = checkpoint.get("model_state_dict")
    if model_state is None and checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        model_state = checkpoint
    if not isinstance(model_state, dict):
        raise ValueError("checkpoint 缺少 model_state_dict。")
    state = {
        str(k).removeprefix("module."): v
        for k, v in model_state.items()
        if isinstance(v, torch.Tensor) and not str(k).removeprefix("module.").startswith("vjepa_video_encoder.")
    }
    source = "model_state_dict"
    if weights == "ema" and isinstance(checkpoint.get("ema_state_dict"), dict):
        ema = {
            str(k).removeprefix("module."): v
            for k, v in checkpoint["ema_state_dict"].items()
            if isinstance(v, torch.Tensor)
        }
        state.update(ema)
        source = f"model_state_dict + ema_state_dict ({checkpoint.get('ema_state_scope', 'unknown scope')})"
    elif checkpoint.get("checkpoint_kind") == "ema":
        source = "EMA model_state_dict"
    return state, source


def _load_model(cfg: dict[str, Any], checkpoint_path: Path, device: torch.device, weights: str):
    model = build_model_from_config(cfg)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state, source = _checkpoint_state(checkpoint, weights)
    incompatible = model.load_state_dict(state, strict=False)
    missing = [k for k in incompatible.missing_keys if not k.startswith("vjepa_video_encoder.")]
    if missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "checkpoint 与配置不匹配："
            f"missing={missing[:8]}, unexpected={incompatible.unexpected_keys[:8]}"
        )
    model.to(device).eval()
    return model, source


@torch.inference_mode()
def _reconstruct(
    model: torch.nn.Module,
    sample: dict[str, Any],
    *,
    device: torch.device,
    action_view: str,
    use_amp: bool,
) -> np.ndarray:
    batch = DataCollatorForHumanDemo(padding_side="right")([sample])
    visual = batch["demo_vision_features"].to(device)
    if batch.get("visual_feature_kind") == "vjepa_precomputed":
        # Cached features are commonly stored as fp16.  CUDA autocast handles
        # that during training, but CPU/no-AMP inference must match the first
        # learned projector's parameter dtype explicitly.
        projector_dtype = next(model.vision_projector.parameters()).dtype
        visual = visual.to(dtype=projector_dtype)
    action = batch["demo_action"].to(device)
    valid_mask = batch["valid_mask"].to(device)
    action_attention = batch["attention_mask"].to(device)
    vision_attention = batch["vision_attention_mask"].to(device)
    camera_valid = batch["camera_valid_mask"].to(device)
    amp_enabled = use_amp and device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        enc = model.encode_visual_action(
            visual,
            action,
            valid_mask=valid_mask,
            vision_attention_mask=vision_attention,
            camera_valid_mask=camera_valid,
            apply_visual_mask=False,
            action_view=action_view,
        )
        pred = model.action_decoder(
            enc["fused_tokens"],
            horizon=action.shape[1],
            context_validity=enc["fused_token_validity"],
            query_validity=action_attention,
        )[..., : action.shape[-1]]
    return pred[0, : sample["demo_action"].shape[0]].float().cpu().numpy()


def _load_episode_record(dataset_path: Path, episode_index: int) -> dict[str, Any]:
    path = dataset_path / "meta" / "episodes.jsonl"
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if int(record.get("episode_index", -1)) == episode_index:
                    return record
    return {}


def _decode_frames(video_path: Path, indices: np.ndarray) -> tuple[list[np.ndarray], float]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开背景视频: {video_path}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frames: list[np.ndarray] = []
    try:
        last = -2
        for index in indices.tolist():
            index = max(0, int(index))
            if index != last + 1:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"视频 {video_path} 无法读取第 {index} 帧")
            frames.append(frame)
            last = index
    finally:
        capture.release()
    return frames, source_fps


def _resolve_video_source(
    dataset_path: Path,
    episode_index: int,
    camera: str,
    record: Mapping[str, Any],
) -> tuple[Path, int]:
    """Resolve physical MP4 and local-to-parent offset for virtual segments."""
    default_path = (
        dataset_path
        / "videos"
        / "chunk-000"
        / f"observation.images.{camera}"
        / f"file-{episode_index:06d}.mp4"
    )
    if default_path.is_file():
        return default_path, 0

    candidates = [record.get("video_file")]
    metadata = record.get("episode_metadata", {})
    if isinstance(metadata, Mapping):
        candidates.append(metadata.get("virtual_video_file"))
    for value in candidates:
        if value in (None, ""):
            continue
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = dataset_path / path
        if path.is_file():
            return path.resolve(), int(record.get("video_start_frame", 0) or 0)
    return default_path, 0


def _intrinsic_from_record(
    record: Mapping[str, Any], width: int, height: int, args: argparse.Namespace
) -> np.ndarray:
    explicit = (args.fx, args.fy, args.cx, args.cy)
    if any(value is not None for value in explicit):
        if not all(value is not None for value in explicit):
            raise ValueError("手动内参必须同时提供 --fx --fy --cx --cy。")
        return np.asarray([[args.fx, 0, args.cx], [0, args.fy, args.cy], [0, 0, 1]], np.float32)
    candidates = [record, record.get("episode_metadata", {})]
    for candidate in candidates:
        camera_geometry = candidate.get("camera_geometry") if isinstance(candidate, Mapping) else None
        if isinstance(camera_geometry, Mapping) and camera_geometry.get("intrinsic") is not None:
            intrinsic = np.asarray(camera_geometry["intrinsic"], dtype=np.float32).reshape(3, 3)
            ref_w = float(camera_geometry.get("width", width))
            ref_h = float(camera_geometry.get("height", height))
            intrinsic[0] *= width / max(ref_w, 1.0)
            intrinsic[1] *= height / max(ref_h, 1.0)
            return intrinsic
        matrix = candidate.get("camera_intrinsic_processed") if isinstance(candidate, Mapping) else None
        if matrix is not None:
            intrinsic = np.asarray(matrix, dtype=np.float32).reshape(3, 3)
            transform = candidate.get("image_transform", {})
            ref_w = float(transform.get("target_width", width)) if isinstance(transform, Mapping) else width
            ref_h = float(transform.get("target_height", height)) if isinstance(transform, Mapping) else height
            intrinsic[0] *= width / max(ref_w, 1.0)
            intrinsic[1] *= height / max(ref_h, 1.0)
            return intrinsic
        render = candidate.get("render_intrinsics") if isinstance(candidate, Mapping) else None
        if isinstance(render, Mapping) and all(k in render for k in ("fx", "fy", "cx", "cy")):
            ref_w = float(render.get("width", width))
            ref_h = float(render.get("height", height))
            return np.asarray(
                [
                    [float(render["fx"]) * width / ref_w, 0, float(render["cx"]) * width / ref_w],
                    [0, float(render["fy"]) * height / ref_h, float(render["cy"]) * height / ref_h],
                    [0, 0, 1],
                ],
                np.float32,
            )
    focal = float(max(width, height))
    print("⚠️ episode metadata 缺少相机内参，使用保守 pinhole fallback；建议传入 --fx/--fy/--cx/--cy。")
    return np.asarray([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], np.float32)


def _maybe_convert_world_to_camera(
    gt: np.ndarray,
    pred: np.ndarray,
    record: Mapping[str, Any],
    task_name: str,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]:
    metadata = record.get("episode_metadata", {}) if isinstance(record, Mapping) else {}
    if not isinstance(metadata, Mapping):
        return gt, pred, None, {"coordinate_transform": "already_camera"}
    coordinate_frame = str(metadata.get("coordinate_frame", ""))
    if coordinate_frame == "first_person_camera_opencv":
        camera_geometry = dict(metadata.get("camera_geometry") or {})
        intrinsic = camera_geometry.get("intrinsic", camera_geometry.get("intrinsic_384"))
        return (
            gt,
            pred,
            None if intrinsic is None else np.asarray(intrinsic, dtype=np.float32).reshape(3, 3),
            {"coordinate_transform": "already_first_person_camera", **camera_geometry},
        )
    representation = str(metadata.get("representation", ""))
    source_subset = str(metadata.get("source_subset", ""))
    is_dexjoco_world = representation.startswith("dexjoco_")
    if not is_dexjoco_world:
        return gt, pred, None, {"coordinate_transform": "already_camera"}
    if source_subset != "dexjoco_lerobot_datasets":
        raise RuntimeError(
            "该 DexJoCo episode 使用 random_camera，但转换后的 metadata 没有保存随机 replay-camera "
            "索引，无法精确恢复 world-to-camera 外参。请改选 source_kind=standard 的 sample；"
            f"当前 source_subset={source_subset!r}, task={task_name!r}。"
        )
    try:
        from validation.visualize_dexjoco_conversion import (
            _camera_parameters,
            _d324_world_to_camera,
        )

        camera_map = dict(metadata.get("source_camera_map", {}))
        source_key = camera_map.get("first_person", metadata.get("source_camera_key"))
        camera_position, world_from_camera, intrinsic_t, camera_meta = _camera_parameters(
            task_name, str(source_key), width, height
        )
        return (
            _d324_world_to_camera(gt, camera_position, world_from_camera),
            _d324_world_to_camera(pred, camera_position, world_from_camera),
            intrinsic_t.numpy(),
            {"coordinate_transform": "dexjoco_world_to_camera", **camera_meta},
        )
    except Exception as exc:
        raise RuntimeError(
            "该样本是 DexJoCo world-frame D324，必须用 MuJoCo 相机外参才能正确回投影；"
            f"自动解析失败: {exc}"
        ) from exc


def _packet_joints(packet: np.ndarray) -> np.ndarray:
    hands = []
    for offset in (0, 162):
        wrist = packet[offset + 96 : offset + 99]
        relative = packet[offset + 99 : offset + 162].reshape(21, 3).copy()
        # D162 stores all 21 joints relative to the wrist, so joint 0 is a
        # redundant exact zero.  Quantile normalizer degeneracy protection may
        # assign this constant field an artificial [-1, 1] physical range;
        # enforce the representation invariant before projection.
        relative[0] = 0.0
        hands.append(relative + wrist[None])
    return np.stack(hands)


def _draw_skeleton(
    image: np.ndarray,
    joints: np.ndarray,
    intrinsic: np.ndarray,
    color: tuple[int, int, int],
    joint_valid: np.ndarray | None = None,
) -> None:
    depth = joints[:, 2]
    valid = np.all(np.isfinite(joints), axis=1) & (depth > 1e-5)
    if joint_valid is not None:
        valid &= np.asarray(joint_valid, dtype=bool)
    pixels = np.full((21, 2), -10000, dtype=np.int32)
    if valid.any():
        homogeneous = (intrinsic @ joints[valid].T).T
        pixels[valid] = np.rint(homogeneous[:, :2] / homogeneous[:, 2:3]).astype(np.int32)
    height, width = image.shape[:2]
    valid &= (
        (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    )
    for chain in FINGER_CHAINS:
        for start, end in zip(chain[:-1], chain[1:]):
            if valid[start] and valid[end]:
                cv2.line(image, tuple(pixels[start]), tuple(pixels[end]), color, 2, cv2.LINE_AA)
    for start, end in PALM_EDGES:
        if valid[start] and valid[end]:
            cv2.line(image, tuple(pixels[start]), tuple(pixels[end]), color, 2, cv2.LINE_AA)
    for index, pixel in enumerate(pixels):
        if valid[index]:
            cv2.circle(image, tuple(pixel), 4 if index == 0 else 2, color, -1, cv2.LINE_AA)


def _overlay_packet(
    frame: np.ndarray,
    packet: np.ndarray,
    valid_mask: np.ndarray,
    intrinsic: np.ndarray,
    colors: tuple[tuple[int, int, int], tuple[int, int, int]],
) -> np.ndarray:
    output = frame.copy()
    joints = _packet_joints(packet)
    for hand_index, offset in enumerate((0, 162)):
        if np.any(valid_mask[offset : offset + 162] > 0):
            joint_valid = np.all(
                valid_mask[offset + 99 : offset + 162].reshape(21, 3) > 0,
                axis=1,
            )
            _draw_skeleton(
                output,
                joints[hand_index],
                intrinsic,
                colors[hand_index],
                joint_valid=joint_valid,
            )
    return output


def _panel(frame: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    result = frame.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 54), (0, 0, 0), -1)
    cv2.putText(result, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(result, subtitle, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (220, 220, 220), 1, cv2.LINE_AA)
    return result


def _transcode_browser_compatible_mp4(source: Path, destination: Path) -> None:
    """Transcode OpenCV's MPEG-4 Part 2 output to browser-safe H.264."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError(
                "找不到 ffmpeg，无法把 OpenCV mp4v 转成浏览器兼容的 H.264。"
            ) from exc
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        check=True,
    )


def _metrics(
    gt_norm: np.ndarray,
    pred_norm: np.ndarray,
    gt_abs: np.ndarray,
    pred_abs: np.ndarray,
    norm_valid_mask: np.ndarray,
    d324_valid_mask: np.ndarray,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    frame_rows: list[dict[str, float]] = []
    joint_errors: list[np.ndarray] = []
    wrist_errors: list[np.ndarray] = []
    norm_errors: list[np.ndarray] = []
    for frame_index in range(len(gt_abs)):
        norm_mask = norm_valid_mask[frame_index] > 0
        d324_mask = d324_valid_mask[frame_index] > 0
        norm_error = np.abs(pred_norm[frame_index] - gt_norm[frame_index])[norm_mask]
        gt_joints = _packet_joints(gt_abs[frame_index])
        pred_joints = _packet_joints(pred_abs[frame_index])
        joint_valid = np.stack(
            [
                np.all(d324_mask[offset + 99 : offset + 162].reshape(21, 3), axis=1)
                for offset in (0, 162)
            ]
        )
        wrist_valid = np.asarray(
            [np.all(d324_mask[offset + 96 : offset + 99]) for offset in (0, 162)]
        )
        joint_error = np.linalg.norm(pred_joints - gt_joints, axis=-1)[joint_valid]
        wrist_error = np.linalg.norm(pred_joints[:, 0] - gt_joints[:, 0], axis=-1)[wrist_valid]
        norm_errors.append(norm_error)
        joint_errors.append(joint_error.reshape(-1))
        wrist_errors.append(wrist_error.reshape(-1))
        frame_rows.append(
            {
                "frame": frame_index,
                "normalized_mae": float(norm_error.mean()) if norm_error.size else 0.0,
                "joint_rmse_mm": float(np.sqrt(np.mean(joint_error ** 2)) * 1000) if joint_error.size else 0.0,
                "wrist_rmse_mm": float(np.sqrt(np.mean(wrist_error ** 2)) * 1000) if wrist_error.size else 0.0,
            }
        )
    norm_nonempty = [values for values in norm_errors if values.size]
    joint_nonempty = [values for values in joint_errors if values.size]
    wrist_nonempty = [values for values in wrist_errors if values.size]
    norm_all = np.concatenate(norm_nonempty) if norm_nonempty else np.zeros(1)
    joint_all = np.concatenate(joint_nonempty) if joint_nonempty else np.zeros(1)
    wrist_all = np.concatenate(wrist_nonempty) if wrist_nonempty else np.zeros(1)
    summary = {
        "normalized_mae": float(np.mean(norm_all)),
        "normalized_rmse": float(np.sqrt(np.mean(norm_all ** 2))),
        "joint_rmse_mm": float(np.sqrt(np.mean(joint_all ** 2)) * 1000),
        "joint_p95_mm": float(np.percentile(joint_all, 95) * 1000),
        "wrist_rmse_mm": float(np.sqrt(np.mean(wrist_all ** 2)) * 1000),
        "wrist_p95_mm": float(np.percentile(wrist_all, 95) * 1000),
    }
    return frame_rows, summary


def _native44_to_d324(
    actions: np.ndarray,
    valid_mask: np.ndarray,
    *,
    allegro_model_path: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand right-first raw44 controls to renderable [left|right] D324 packets."""
    actions = np.asarray(actions, dtype=np.float32).reshape(-1, 44)
    valid_mask = np.asarray(valid_mask, dtype=np.float32).reshape(-1, 44)
    states, _ = native_action_to_state(actions, valid_mask)
    adapter = DexJoCoD324Adapter(
        D324AdapterConfig(
            hand_qpos_source="allegro_fk",
            allegro_model_path=allegro_model_path,
        )
    )
    packets = np.zeros((len(actions), 324), dtype=np.float32)
    packet_masks = np.zeros_like(packets)
    hand_mask = np.ones(162, dtype=np.float32)
    hand_mask[36:54] = 0.0
    hand_mask[150:162] = 0.0
    for index, state in enumerate(states):
        packet = adapter.observation_to_proprio_d324({"state": state}, dual_arm=True)
        right_active = bool(np.any(valid_mask[index, :22] > 0.5))
        left_active = bool(np.any(valid_mask[index, 22:] > 0.5))
        if left_active:
            packets[index, :162] = packet[:162]
            packet_masks[index, :162] = hand_mask
        if right_active:
            packets[index, 162:] = packet[162:]
            packet_masks[index, 162:] = hand_mask
    return packets, packet_masks


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但 torch.cuda.is_available() 为 False。")

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if args.use_checkpoint_config:
        checkpoint_header = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg = checkpoint_header.get("config") if isinstance(checkpoint_header, dict) else None
        if not isinstance(cfg, dict):
            raise ValueError("--use-checkpoint-config 要求 checkpoint 包含 config 字典。")
        del checkpoint_header
    else:
        cfg = load_config(args.config)
    if cfg.get("experiment", {}).get("stage") != "stage1_pretrain":
        raise ValueError("本脚本只支持 v2 stage1_pretrain 配置。")
    dataset = _build_dataset(cfg, args.split, args.dataset_name, args.source_kind)
    if not 0 <= args.sample_index < len(dataset):
        raise IndexError(f"sample-index={args.sample_index} 超出 [0, {len(dataset)})")
    sample = dataset[args.sample_index]
    model, weight_source = _load_model(cfg, checkpoint_path, device, args.weights)
    pred_norm = _reconstruct(
        model,
        sample,
        device=device,
        action_view=args.action_view,
        use_amp=not args.no_amp,
    )

    gt_norm = sample["demo_action"].numpy()
    norm_valid_mask = sample["valid_mask"].numpy()
    stats = sample.get("normalizer_stats")
    if stats is None:
        raise RuntimeError("样本缺少 normalizer_stats，无法还原模型输出。")
    representation = str(stats.get("representation", "absolute_d324"))
    if representation in {"dexjoco_native", "dexjoco_native44"}:
        gt_native = unnormalize_native(gt_norm, stats)
        pred_native = unnormalize_native(pred_norm, stats)
        allegro_model_path = cfg.get("data", {}).get("allegro_model_path")
        gt_abs, d324_valid_mask = _native44_to_d324(
            gt_native, norm_valid_mask, allegro_model_path=allegro_model_path
        )
        pred_abs, _ = _native44_to_d324(
            pred_native, norm_valid_mask, allegro_model_path=allegro_model_path
        )
    else:
        gt_abs = unnormalize_action_norm(gt_norm, stats)
        pred_abs = unnormalize_action_norm(pred_norm, stats)
        d324_valid_mask = norm_valid_mask

    frame_indices = sample.get("action_target_frame_index", sample["sampled_action_indices"])
    frame_indices = torch.as_tensor(frame_indices).cpu().numpy().astype(np.int64)
    if args.max_frames > 0:
        limit = min(args.max_frames, len(frame_indices))
        frame_indices = frame_indices[:limit]
        gt_norm, pred_norm = gt_norm[:limit], pred_norm[:limit]
        gt_abs, pred_abs = gt_abs[:limit], pred_abs[:limit]
        norm_valid_mask = norm_valid_mask[:limit]
        d324_valid_mask = d324_valid_mask[:limit]

    dataset_path = Path(sample["source_dataset_path"])
    episode_index = int(sample["episode_index"])
    record = _load_episode_record(dataset_path, episode_index)
    video_path, video_frame_offset = _resolve_video_source(
        dataset_path, episode_index, args.camera, record
    )
    source_frame_indices = frame_indices + video_frame_offset
    frames, source_video_fps = _decode_frames(video_path, source_frame_indices)
    height, width = frames[0].shape[:2]
    gt_camera, pred_camera, exact_intrinsic, camera_meta = _maybe_convert_world_to_camera(
        gt_abs, pred_abs, record, dataset_path.name, width, height
    )
    intrinsic = exact_intrinsic if exact_intrinsic is not None else _intrinsic_from_record(record, width, height, args)
    frame_metrics, summary = _metrics(
        gt_norm,
        pred_norm,
        gt_camera,
        pred_camera,
        norm_valid_mask,
        d324_valid_mask,
    )

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_output_path = output_path.with_name(f".{output_path.stem}.mp4v{output_path.suffix}")
    output_fps = float(args.fps or sample.get("action_fps") or source_video_fps or 10.0)
    writer = cv2.VideoWriter(
        str(raw_output_path), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, (width * 3, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"无法创建临时输出视频: {raw_output_path}")
    try:
        for index, frame in enumerate(frames):
            gt_panel = _overlay_packet(
                frame, gt_camera[index], d324_valid_mask[index], intrinsic, GT_COLORS
            )
            pred_panel = _overlay_packet(
                frame, pred_camera[index], d324_valid_mask[index], intrinsic, PRED_COLORS
            )
            row = frame_metrics[index]
            raw_panel = _panel(frame, "Raw source", f"source frame {int(source_frame_indices[index])}")
            gt_panel = _panel(gt_panel, "Ground truth", "left=cyan, right=green")
            pred_panel = _panel(
                pred_panel,
                f"Stage-1 reconstruction ({args.action_view})",
                f"joint RMSE {row['joint_rmse_mm']:.1f} mm | norm MAE {row['normalized_mae']:.4f}",
            )
            writer.write(np.concatenate([raw_panel, gt_panel, pred_panel], axis=1))
    finally:
        writer.release()
    try:
        _transcode_browser_compatible_mp4(raw_output_path, output_path)
    finally:
        raw_output_path.unlink(missing_ok=True)

    report = {
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(checkpoint_path),
        "weight_source": weight_source,
        "split": args.split,
        "dataset_name_filter": args.dataset_name,
        "source_kind_filter": args.source_kind,
        "sample_index": args.sample_index,
        "task_id": sample.get("task_id"),
        "dataset_path": str(dataset_path),
        "episode_index": episode_index,
        "action_view": args.action_view,
        "action_representation": representation,
        "camera": args.camera,
        "video_path": str(video_path),
        "video_frame_offset": video_frame_offset,
        "output_fps": output_fps,
        "video_codec": "h264",
        "num_frames": len(frames),
        "intrinsic": np.asarray(intrinsic).tolist(),
        "camera_geometry": camera_meta,
        "summary": summary,
        "per_frame": frame_metrics,
    }
    report_path = output_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"✅ video: {output_path}")
    print(f"✅ report: {report_path}")
    print("Summary: " + ", ".join(f"{key}={value:.4f}" for key, value in summary.items()))


if __name__ == "__main__":
    main()
