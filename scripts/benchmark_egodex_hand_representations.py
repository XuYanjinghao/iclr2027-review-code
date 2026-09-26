#!/usr/bin/env python3
"""Benchmark EgoDex hand-representation conversion strategies on real samples.

The benchmark intentionally excludes video transcoding and source checksums:
those are representation-independent and have already been measured by the
video-only pipeline.  It compares MANO optimization budgets with two
non-optimization baselines and records only measured results.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.converter.egodex_geometry import egodex_joint_names
from dataset.converter.egodex_mano_fitter import EgoDexMANOFitter, MANOFitResult


MANO_POSE_CHAINS = (
    (5, 6, 7),      # index
    (9, 10, 11),    # middle
    (17, 18, 19),   # pinky
    (13, 14, 15),   # ring
    (1, 2, 3),      # thumb
)


@dataclass(frozen=True)
class Sample:
    path: str
    part: str
    task: str
    source_frames: int
    benchmark_frames: int
    length_bin: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="/data/archive/anonymous/egodex/extracted",
        help="Directory containing extracted part*/task/*.hdf5 files.",
    )
    parser.add_argument(
        "--mano-model-path",
        default=str(PROJECT_ROOT.parent / "weights" / "MANO"),
    )
    parser.add_argument("--episodes-per-bin", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "outputs" / "egodex_hand_representation_benchmark"),
    )
    return parser.parse_args()


def length_bin(frames: int) -> str | None:
    if 80 <= frames <= 200:
        return "short"
    if 250 <= frames <= 500:
        return "medium"
    if 700 <= frames <= 1200:
        return "long"
    return None


def select_samples(
    root: Path,
    *,
    episodes_per_bin: int,
    max_frames: int,
    seed: int,
) -> list[Sample]:
    paths = sorted(root.glob("part*/*/*.hdf5"))
    random.Random(seed).shuffle(paths)
    selected: dict[str, list[Sample]] = {"short": [], "medium": [], "long": []}
    used_tasks: set[tuple[str, str]] = set()
    for path in paths:
        part, task = path.parts[-3], path.parts[-2]
        task_key = (part, task)
        if task_key in used_tasks:
            continue
        try:
            with h5py.File(path, "r") as handle:
                frames = int(handle["transforms/camera"].shape[0])
        except (OSError, KeyError):
            continue
        bucket = length_bin(frames)
        if bucket is None or len(selected[bucket]) >= episodes_per_bin:
            continue
        selected[bucket].append(
            Sample(
                path=str(path),
                part=part,
                task=task,
                source_frames=frames,
                benchmark_frames=min(frames, max_frames),
                length_bin=bucket,
            )
        )
        used_tasks.add(task_key)
        if all(len(items) >= episodes_per_bin for items in selected.values()):
            break
    if not all(len(items) == episodes_per_bin for items in selected.values()):
        raise RuntimeError(
            "Could not select the requested stratified sample: "
            + ", ".join(f"{key}={len(value)}" for key, value in selected.items())
        )
    samples = [item for bucket in ("short", "medium", "long") for item in selected[bucket]]
    if len({sample.part for sample in samples}) < 2:
        raise RuntimeError("Stratified sample did not cover at least two EgoDex parts")
    return samples


def project_to_rotation(matrix: np.ndarray) -> np.ndarray:
    u, _, vh = np.linalg.svd(matrix)
    rotation = u @ vh
    determinant = np.linalg.det(rotation)
    if np.any(determinant < 0):
        u = u.copy()
        u[determinant < 0, :, -1] *= -1
        rotation = u @ vh
    return rotation.astype(np.float32)


def load_hand_tracks(sample: Sample) -> dict[str, Any]:
    frames = sample.benchmark_frames
    with h5py.File(sample.path, "r") as handle:
        camera = np.asarray(handle["transforms/camera"][:frames], dtype=np.float32)
        tracks: dict[str, Any] = {"camera": camera}
        for hand in ("left", "right"):
            names = egodex_joint_names(hand)
            transforms = np.stack(
                [
                    np.asarray(handle[f"transforms/{name}"][:frames], dtype=np.float32)
                    for name in names
                ],
                axis=1,
            )
            confidence_group = handle.get("confidences")
            confidence = np.stack(
                [
                    (
                        np.asarray(confidence_group[name][:frames], dtype=np.float32)
                        if confidence_group is not None and name in confidence_group
                        else np.ones(frames, dtype=np.float32)
                    )
                    for name in names
                ],
                axis=1,
            )
            tracks[hand] = {
                "transforms_world": transforms,
                "confidence": confidence,
            }

    rotation_camera_from_world = np.transpose(camera[:, :3, :3], (0, 2, 1))
    translation_world_from_camera = camera[:, :3, 3]
    for hand in ("left", "right"):
        transforms = tracks[hand]["transforms_world"]
        positions_world = transforms[:, :, :3, 3]
        tracks[hand]["joints_camera"] = np.einsum(
            "tij,tkj->tki",
            rotation_camera_from_world,
            positions_world - translation_world_from_camera[:, None],
        ).astype(np.float32)
        rotations_world = project_to_rotation(transforms[:, :, :3, :3])
        tracks[hand]["rotations_camera"] = np.einsum(
            "tij,tkjl->tkil",
            rotation_camera_from_world,
            rotations_world,
        ).astype(np.float32)
    return tracks


def matrix_to_6d(matrix: np.ndarray) -> np.ndarray:
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1).astype(np.float32)


def rotation_6d_to_matrix(rotation: np.ndarray) -> np.ndarray:
    first = rotation[..., :3]
    second = rotation[..., 3:6]
    first = first / np.maximum(np.linalg.norm(first, axis=-1, keepdims=True), 1e-8)
    second = second - (first * second).sum(axis=-1, keepdims=True) * first
    second = second / np.maximum(np.linalg.norm(second, axis=-1, keepdims=True), 1e-8)
    third = np.cross(first, second)
    return np.stack([first, second, third], axis=-1)


def direct_transform_d162(track: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rotations = track["rotations_camera"]
    wrist_rotation = rotations[:, 0]
    local_rotations = []
    for chain in MANO_POSE_CHAINS:
        parent = wrist_rotation
        for joint_index in chain:
            child = rotations[:, joint_index]
            local_rotations.append(np.einsum("tji,tjk->tik", parent, child))
            parent = child
    local_rotations = np.stack(local_rotations, axis=1)
    joints = track["joints_camera"]
    joints_rel = joints - joints[:, :1]
    d162 = np.concatenate(
        [
            matrix_to_6d(local_rotations).reshape(len(joints), 90),
            matrix_to_6d(wrist_rotation),
            joints[:, 0],
            joints_rel.reshape(len(joints), 63),
        ],
        axis=1,
    ).astype(np.float32)
    valid = (
        np.isfinite(joints).all(axis=-1)
        & (track["confidence"] >= 0.05)
    ).sum(axis=1) >= 12
    return d162, local_rotations, valid


def keypoint_only_d162(track: dict[str, Any]) -> np.ndarray:
    joints = track["joints_camera"]
    identity_6d = np.asarray([1, 0, 0, 0, 1, 0], dtype=np.float32)
    rotations = np.tile(identity_6d, (len(joints), 16))
    return np.concatenate(
        [rotations[:, :90], rotations[:, 90:96], joints[:, 0], (joints - joints[:, :1]).reshape(len(joints), 63)],
        axis=1,
    ).astype(np.float32)


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def fit_variant(
    samples: list[Sample],
    tracks: list[dict[str, Any]],
    *,
    mano_model_path: str,
    shape_iterations: int,
    pose_iterations: int,
) -> tuple[dict[tuple[int, str], MANOFitResult], dict[str, float]]:
    synchronize()
    init_start = time.perf_counter()
    fitter = EgoDexMANOFitter(
        mano_model_path,
        device="cuda",
        batch_size=256,
        shape_sample_frames=64,
        shape_iterations=shape_iterations,
        pose_iterations=pose_iterations,
    )
    synchronize()
    init_seconds = time.perf_counter() - init_start
    results = {}
    synchronize()
    run_start = time.perf_counter()
    for sample_index, _sample in enumerate(samples):
        for hand in ("left", "right"):
            track = tracks[sample_index][hand]
            results[(sample_index, hand)] = fitter.fit(
                hand,
                track["joints_camera"],
                track["confidence"],
            )
    synchronize()
    run_seconds = time.perf_counter() - run_start
    return results, {"init_seconds": init_seconds, "run_seconds": run_seconds}


def d162_rotation_matrices(d162: np.ndarray) -> np.ndarray:
    fingers = rotation_6d_to_matrix(d162[:, :90].reshape(-1, 15, 6))
    wrist = rotation_6d_to_matrix(d162[:, 90:96])[:, None]
    return np.concatenate([fingers, wrist], axis=1)


def geodesic_degrees(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    relative = np.einsum("...ji,...jk->...ik", reference, candidate)
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def temporal_jitter_mm(
    d162: np.ndarray,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    joints = d162[:, 99:162].reshape(-1, 21, 3)
    if len(joints) < 3:
        return np.asarray([], dtype=np.float32)
    jitter = np.linalg.norm(np.diff(joints, n=2, axis=0), axis=-1)
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        triplet_valid = valid[:-2] & valid[1:-1] & valid[2:]
        jitter = jitter[triplet_valid]
    return jitter.reshape(-1) * 1000.0


def direct_fk_rmse_mm(
    fitter: EgoDexMANOFitter,
    hand: str,
    track: dict[str, Any],
    local_rotations: np.ndarray,
) -> np.ndarray:
    frames = len(local_rotations)
    global_rotation = track["rotations_camera"][:, 0]
    global_axis_angle = Rotation.from_matrix(global_rotation).as_rotvec().astype(np.float32)
    local_axis_angle = (
        Rotation.from_matrix(local_rotations.reshape(-1, 3, 3))
        .as_rotvec()
        .reshape(frames, 45)
        .astype(np.float32)
    )
    device = fitter.device
    with torch.no_grad():
        predicted = fitter.layers[hand].forward(
            torch.as_tensor(global_axis_angle, device=device),
            torch.as_tensor(local_axis_angle, device=device),
            transl=torch.zeros(frames, 3, device=device),
            betas=torch.zeros(frames, 10, device=device),
            detach=True,
        )["joints_21"].cpu().numpy()
    predicted_rel = predicted - predicted[:, :1]
    source = track["joints_camera"]
    source_rel = source - source[:, :1]
    return np.sqrt(((predicted_rel - source_rel) ** 2).sum(axis=-1).mean(axis=1)) * 1000.0


def percentile(values: list[float] | np.ndarray, q: float) -> float | None:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(np.percentile(array, q)) if len(array) else None


def summarize_fit(
    name: str,
    results: dict[tuple[int, str], MANOFitResult],
    samples: list[Sample],
    timing: dict[str, float],
    full_results: dict[tuple[int, str], MANOFitResult],
) -> dict[str, Any]:
    rmse = []
    validity = []
    angles = []
    jitter = []
    for key, result in results.items():
        finite_rmse = result.fit_rmse[np.isfinite(result.fit_rmse)] * 1000.0
        rmse.extend(finite_rmse.tolist())
        candidate_valid = result.valid_mask[:, 0] > 0
        validity.extend(candidate_valid.tolist())
        jitter.extend(temporal_jitter_mm(result.d162, candidate_valid).tolist())
        reference = full_results[key]
        reference_valid = reference.valid_mask[:, 0] > 0
        comparison_valid = candidate_valid & reference_valid
        angle_values = geodesic_degrees(
                d162_rotation_matrices(reference.d162),
                d162_rotation_matrices(result.d162),
            )
        angles.extend(angle_values[comparison_valid].reshape(-1).tolist())
    total_frames = sum(sample.benchmark_frames for sample in samples)
    return {
        "method": name,
        "canonical_d324_compatible": True,
        **timing,
        "episodes": len(samples),
        "frames": total_frames,
        "frames_per_second": total_frames / timing["run_seconds"],
        "fit_rmse_median_mm": percentile(rmse, 50),
        "fit_rmse_p95_mm": percentile(rmse, 95),
        "valid_frame_rate": float(np.mean(validity)),
        "rotation_error_vs_full_median_deg": percentile(angles, 50),
        "rotation_error_vs_full_p95_deg": percentile(angles, 95),
        "joint_temporal_jitter_median_mm_per_frame2": percentile(jitter, 50),
    }


def benchmark_direct_methods(
    samples: list[Sample],
    tracks: list[dict[str, Any]],
    full_results: dict[tuple[int, str], MANOFitResult],
    validation_fitter: EgoDexMANOFitter,
) -> list[dict[str, Any]]:
    direct_outputs = {}
    local_rotations = {}
    direct_valid_by_key = {}
    direct_validity = []
    synchronize()
    start = time.perf_counter()
    for sample_index, _sample in enumerate(samples):
        for hand in ("left", "right"):
            output, local, valid = direct_transform_d162(tracks[sample_index][hand])
            direct_outputs[(sample_index, hand)] = output
            local_rotations[(sample_index, hand)] = local
            direct_valid_by_key[(sample_index, hand)] = valid
            direct_validity.extend(valid.tolist())
    direct_seconds = time.perf_counter() - start

    keypoint_outputs = {}
    start = time.perf_counter()
    for sample_index, _sample in enumerate(samples):
        for hand in ("left", "right"):
            keypoint_outputs[(sample_index, hand)] = keypoint_only_d162(
                tracks[sample_index][hand]
            )
    keypoint_seconds = time.perf_counter() - start

    direct_angles = []
    direct_jitter = []
    keypoint_angles = []
    keypoint_jitter = []
    fk_rmse = []
    synchronize()
    validation_start = time.perf_counter()
    for key, output in direct_outputs.items():
        reference = full_results[key]
        reference_valid = reference.valid_mask[:, 0] > 0
        valid = direct_valid_by_key[key]
        comparison_valid = reference_valid & valid
        direct_angle_values = geodesic_degrees(
                d162_rotation_matrices(reference.d162),
                d162_rotation_matrices(output),
            )
        direct_angles.extend(direct_angle_values[comparison_valid].reshape(-1).tolist())
        direct_jitter.extend(temporal_jitter_mm(output, valid).tolist())
        sample_index, hand = key
        fk_values = direct_fk_rmse_mm(
                validation_fitter,
                hand,
                tracks[sample_index][hand],
                local_rotations[key],
            )
        fk_rmse.extend(fk_values[valid].tolist())
        keypoint = keypoint_outputs[key]
        keypoint_angle_values = geodesic_degrees(
                d162_rotation_matrices(reference.d162),
                d162_rotation_matrices(keypoint),
            )
        keypoint_angles.extend(keypoint_angle_values[reference_valid].reshape(-1).tolist())
        keypoint_jitter.extend(temporal_jitter_mm(keypoint, valid).tolist())
    synchronize()
    validation_seconds = time.perf_counter() - validation_start
    total_frames = sum(sample.benchmark_frames for sample in samples)

    return [
        {
            "method": "raw_transform_direct",
            "canonical_d324_compatible": "unverified",
            "init_seconds": 0.0,
            "run_seconds": direct_seconds,
            "validation_seconds_excluded_from_speed": validation_seconds,
            "episodes": len(samples),
            "frames": total_frames,
            "frames_per_second": total_frames / direct_seconds,
            "fit_rmse_median_mm": None,
            "fit_rmse_p95_mm": None,
            "source_joint_storage_rmse_mm": 0.0,
            "valid_frame_rate": float(np.mean(direct_validity)),
            "rotation_error_vs_full_median_deg": percentile(direct_angles, 50),
            "rotation_error_vs_full_p95_deg": percentile(direct_angles, 95),
            "mano_fk_consistency_rmse_median_mm": percentile(fk_rmse, 50),
            "mano_fk_consistency_rmse_p95_mm": percentile(fk_rmse, 95),
            "joint_temporal_jitter_median_mm_per_frame2": percentile(direct_jitter, 50),
        },
        {
            "method": "keypoint_only_noncanonical",
            "canonical_d324_compatible": False,
            "init_seconds": 0.0,
            "run_seconds": keypoint_seconds,
            "episodes": len(samples),
            "frames": total_frames,
            "frames_per_second": total_frames / keypoint_seconds,
            "fit_rmse_median_mm": None,
            "fit_rmse_p95_mm": None,
            "source_joint_storage_rmse_mm": 0.0,
            "valid_frame_rate": float(np.mean(direct_validity)),
            "rotation_error_vs_full_median_deg": percentile(keypoint_angles, 50),
            "rotation_error_vs_full_p95_deg": percentile(keypoint_angles, 95),
            "mano_fk_consistency_rmse_median_mm": None,
            "mano_fk_consistency_rmse_p95_mm": None,
            "joint_temporal_jitter_median_mm_per_frame2": percentile(keypoint_jitter, 50),
        },
    ]


def write_results(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    fieldnames = sorted({key for row in payload["results"] for key in row})
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(payload["results"])
    lines = [
        "# EgoDex hand-representation benchmark",
        "",
        f"- Generated: {payload['generated_at']}",
        f"- GPU: {payload['environment']['gpu']}",
        f"- Episodes: {len(payload['samples'])}",
        f"- Frames: {sum(item['benchmark_frames'] for item in payload['samples'])}",
        "- Video transcoding and SHA256 are excluded equally for all methods.",
        "",
        "| Method | D324 compatible | FPS | RMSE median / p95 (mm) | Valid rate | "
        "Rotation Δ median / p95 (deg) | FK consistency median / p95 (mm) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["results"]:
        rmse_median = row.get("fit_rmse_median_mm")
        rmse_p95 = row.get("fit_rmse_p95_mm")
        rmse = (
            f"{rmse_median:.3f} / {rmse_p95:.3f}"
            if rmse_median is not None and rmse_p95 is not None
            else "N/A"
        )
        angle_median = row.get("rotation_error_vs_full_median_deg")
        angle_p95 = row.get("rotation_error_vs_full_p95_deg")
        angle = (
            f"{angle_median:.2f} / {angle_p95:.2f}"
            if angle_median is not None and angle_p95 is not None
            else "N/A"
        )
        if row.get("mano_fk_consistency_rmse_median_mm") is None:
            fk = "N/A"
        else:
            fk = (
                f"{row['mano_fk_consistency_rmse_median_mm']:.3f} / "
                f"{row['mano_fk_consistency_rmse_p95_mm']:.3f}"
            )
        lines.append(
            f"| {row['method']} | {row['canonical_d324_compatible']} | "
            f"{row['frames_per_second']:.2f} | {rmse} | "
            f"{row['valid_frame_rate']:.4f} | {angle} | {fk} |"
        )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for the MANO benchmark")
    samples = select_samples(
        Path(args.input),
        episodes_per_bin=args.episodes_per_bin,
        max_frames=args.max_frames,
        seed=args.seed,
    )
    tracks = [load_hand_tracks(sample) for sample in samples]
    variants = (
        ("mano_full_120_80", 120, 80),
        ("mano_high_100_70", 100, 70),
        ("mano_mid_80_60", 80, 60),
        ("mano_balanced_60_40", 60, 40),
        ("mano_fast_40_25", 40, 25),
    )
    all_results = []
    fit_outputs = {}
    timings = {}
    for name, shape_iterations, pose_iterations in variants:
        print(
            f"[benchmark] {name}: shape_iterations={shape_iterations} "
            f"pose_iterations={pose_iterations}",
            flush=True,
        )
        outputs, timing = fit_variant(
            samples,
            tracks,
            mano_model_path=args.mano_model_path,
            shape_iterations=shape_iterations,
            pose_iterations=pose_iterations,
        )
        fit_outputs[name] = outputs
        timings[name] = timing
    full_outputs = fit_outputs["mano_full_120_80"]
    for name, _, _ in variants:
        all_results.append(
            summarize_fit(
                name,
                fit_outputs[name],
                samples,
                timings[name],
                full_outputs,
            )
        )
    validation_fitter = EgoDexMANOFitter(
        args.mano_model_path,
        device="cuda",
        batch_size=256,
        shape_iterations=1,
        pose_iterations=1,
    )
    all_results.extend(
        benchmark_direct_methods(samples, tracks, full_outputs, validation_fitter)
    )
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": {
            "seed": args.seed,
            "episodes_per_bin": args.episodes_per_bin,
            "max_frames": args.max_frames,
            "video_transcoding_included": False,
            "source_checksum_included": False,
            "full_mano_is_rotation_reference": True,
            "direct_fk_uses_zero_beta": True,
        },
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "samples": [asdict(sample) for sample in samples],
        "results": all_results,
    }
    output_dir = Path(args.output)
    write_results(output_dir, payload)
    print(json.dumps(all_results, ensure_ascii=False, indent=2))
    print(f"[benchmark] results={output_dir}", flush=True)


if __name__ == "__main__":
    main()
