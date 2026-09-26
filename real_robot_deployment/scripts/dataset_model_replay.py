#!/usr/bin/env python3
"""Teacher-forced dataset rollout through the complete deployment policy path."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "egl")

from real_robot_deploy.action_decoder import SafeActionDecoder
from real_robot_deploy.config import load_config
from real_robot_deploy.controller import _next_seed
from real_robot_deploy.d324 import load_codec
from real_robot_deploy.dataset_episode import EpisodeVideoReader, load_dataset_episode
from real_robot_deploy.hardware import PhysicalState
from real_robot_deploy.local_policy import LocalStage2Policy


DEFAULT_DATASET = ROOT.parent / "real_robot_d324_final_world_v1_384"
DEFAULT_CONFIG = ROOT / "configs/deployment_server_validation.yaml"


def _metrics(prediction: np.ndarray, target: np.ndarray, boundaries: list[int]) -> dict[str, Any]:
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    absolute = np.abs(error)
    wrist_dims = np.r_[96:99, 258:261]
    keypoint_dims = np.r_[99:162, 261:324]

    def boundary_jumps(values: np.ndarray) -> list[float]:
        return [
            float(np.linalg.norm(values[index, wrist_dims] - values[index - 1, wrist_dims]))
            for index in boundaries
            if 0 < index < len(values)
        ]

    predicted_jumps = boundary_jumps(prediction)
    target_jumps = boundary_jumps(target)
    return {
        "frames": int(prediction.shape[0]),
        "d324_mae": float(absolute.mean()),
        "d324_rmse": float(np.sqrt(np.mean(error**2))),
        "d324_abs_p95": float(np.percentile(absolute, 95)),
        "wrist_position_rmse_m": float(np.sqrt(np.mean(error[:, wrist_dims] ** 2))),
        "hand_keypoint_rmse_m": float(np.sqrt(np.mean(error[:, keypoint_dims] ** 2))),
        "stitch_boundary_wrist_jump_l2_m": predicted_jumps,
        "target_boundary_wrist_jump_l2_m": target_jumps,
        "max_stitch_boundary_wrist_jump_l2_m": max(predicted_jumps, default=0.0),
    }


def _offline_decoder(codec: Any) -> SafeActionDecoder:
    return SafeActionDecoder(
        codec,
        {
            "max_ik_position_error_m": float("inf"),
            "max_ik_rotation_error_deg": float("inf"),
            "max_arm_target_jump_rad": float("inf"),
            "max_hand_target_jump_deg": float("inf"),
        },
    )


def _zero_seed() -> PhysicalState:
    return PhysicalState(
        left_arm_q=np.zeros(7, dtype=np.float64),
        right_arm_q=np.zeros(7, dtype=np.float64),
        left_hand_deg=np.zeros(12, dtype=np.float64),
        right_hand_deg=np.zeros(12, dtype=np.float64),
        sampled_at=0.0,
    )


def validate_deployment_safety(
    *, config: dict[str, Any], initial_state_d324: np.ndarray, prediction: np.ndarray
) -> dict[str, Any]:
    """Run the exact deployment decoder gates without sending hardware commands."""
    codec = load_codec(config)
    relaxed = _offline_decoder(codec)
    initial_command, _ = relaxed.decode(initial_state_d324, _zero_seed())
    seed = _next_seed(initial_command)
    strict = SafeActionDecoder(codec, config["safety"])
    max_arm_jump = 0.0
    max_hand_jump = 0.0
    for frame_offset, action in enumerate(prediction):
        try:
            command, _ = strict.decode(action, seed)
        except Exception as exc:
            return {
                "passed": False,
                "passed_frames": int(frame_offset),
                "failed_frame_offset": int(frame_offset),
                "error": str(exc),
            }
        max_arm_jump = max(
            max_arm_jump,
            float(np.max(np.abs(command.left_arm_q - seed.left_arm_q))),
            float(np.max(np.abs(command.right_arm_q - seed.right_arm_q))),
        )
        max_hand_jump = max(
            max_hand_jump,
            float(np.max(np.abs(command.left_hand_deg - seed.left_hand_deg))),
            float(np.max(np.abs(command.right_hand_deg - seed.right_hand_deg))),
        )
        seed = _next_seed(command)
    return {
        "passed": True,
        "passed_frames": int(len(prediction)),
        "failed_frame_offset": None,
        "max_arm_jump_rad": max_arm_jump,
        "max_hand_jump_deg": max_hand_jump,
    }


def _set_command_pose(codec: Any, command: Any) -> None:
    from dataset.converter.real_robot_d324 import dex12_deg_to_q20

    codec.data.qpos[codec.arm_addr["left"]] = command.left_arm_q
    codec.data.qpos[codec.arm_addr["right"]] = command.right_arm_q
    codec.data.qpos[codec.hand_addr["left"]] = dex12_deg_to_q20(command.left_hand_deg)
    codec.data.qpos[codec.hand_addr["right"]] = dex12_deg_to_q20(command.right_hand_deg)
    codec.mujoco.mj_forward(codec.model, codec.data)


def _label(frame: np.ndarray, text: str, color: tuple[int, int, int]) -> np.ndarray:
    output = np.ascontiguousarray(frame.copy())
    cv2.rectangle(output, (0, 0), (output.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(output, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return output


def _update_scene(renderer: Any, data: Any, camera: str) -> None:
    if camera.lower() in {"", "free", "default"}:
        renderer.update_scene(data)
        return
    renderer.update_scene(data, camera=camera)


def render_comparison(
    *,
    config: dict[str, Any],
    episode: Any,
    start_frame: int,
    prediction: np.ndarray,
    target: np.ndarray,
    output_path: Path,
    camera: str,
    deployment_safety: dict[str, Any],
) -> dict[str, float]:
    """Render source RGB, stitched prediction, and logged action side by side."""
    import mujoco

    codec = load_codec(config)
    reference_decoder = _offline_decoder(codec)
    # An offline diagnostic video still needs every frame when a predicted
    # action fails the separate deployment safety check.
    prediction_decoder = _offline_decoder(codec)
    initial, initial_diag = reference_decoder.decode(
        episode.states[start_frame], _zero_seed()
    )
    predicted_seed = _next_seed(initial)
    target_seed = _next_seed(initial)
    renderer = mujoco.Renderer(codec.model, height=480, width=640)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-s", "1920x480", "-r", "30",
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(output_path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    max_pred_pos = max_pred_rot = max_ref_pos = max_ref_rot = 0.0
    try:
        with EpisodeVideoReader(episode) as videos:
            for offset, (predicted_d324, target_d324) in enumerate(zip(prediction, target)):
                frame_index = start_frame + offset
                source = videos.read(frame_index)[0]
                source = cv2.resize(
                    cv2.cvtColor(source, cv2.COLOR_RGB2BGR), (640, 480), interpolation=cv2.INTER_LINEAR
                )

                predicted_command, pred_diag = prediction_decoder.decode(
                    predicted_d324, predicted_seed
                )
                _set_command_pose(codec, predicted_command)
                _update_scene(renderer, codec.data, camera)
                pred_frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                predicted_seed = _next_seed(predicted_command)

                target_command, ref_diag = reference_decoder.decode(target_d324, target_seed)
                _set_command_pose(codec, target_command)
                _update_scene(renderer, codec.data, camera)
                ref_frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                target_seed = _next_seed(target_command)

                max_pred_pos = max(
                    max_pred_pos,
                    pred_diag.left_arm_position_error_m,
                    pred_diag.right_arm_position_error_m,
                )
                max_pred_rot = max(
                    max_pred_rot,
                    pred_diag.left_arm_rotation_error_deg,
                    pred_diag.right_arm_rotation_error_deg,
                )
                max_ref_pos = max(
                    max_ref_pos,
                    ref_diag.left_arm_position_error_m,
                    ref_diag.right_arm_position_error_m,
                )
                max_ref_rot = max(
                    max_ref_rot,
                    ref_diag.left_arm_rotation_error_deg,
                    ref_diag.right_arm_rotation_error_deg,
                )
                safety_label = (
                    "model trajectory | OFFLINE, SAFETY FAILED"
                    if not deployment_safety["passed"] else "model stitched trajectory"
                )
                combined = np.ascontiguousarray(np.concatenate(
                    [
                        _label(source, f"dataset RGB | frame {frame_index}", (255, 255, 255)),
                        _label(pred_frame, safety_label, (0, 0, 255) if not deployment_safety["passed"] else (0, 255, 255)),
                        _label(ref_frame, "logged action reference", (0, 255, 0)),
                    ],
                    axis=1,
                ))
                assert encoder.stdin is not None
                encoder.stdin.write(combined.tobytes())
                if (offset + 1) % 100 == 0 or offset + 1 == len(prediction):
                    print(f"rendered {offset + 1}/{len(prediction)} frames", flush=True)
    finally:
        renderer.close()
        if encoder.stdin is not None:
            encoder.stdin.close()
        stderr = encoder.stderr.read() if encoder.stderr is not None else b""
        returncode = encoder.wait()
        if returncode != 0:
            raise RuntimeError(f"H.264 encoder failed ({returncode}): {stderr.decode(errors='replace')}")
    return {
        "initial_state_ik_max_position_error_m": max(
            initial_diag.left_arm_position_error_m,
            initial_diag.right_arm_position_error_m,
        ),
        "prediction_max_ik_position_error_m": max_pred_pos,
        "prediction_max_ik_rotation_error_deg": max_pred_rot,
        "reference_max_ik_position_error_m": max_ref_pos,
        "reference_max_ik_rotation_error_deg": max_ref_rot,
        "deployment_safety_passed": bool(deployment_safety["passed"]),
        "deployment_safety_frames_passed": int(deployment_safety["passed_frames"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run original real-robot dataset observations through Stage2 and stitch chunks"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET))
    parser.add_argument("--task-id", default="task1")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0, help="0 (default) renders the full episode")
    parser.add_argument("--execute-horizon", type=int, default=8)
    parser.add_argument("--device", default=None, help="e.g. cuda, cuda:0, or cpu")
    parser.add_argument("--camera", default="free")
    parser.add_argument("--output-dir", default=str(ROOT / "outputs/dataset_model_replay"))
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    # LocalStage2Policy changes cwd intentionally for portable model loading.
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    if args.device:
        config["model"]["device"] = args.device
    episode = load_dataset_episode(
        dataset_root, task_id=args.task_id, episode_index=args.episode_index
    )
    start = int(args.start_frame)
    if not 0 <= start < episode.num_frames:
        raise ValueError(f"start-frame={start} outside episode with {episode.num_frames} frames")
    if args.max_steps < 0:
        raise ValueError("max-steps must be nonnegative; 0 means the full remaining episode")
    steps = episode.num_frames - start if args.max_steps == 0 else min(args.max_steps, episode.num_frames - start)
    stop = start + steps
    execute_horizon = int(args.execute_horizon)
    if not 1 <= execute_horizon <= 30:
        raise ValueError("execute-horizon must be in [1,30]")

    policy = LocalStage2Policy(config)
    policy.start_episode(
        episode_id=f"dataset-{args.task_id}-{args.episode_index}", task_id=args.task_id
    )
    predictions: list[np.ndarray] = []
    boundaries: list[int] = []
    replans: list[int] = []
    inference_seconds: list[float] = []
    with EpisodeVideoReader(episode) as videos:
        # Prime the exact t-8 image when validating a slice that starts mid-episode.
        visual_stride = int(policy.backend.visual_frame_stride)
        if start > 0:
            prime = max(0, start - visual_stride)
            policy.predict(
                step=prime,
                state_d324=episode.states[prime],
                rgb_by_camera=videos.read(prime),
            )
        for frame in range(start, stop, execute_horizon):
            started = time.perf_counter()
            chunk = policy.predict(
                step=frame,
                state_d324=episode.states[frame],
                rgb_by_camera=videos.read(frame),
            )
            inference_seconds.append(time.perf_counter() - started)
            take = min(execute_horizon, stop - frame)
            if predictions:
                boundaries.append(sum(len(item) for item in predictions))
            predictions.append(chunk[:take])
            replans.append(frame)
            print(
                f"replan frame={frame} take={take} inference={inference_seconds[-1]:.3f}s",
                flush=True,
            )

    prediction = np.concatenate(predictions, axis=0).astype(np.float32, copy=False)
    target = episode.actions[start:stop]
    metrics = _metrics(prediction, target, boundaries)
    metrics.update(
        {
            "task_id": args.task_id,
            "episode_index": int(args.episode_index),
            "start_frame": start,
            "stop_frame_exclusive": stop,
            "execute_horizon": execute_horizon,
            "replan_frames": replans,
            "inference_seconds": inference_seconds,
            "inference_seconds_mean": float(np.mean(inference_seconds)),
            "inference_seconds_p95": float(np.percentile(inference_seconds, 95)),
            "teacher_forced_observations": True,
        }
    )
    metrics["deployment_safety"] = validate_deployment_safety(
        config=config,
        initial_state_d324=episode.states[start],
        prediction=prediction,
    )
    stem = f"{args.task_id}_episode{args.episode_index:06d}_frames{start:06d}-{stop - 1:06d}"
    npz_path = output_dir / f"{stem}.npz"
    np.savez_compressed(
        npz_path,
        predicted_action=prediction,
        target_action=target,
        observation_state=episode.states[start:stop],
        frame_indices=episode.frame_indices[start:stop],
        replan_frames=np.asarray(replans, dtype=np.int64),
    )
    if not args.no_video:
        video_path = output_dir / f"{stem}.mp4"
        metrics["mujoco"] = render_comparison(
            config=config,
            episode=episode,
            start_frame=start,
            prediction=prediction,
            target=target,
            output_path=video_path,
            camera=args.camera,
            deployment_safety=metrics["deployment_safety"],
        )
        metrics["video_path"] = str(video_path)
    metrics["trajectory_path"] = str(npz_path)
    metrics_path = output_dir / f"{stem}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"metrics={metrics_path}", flush=True)


if __name__ == "__main__":
    main()
