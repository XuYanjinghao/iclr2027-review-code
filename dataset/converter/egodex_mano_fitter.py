"""Confidence-weighted full MANO fitting for EgoDex 21-joint tracks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class MANOFitResult:
    d162: np.ndarray
    valid_mask: np.ndarray
    betas: np.ndarray
    fit_rmse: np.ndarray
    source_joint_valid: np.ndarray


class EgoDexMANOFitter:
    """Fit one shared shape and per-frame full MANO pose for each hand."""

    def __init__(
        self,
        mano_model_path: str,
        *,
        device: str = "cuda",
        confidence_threshold: float = 0.05,
        min_valid_joints: int = 12,
        max_fit_rmse_m: float = 0.03,
        batch_size: int = 256,
        shape_sample_frames: int = 64,
        shape_iterations: int = 120,
        pose_iterations: int = 80,
        learning_rate: float = 0.03,
        temporal_weight: float = 1e-3,
    ) -> None:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - environment diagnostic
            raise ImportError("EgoDex MANO fitting requires torch and smplx") from exc
        from .mano_utils import create_mano_layer

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"MANO fitting requested device={device!r}, but CUDA is unavailable. "
                "Use worker_device=cpu only for smoke tests."
            )
        self.torch = torch
        self.device = torch.device(device)
        self.layers = {
            "left": create_mano_layer(
                mano_model_path, is_rhand=False, use_pca=False,
                flat_hand_mean=False, device=str(self.device)
            ),
            "right": create_mano_layer(
                mano_model_path, is_rhand=True, use_pca=False,
                flat_hand_mean=False, device=str(self.device)
            ),
        }
        self.confidence_threshold = float(confidence_threshold)
        self.min_valid_joints = int(min_valid_joints)
        self.max_fit_rmse_m = float(max_fit_rmse_m)
        self.batch_size = int(batch_size)
        self.shape_sample_frames = int(shape_sample_frames)
        self.shape_iterations = int(shape_iterations)
        self.pose_iterations = int(pose_iterations)
        self.learning_rate = float(learning_rate)
        self.temporal_weight = float(temporal_weight)

    def _optimize(
        self,
        layer: Any,
        target: Any,
        weights: Any,
        *,
        betas: Any,
        optimize_betas: bool,
        iterations: int,
        initial: tuple[Any, Any, Any] | None = None,
    ) -> tuple[Any, Any, Any, Any, Any]:
        torch = self.torch
        frames = target.shape[0]
        if initial is None:
            global_orient = torch.zeros(frames, 3, device=self.device, requires_grad=True)
            hand_pose = torch.zeros(frames, 45, device=self.device, requires_grad=True)
            transl_init = target[:, 0].detach().clone()
            transl = transl_init.requires_grad_(True)
        else:
            global_orient = initial[0].detach().clone().requires_grad_(True)
            hand_pose = initial[1].detach().clone().requires_grad_(True)
            transl = initial[2].detach().clone().requires_grad_(True)
        betas = betas.detach().clone().requires_grad_(optimize_betas)
        parameters = [global_orient, hand_pose, transl]
        if optimize_betas:
            parameters.append(betas)
        optimizer = torch.optim.Adam(parameters, lr=self.learning_rate)

        for _ in range(iterations):
            optimizer.zero_grad(set_to_none=True)
            expanded_betas = betas.expand(frames, -1)
            predicted = layer.forward(
                global_orient,
                hand_pose,
                transl=transl,
                betas=expanded_betas,
                detach=False,
            )["joints_21"]
            residual = predicted - target
            point_loss = torch.nn.functional.smooth_l1_loss(
                residual, torch.zeros_like(residual), beta=0.01, reduction="none"
            ).sum(dim=-1)
            denom = weights.sum().clamp(min=1.0)
            loss = (point_loss * weights).sum() / denom
            loss = loss + 1e-4 * hand_pose.square().mean()
            if optimize_betas:
                loss = loss + 1e-3 * betas.square().mean()
            if frames > 1:
                loss = loss + self.temporal_weight * (
                    (global_orient[1:] - global_orient[:-1]).square().mean()
                    + (hand_pose[1:] - hand_pose[:-1]).square().mean()
                    + (transl[1:] - transl[:-1]).square().mean()
                )
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            predicted = layer.forward(
                global_orient,
                hand_pose,
                transl=transl,
                betas=betas.expand(frames, -1),
                detach=False,
            )["joints_21"]
        return (
            global_orient.detach(),
            hand_pose.detach(),
            transl.detach(),
            betas.detach(),
            predicted.detach(),
        )

    def fit(
        self,
        hand: str,
        joints_camera: np.ndarray,
        confidence: np.ndarray,
    ) -> MANOFitResult:
        torch = self.torch
        joints = np.asarray(joints_camera, dtype=np.float32)
        confidence = np.asarray(confidence, dtype=np.float32)
        if joints.ndim != 3 or joints.shape[1:] != (21, 3):
            raise ValueError(f"Expected joints [T,21,3], got {joints.shape}")
        if confidence.shape != joints.shape[:2]:
            raise ValueError(f"Expected confidence {joints.shape[:2]}, got {confidence.shape}")

        finite = np.all(np.isfinite(joints), axis=-1)
        source_valid = finite & (confidence >= self.confidence_threshold)
        weights_np = np.where(source_valid, np.clip(confidence, 0.0, 1.0), 0.0).astype(np.float32)
        target_np = np.nan_to_num(joints, copy=True)
        target = torch.as_tensor(target_np, device=self.device)
        weights = torch.as_tensor(weights_np, device=self.device)
        layer = self.layers[hand]

        valid_counts = source_valid.sum(axis=1)
        candidates = np.flatnonzero(valid_counts >= self.min_valid_joints)
        if len(candidates) == 0:
            return MANOFitResult(
                d162=np.zeros((len(joints), 162), dtype=np.float32),
                valid_mask=np.zeros((len(joints), 162), dtype=np.float32),
                betas=np.zeros(10, dtype=np.float32),
                fit_rmse=np.full(len(joints), np.inf, dtype=np.float32),
                source_joint_valid=source_valid,
            )

        ranked = candidates[np.argsort(weights_np[candidates].sum(axis=1))[::-1]]
        shape_indices = np.sort(ranked[: self.shape_sample_frames])
        betas = torch.zeros(1, 10, device=self.device)
        _, _, _, betas, _ = self._optimize(
            layer,
            target[shape_indices],
            weights[shape_indices],
            betas=betas,
            optimize_betas=True,
            iterations=self.shape_iterations,
        )

        all_orient = []
        all_pose = []
        all_joints = []
        warm: tuple[Any, Any, Any] | None = None
        for start in range(0, len(joints), self.batch_size):
            end = min(len(joints), start + self.batch_size)
            initial = None
            if warm is not None:
                length = end - start
                initial = tuple(value[-1:].expand(length, -1) for value in warm)
            orient, pose, transl, _, predicted = self._optimize(
                layer,
                target[start:end],
                weights[start:end],
                betas=betas,
                optimize_betas=False,
                iterations=self.pose_iterations,
                initial=initial,
            )
            warm = (orient, pose, transl)
            all_orient.append(orient)
            all_pose.append(pose)
            all_joints.append(predicted)

        orient = torch.cat(all_orient).cpu().numpy()
        pose = torch.cat(all_pose).cpu().numpy()
        fitted = torch.cat(all_joints).cpu().numpy()
        weighted_sq = ((fitted - target_np) ** 2).sum(axis=-1) * weights_np
        rmse = np.sqrt(
            weighted_sq.sum(axis=1) / np.maximum(weights_np.sum(axis=1), 1.0)
        ).astype(np.float32)
        frame_valid = (
            (valid_counts >= self.min_valid_joints)
            & np.isfinite(rmse)
            & (rmse <= self.max_fit_rmse_m)
        )

        from .mano_utils import axis_angle_to_6d

        finger_6d = axis_angle_to_6d(pose.reshape(-1, 3)).reshape(len(joints), 90)
        wrist_6d = axis_angle_to_6d(orient)
        wrist = fitted[:, 0]
        joints_rel = fitted - wrist[:, None]
        d162 = np.concatenate(
            [finger_6d, wrist_6d, wrist, joints_rel.reshape(len(joints), 63)],
            axis=1,
        ).astype(np.float32)
        mask = np.repeat(frame_valid[:, None], 162, axis=1).astype(np.float32)
        d162 *= mask
        return MANOFitResult(
            d162=d162,
            valid_mask=mask,
            betas=betas.cpu().numpy().reshape(10).astype(np.float32),
            fit_rmse=rmse,
            source_joint_valid=source_valid,
        )
