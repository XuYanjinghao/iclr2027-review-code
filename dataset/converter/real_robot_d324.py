"""D324 conversion for the synchronized dual-iiwa/DexHand recordings."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares, minimize_scalar

from dataset.action_preprocessing import _matrix_to_rotation_6d
from dataset.d324_coordinate_frames import transform_absolute_d324


DEX12_SUFFIXES = (
    "th_rot", "th_mcp", "th_dip", "ff_spr", "ff_mcp", "ff_dip",
    "mf_mcp", "mf_dip", "rf_mcp", "rf_dip", "lf_mcp", "lf_dip",
)
FINGER_NUMBERS = {"thumb": 1, "index": 2, "middle": 3, "ring": 4, "pinky": 5}
D324_FINGER_ORDER = ("index", "middle", "pinky", "ring", "thumb")
KEYPOINT_FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")


def load_calibration(path: str | Path, *, require_camera: bool = False) -> dict[str, Any]:
    path = Path(path)
    calibration = json.loads(path.read_text())
    scene = Path(calibration["scene_model"]["path"])
    digest = hashlib.sha256(scene.read_bytes()).hexdigest()
    if digest != calibration["scene_model"]["sha256"]:
        raise ValueError(f"scene SHA256 mismatch: {digest}")
    camera = calibration["third_person_camera_from_world"]
    if require_camera and (
        camera.get("status") != "verified"
        or camera.get("rotation_3x3") is None
        or camera.get("translation_m") is None
    ):
        raise ValueError("physical third-person camera extrinsic is missing or unverified")
    return calibration


def dex12_deg_to_q20(values: np.ndarray) -> np.ndarray:
    values = np.deg2rad(np.asarray(values, dtype=np.float64))
    if values.shape != (12,):
        raise ValueError(f"expected DexHand D12, got {values.shape}")
    th_rot, th_mcp, th_dip = values[:3]
    ff_spr, ff_mcp, ff_dip = values[3:6]
    mf_mcp, mf_dip, rf_mcp, rf_dip, lf_mcp, lf_dip = values[6:]
    return np.asarray([
        th_rot, th_mcp, th_dip, th_dip,
        ff_spr, ff_mcp, ff_dip, ff_dip,
        0.0, mf_mcp, mf_dip, mf_dip,
        ff_spr, rf_mcp, rf_dip, rf_dip,
        ff_spr, lf_mcp, lf_dip, lf_dip,
    ])


def _rpy_quat_wxyz(rpy_deg: list[float]) -> np.ndarray:
    xyzw = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_quat()
    return xyzw[[3, 0, 1, 2]]


def _quat_mul_wxyz(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = lhs
    w2, x2, y2, z2 = rhs
    out = np.asarray([
        w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
        w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2,
    ])
    return out / np.linalg.norm(out)


class RealRobotD324FK:
    """MuJoCo FK plus the recorded physical cross-arm hand assignment."""

    def __init__(self, calibration: dict[str, Any]):
        import mujoco

        self.mujoco = mujoco
        self.calibration = calibration
        self.model = mujoco.MjModel.from_xml_path(calibration["scene_model"]["path"])
        self.model.body("left_hand_flipper").quat[:] = _rpy_quat_wxyz(
            calibration["dexhand"]["left_mount_rpy_deg"]
        )
        right_flipper = self.model.body("hand_flipper")
        right_flipper.quat[:] = _quat_mul_wxyz(
            _rpy_quat_wxyz(calibration["dexhand"]["right_mount_delta_rpy_deg"]),
            right_flipper.quat.copy(),
        )
        self.data = mujoco.MjData(self.model)
        self.arm_addr = {
            side: np.asarray([self.model.joint(n).qposadr[0] for n in names], dtype=int)
            for side, names in {
                "right": calibration["scene_model"]["right_arm_joints"],
                "left": calibration["scene_model"]["left_arm_joints"],
            }.items()
        }
        self.hand_addr = {
            "left": np.asarray([self.model.joint(f"left_l_f_joint{f}_{j}").qposadr[0] for f in range(1, 6) for j in range(1, 5)]),
            "right": np.asarray([self.model.joint(f"r_f_joint{f}_{j}").qposadr[0] for f in range(1, 6) for j in range(1, 5)]),
        }
        self._mount = self._measure_mounts()
        self.arm_limits = {
            side: np.asarray([self.model.joint(name).range.copy() for name in names])
            for side, names in {
                "right": calibration["scene_model"]["right_arm_joints"],
                "left": calibration["scene_model"]["left_arm_joints"],
            }.items()
        }

    def _measure_mounts(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        self.data.qpos[:] = 0
        self.mujoco.mj_forward(self.model, self.data)
        result = {}
        # Hand meshes follow the recorded pairing: left DexHand/right iiwa and vice versa.
        # Keeping each hand's original flipper rotation preserves the EEF-to-palm transform.
        for side, site, palm in (("left", "eef", "left_hand_base"), ("right", "left_eef", "right_hand_base")):
            eef_r = self.data.site(site).xmat.reshape(3, 3).copy()
            eef_p = self.data.site(site).xpos.copy()
            palm_r = self.data.body(palm).xmat.reshape(3, 3).copy()
            palm_p = self.data.body(palm).xpos.copy()
            result[side] = (eef_r.T @ palm_r, eef_r.T @ (palm_p - eef_p))
        return result

    def _arm_pose(self, side: str, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.arm_addr[side]] = q
        self.mujoco.mj_forward(self.model, self.data)
        site = self.data.site("eef" if side == "right" else "left_eef")
        return site.xmat.reshape(3, 3).copy(), site.xpos.copy()

    def _local_hand(self, side: str, q20: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.hand_addr[side]] = q20
        self.mujoco.mj_forward(self.model, self.data)
        prefix = "left_l_f_link" if side == "left" else "r_f_link"
        palm_name = "left_hand_base" if side == "left" else "right_hand_base"
        palm = self.data.body(palm_name)
        palm_r = palm.xmat.reshape(3, 3).copy()
        palm_p = palm.xpos.copy()
        points = [np.zeros(3)]
        for finger in KEYPOINT_FINGER_ORDER:
            f = FINGER_NUMBERS[finger]
            for suffix in ("2", "3", "4", "tip"):
                p = self.data.body(f"{prefix}{f}_{suffix}").xpos.copy()
                points.append(palm_r.T @ (p - palm_p))
        return np.asarray(points), palm_r

    @staticmethod
    def _finger_pose(q20: np.ndarray) -> np.ndarray:
        out = np.zeros(90, dtype=np.float32)
        for slot, finger in enumerate(D324_FINGER_ORDER):
            f = FINGER_NUMBERS[finger] - 1
            q = q20[4*f:4*f+4]
            for joint_slot, angle in enumerate((q[0] + q[1], q[2], q[3])):
                mat = Rotation.from_rotvec([0, 0, angle]).as_matrix()
                out[(slot*3+joint_slot)*6:(slot*3+joint_slot+1)*6] = mat[:, :2].flatten(order="F")
        return out

    def pack(self, canonical_side: str, arm_q: np.ndarray, dex12_deg: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        arm_side = "right" if canonical_side == "left" else "left"
        hand_side = canonical_side
        arm_r, arm_p = self._arm_pose(arm_side, arm_q)
        q20 = dex12_deg_to_q20(dex12_deg)
        local_points, _ = self._local_hand(hand_side, q20)
        mount_r, mount_p = self._mount[hand_side]
        palm_r = arm_r @ mount_r
        palm_p = arm_p + arm_r @ mount_p
        d162 = np.zeros(162, dtype=np.float32)
        d162[:90] = self._finger_pose(q20)
        d162[90:96] = _matrix_to_rotation_6d(palm_r[None].astype(np.float32))[0]
        d162[96:99] = palm_p
        d162[99:] = (local_points @ palm_r.T).reshape(-1)
        return d162, {"eef_position": arm_p, "palm_position": palm_p}

    @staticmethod
    def _rotation_6d_matrix(value: np.ndarray) -> np.ndarray:
        value = np.asarray(value, dtype=np.float64).reshape(6)
        first = value[:3] / np.linalg.norm(value[:3])
        second = value[3:] - first * np.dot(first, value[3:])
        second /= np.linalg.norm(second)
        return np.stack([first, second, np.cross(first, second)], axis=1)

    def d162_to_eef_pose(self, canonical_side: str, d162: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Recover the physical arm EEF target from an encoded palm pose."""
        hand_side = canonical_side
        palm_r = self._rotation_6d_matrix(np.asarray(d162)[90:96])
        palm_p = np.asarray(d162, dtype=np.float64)[96:99]
        mount_r, mount_p = self._mount[hand_side]
        eef_r = palm_r @ mount_r.T
        eef_p = palm_p - eef_r @ mount_p
        return eef_r, eef_p

    def solve_arm_ik(
        self,
        canonical_side: str,
        d162: np.ndarray,
        seed_q: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Sequential bounded IK; D324 constrains pose, not the redundant q7 nullspace."""
        arm_side = "right" if canonical_side == "left" else "left"
        target_r, target_p = self.d162_to_eef_pose(canonical_side, d162)
        limits = self.arm_limits[arm_side]
        q = np.clip(np.asarray(seed_q, dtype=np.float64).copy(), limits[:, 0], limits[:, 1])
        site_name = "eef" if arm_side == "right" else "left_eef"
        site_id = int(self.model.site(site_name).id)
        dof = np.asarray([self.model.joint(name).dofadr[0] for name in (
            self.calibration["scene_model"]["right_arm_joints"]
            if arm_side == "right"
            else self.calibration["scene_model"]["left_arm_joints"]
        )], dtype=int)
        iterations = 0
        for iterations in range(40):
            actual_r, actual_p = self._arm_pose(arm_side, q)
            position_error = target_p - actual_p
            rotation_error = Rotation.from_matrix(target_r @ actual_r.T).as_rotvec()
            if np.linalg.norm(position_error) < 1e-7 and np.linalg.norm(rotation_error) < 1e-6:
                break
            jacp = np.zeros((3, self.model.nv), dtype=np.float64)
            jacr = np.zeros((3, self.model.nv), dtype=np.float64)
            self.mujoco.mj_jacSite(self.model, self.data, jacp, jacr, site_id)
            jacobian = np.vstack([jacp[:, dof], jacr[:, dof]])
            error = np.concatenate([position_error, rotation_error])
            damping = 1e-6
            delta = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + damping * np.eye(6), error
            )
            max_step = float(np.max(np.abs(delta)))
            if max_step > 0.2:
                delta *= 0.2 / max_step
            q = np.clip(q + delta, limits[:, 0], limits[:, 1])
        actual_r, actual_p = self._arm_pose(arm_side, q)
        return q, {
            "position_error_m": float(np.linalg.norm(actual_p - target_p)),
            "rotation_error_deg": float(np.rad2deg(np.linalg.norm(Rotation.from_matrix(actual_r.T @ target_r).as_rotvec()))),
            "nfev": int(iterations + 1),
            "success": bool(np.linalg.norm(actual_p - target_p) < 1e-5),
        }

    def decode_hand_d162(
        self,
        canonical_side: str,
        d162: np.ndarray,
        seed_deg: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Invert DexHand D162 geometry to the twelve hardware joint commands."""
        target = np.asarray(d162, dtype=np.float64)
        palm_r = self._rotation_6d_matrix(target[90:96])
        target_local = target[99:162].reshape(21, 3) @ palm_r
        matrices = [self._rotation_6d_matrix(value) for value in target[:90].reshape(15, 6)]
        angles = np.asarray([np.arctan2(matrix[1, 0], matrix[0, 0]) for matrix in matrices])
        angles[angles < -1e-6] += 2.0 * np.pi

        # MCP stores q1+q2. Link-2 position is independent of q2, so the two
        # otherwise-merged hardware angles are recovered from its geometry.
        def recover_first_joint(q20_index: int, point_index: int, upper_rad: float) -> float:
            def objective(value: float) -> float:
                probe = np.zeros(20, dtype=np.float64)
                probe[q20_index] = value
                points, _ = self._local_hand(canonical_side, probe)
                return float(np.sum((points[point_index] - target_local[point_index]) ** 2))
            return float(minimize_scalar(objective, bounds=(0.0, upper_rad), method="bounded", options={"xatol": 1e-12}).x)

        thumb_rotation = recover_first_joint(0, 1, np.deg2rad(150.0))
        finger_spread = recover_first_joint(4, 5, np.deg2rad(30.0))
        index_sum, middle_sum, pinky_sum, ring_sum, thumb_sum = angles[[0, 3, 6, 9, 12]]
        index_dip, middle_dip, pinky_dip, ring_dip, thumb_dip = angles[[1, 4, 7, 10, 13]]
        values_rad = np.asarray([
            thumb_rotation, thumb_sum - thumb_rotation, thumb_dip,
            finger_spread, index_sum - finger_spread, index_dip,
            middle_sum, middle_dip, ring_sum - finger_spread, ring_dip,
            pinky_sum - finger_spread, pinky_dip,
        ])
        values_deg = np.rad2deg(values_rad)
        lower = np.zeros(12, dtype=float)
        upper = np.asarray([150, 90, 90, 30, 90, 90, 90, 90, 90, 90, 90, 90], dtype=float)
        values_deg = np.clip(values_deg, lower, upper)
        q20 = dex12_deg_to_q20(values_deg)
        points, _ = self._local_hand(canonical_side, q20)
        encoded_rotation = self._finger_pose(q20)
        return values_deg, {
            "keypoint_rmse_mm": float(np.sqrt(np.mean((points - target_local) ** 2)) * 1000.0),
            "max_rotation_6d_error": float(np.max(np.abs(encoded_rotation - target[:90]))),
            "success": True,
        }


def _columns(row: pd.Series, names: list[str]) -> np.ndarray:
    return row[names].to_numpy(dtype=np.float64)


def convert_episode(
    episode_dir: str | Path,
    calibration: dict[str, Any],
    *,
    target_frame: str = "mujoco_world",
    fk: RealRobotD324FK | None = None,
) -> dict[str, Any]:
    episode_dir = Path(episode_dir)
    complete = json.loads((episode_dir / "_COMPLETE.json").read_text())
    timeline = [json.loads(line) for line in (episode_dir / "timeline.jsonl").read_text().splitlines()]
    csv = pd.read_csv(complete["matched_control_csv"], low_memory=False)
    csv_times = csv["time_unix"].to_numpy(dtype=np.float64)
    query_times = np.asarray([x["server_time_ns"] for x in timeline], dtype=np.float64) / 1e9
    indices = np.searchsorted(csv_times, query_times, side="right") - 1
    indices = np.clip(indices, 0, len(csv) - 1)
    sync_age = query_times - csv_times[indices]
    robot_valid = np.asarray([bool(x.get("robot_valid", True)) for x in timeline])
    sync_valid = (sync_age >= -1e-6) & (sync_age <= 0.05)
    valid_sync_age = sync_age[robot_valid & sync_valid]
    if valid_sync_age.size == 0:
        raise ValueError(f"episode has no synchronized robot-valid frames: {episode_dir}")

    fk = fk or RealRobotD324FK(calibration)
    states, actions, masks = [], [], []
    fk_errors = []
    for item, csv_index in zip(timeline, indices):
        row = csv.iloc[int(csv_index)]
        state_hands, action_hands = [], []
        frame_valid = bool(item.get("robot_valid", True)) and bool(sync_valid[len(states)])
        for canonical_side, arm_side, dex_side in (("left", "right", "left"), ("right", "left", "right")):
            q_actual = _columns(row, [f"{arm_side}_iiwa_q_{i}_rad" for i in range(1, 8)])
            q_command = _columns(row, [f"{arm_side}_iiwa_cmd_{i}_rad" for i in range(1, 8)])
            hand_actual = _columns(row, [f"{dex_side}_dex_actual_{s}_deg" for s in DEX12_SUFFIXES])
            hand_command = _columns(row, [f"{dex_side}_dex_cmd_{s}_deg" for s in DEX12_SUFFIXES])
            state_hand, diagnostics = fk.pack(canonical_side, q_actual, hand_actual)
            action_hand, _ = fk.pack(canonical_side, q_command, hand_command)
            state_hands.append(state_hand)
            action_hands.append(action_hand)
            logged = _columns(row, [f"{arm_side}_iiwa_eef_{axis}_m" for axis in "xyz"])
            fk_errors.append(float(np.linalg.norm(logged - diagnostics["eef_position"])))
            frame_valid &= np.all(np.isfinite(state_hand)) and np.all(np.isfinite(action_hand))
        state = np.concatenate(state_hands)
        action = np.concatenate(action_hands)
        states.append(state)
        actions.append(action)
        masks.append(np.full(324, float(frame_valid), dtype=np.float32))

    states = np.asarray(states, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    if target_frame == "third_person_camera_opencv":
        camera = calibration["third_person_camera_from_world"]
        if camera.get("status") != "verified" or camera.get("rotation_3x3") is None:
            raise ValueError("physical third-person camera extrinsic is missing or unverified")
        states = transform_absolute_d324(states, camera["rotation_3x3"], camera["translation_m"])
        actions = transform_absolute_d324(actions, camera["rotation_3x3"], camera["translation_m"])
    elif target_frame != "mujoco_world":
        raise ValueError(f"unsupported target frame: {target_frame}")
    windows = [json.loads(line) for line in (episode_dir / "training_windows.jsonl").read_text().splitlines()]
    valid_by_frame = np.all(np.asarray(masks) > 0, axis=1)
    rejected_invalid_windows = []
    retained_windows = []
    for window in windows:
        start = int(window["action_start_frame"])
        stop = int(window["action_end_frame_inclusive"]) + 1
        if stop - start != 30:
            raise ValueError(f"non-30-frame window in {episode_dir}: {window}")
        if np.all(valid_by_frame[start:stop]):
            retained_windows.append(window)
        else:
            rejected_invalid_windows.append(window)
    return {
        "state": states,
        "action": actions,
        "valid_mask": np.asarray(masks),
        "timeline": timeline,
        "windows": retained_windows,
        "source_window_count": len(windows),
        "rejected_invalid_window_count": len(rejected_invalid_windows),
        "sync_age_s": sync_age,
        "valid_sync_age_s": valid_sync_age,
        "rejected_sync_frame_count": int(np.sum(robot_valid & ~sync_valid)),
        "fk_error_m": np.asarray(fk_errors),
        "coordinate_frame": target_frame,
        "source_control_csv": complete["matched_control_csv"],
    }
