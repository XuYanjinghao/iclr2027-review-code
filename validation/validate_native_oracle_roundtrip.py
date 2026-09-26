"""Validate the raw44 -> D324 -> raw44 oracle round-trip.

The input is a NumPy array with shape ``[T, 44]`` (right raw22 followed by
left raw22).  No delta limiter is enabled: this measures representation loss,
not deployment safety limiting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from dataset.dexjoco_native import native_action_to_d324, d324_to_native_action
from dex_runtime.windows_local.d324_adapter import D324AdapterConfig, DexJoCoD324Adapter


def _load(path: Path, *, single_arm: bool = False) -> np.ndarray:
    loaded = np.load(path)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        key = "raw44" if "raw44" in loaded.files else loaded.files[0]
        loaded = loaded[key]
    values = np.asarray(loaded, dtype=np.float32)
    expected = 22 if single_arm else 44
    if values.ndim != 2 or values.shape[1] not in ({22, 44} if single_arm else {44}):
        raise ValueError(f"expected [T,{expected}] (or padded [T,44] in single-arm mode), got {values.shape}")
    if single_arm and values.shape[1] == 44:
        if not np.allclose(values[:, 22:], 0.0):
            raise ValueError("single-arm input has nonzero left-hand raw22 values")
        values = values[:, :22]
    if not np.isfinite(values).all():
        raise ValueError("raw44 contains NaN or Inf")
    return values


def _summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        "mean": float(np.mean(values)),
        "p50": float(np.quantile(values, 0.50)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
    }


def measure(raw44: np.ndarray, recovered: np.ndarray) -> dict[str, object]:
    rows: dict[str, object] = {"frames": int(len(raw44)), "hands": {}}
    hands = (("right", 0),) if raw44.shape[1] == 22 else (("right", 0), ("left", 22))
    for name, start in hands:
        pos = np.linalg.norm(raw44[:, start : start + 3] - recovered[:, start : start + 3], axis=1)
        rot = np.empty(len(raw44), dtype=np.float64)
        for i, (a, b) in enumerate(zip(raw44[:, start + 3 : start + 6], recovered[:, start + 3 : start + 6])):
            rot[i] = (R.from_rotvec(a).inv() * R.from_rotvec(b)).magnitude()
        qpos = np.abs(raw44[:, start + 6 : start + 22] - recovered[:, start + 6 : start + 22])
        rows["hands"][name] = {
            "tcp_position_m": _summary(pos),
            "tcp_rotation_deg": _summary(np.rad2deg(rot)),
            "allegro_qpos_abs_rad": _summary(qpos),
            "qpos_per_dof_max_rad": np.max(qpos, axis=0).tolist(),
        }
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw44", type=Path)
    parser.add_argument("--single-arm", action="store_true", help="Interpret input as right raw22, or padded right-first raw44.")
    parser.add_argument("--max-frames", type=int, default=0, help="Only process the first N frames (0 = all).")
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--allegro-model-path", default=None)
    parser.add_argument("--max-position-m", type=float, default=None)
    parser.add_argument("--max-rotation-deg", type=float, default=None)
    parser.add_argument("--max-qpos-rad", type=float, default=None)
    args = parser.parse_args()

    raw44 = _load(args.raw44, single_arm=args.single_arm)
    stride = max(1, int(args.frame_stride))
    raw44 = raw44[::stride]
    if args.max_frames > 0:
        raw44 = raw44[: int(args.max_frames)]
    adapter = DexJoCoD324Adapter(
        D324AdapterConfig(
            hand_qpos_source="allegro_fk",
            allegro_model_path=args.allegro_model_path,
            max_wrist_delta=None,
            max_hand_delta=None,
        )
    )
    d324 = native_action_to_d324(raw44, dual_arm=not args.single_arm, adapter=adapter)
    recovered, _ = d324_to_native_action(d324, adapter=adapter)
    if args.single_arm:
        recovered = recovered[:, :22]
    result = measure(raw44, recovered)

    failures: list[str] = []
    for hand, metrics in result["hands"].items():
        if args.max_position_m is not None and metrics["tcp_position_m"]["max"] > args.max_position_m:
            failures.append(f"{hand}.tcp_position_m.max")
        if args.max_rotation_deg is not None and metrics["tcp_rotation_deg"]["max"] > args.max_rotation_deg:
            failures.append(f"{hand}.tcp_rotation_deg.max")
        if args.max_qpos_rad is not None and metrics["allegro_qpos_abs_rad"]["max"] > args.max_qpos_rad:
            failures.append(f"{hand}.allegro_qpos_abs_rad.max")
    result["pass"] = not failures
    result["failed_metrics"] = failures
    print(json.dumps(result, indent=2))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
