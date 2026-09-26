#!/usr/bin/env python3
"""从 DexJoCo 专家 action-D324 逐步差分生成 runtime delta limiter 配置。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from dex_runtime.windows_local.d324_adapter import D324AdapterConfig, DexJoCoD324Adapter


SCHEMA = "d324_state_action_v2"


def _task_dirs(root: Path) -> list[Path]:
    if (root / "meta" / "info.json").is_file():
        return [root]
    return sorted({path.parent.parent for path in root.rglob("meta/info.json")})


def _quantile(values: list[np.ndarray], q: float, name: str) -> float:
    if not values:
        raise ValueError(f"没有可用于计算 {name} 的专家动作差分")
    flat = np.concatenate([value.reshape(-1) for value in values])
    return float(np.quantile(flat, q))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("configs/dex_runtime_delta_limits_d324_v2.json"),
    )
    parser.add_argument("--quantile", type=float, default=0.995)
    parser.add_argument("--safety-scale", type=float, default=1.25)
    parser.add_argument("--allegro-model-path", default=None)
    args = parser.parse_args()

    wrist_deltas: list[np.ndarray] = []
    hand_deltas: list[np.ndarray] = []
    episode_count = 0
    frame_count = 0
    for task_dir in _task_dirs(args.dataset_root):
        info = json.loads((task_dir / "meta" / "info.json").read_text(encoding="utf-8"))
        if info.get("data_schema") != SCHEMA:
            raise ValueError(f"{task_dir} 不是 {SCHEMA} 数据")
        for parquet_path in sorted((task_dir / "data").rglob("*.parquet")):
            table = pq.read_table(
                parquet_path,
                columns=["episode_index", "action", "action_valid_mask"],
            )
            episode_indices = np.asarray(table["episode_index"].to_numpy(), dtype=np.int64)
            actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            masks = np.asarray(table["action_valid_mask"].to_pylist(), dtype=np.float32)
            for episode_index in np.unique(episode_indices):
                select = episode_indices == episode_index
                episode_actions = actions[select]
                episode_masks = masks[select]
                left_valid = bool(np.any(episode_masks[:, :162] > 0.5))
                right_valid = bool(np.any(episode_masks[:, 162:] > 0.5))
                if not left_valid and not right_valid:
                    continue
                dual_arm = left_valid and right_valid
                side = "left" if left_valid and not right_valid else "right"
                adapter = DexJoCoD324Adapter(
                    D324AdapterConfig(
                        single_arm_side=side,
                        hand_qpos_source="allegro_fk",
                        allegro_model_path=args.allegro_model_path,
                    )
                )
                env_actions = np.stack(
                    [adapter.action_d324_to_env_action(action, dual_arm) for action in episode_actions],
                    axis=0,
                )
                if env_actions.shape[0] < 2:
                    continue
                delta = np.abs(np.diff(env_actions, axis=0))
                wrist_deltas.append(delta[:, 0:6])
                hand_deltas.append(delta[:, 6:22])
                if dual_arm:
                    wrist_deltas.append(delta[:, 22:28])
                    hand_deltas.append(delta[:, 28:44])
                episode_count += 1
                frame_count += int(env_actions.shape[0])

    q = min(max(float(args.quantile), 0.0), 1.0)
    scale = max(float(args.safety_scale), 0.0)
    payload = {
        "data_schema": SCHEMA,
        "source_dataset": str(args.dataset_root.resolve()),
        "quantile": q,
        "safety_scale": scale,
        "max_wrist_delta": _quantile(wrist_deltas, q, "wrist") * scale,
        "max_hand_delta": _quantile(hand_deltas, q, "hand") * scale,
        "episodes": episode_count,
        "frames": frame_count,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"已写入: {args.output}")


if __name__ == "__main__":
    main()
