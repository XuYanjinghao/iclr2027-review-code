#!/usr/bin/env python3
"""抽样审计 D324 v2 数据 schema、state/action 语义和腕部目标差异。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


SCHEMA = "d324_state_action_v2"
REQUIRED_COLUMNS = {
    "observation.state",
    "observation.state_valid_mask",
    "action",
    "action_valid_mask",
}
WRIST_POSITION_INDICES = np.asarray([96, 97, 98, 258, 259, 260], dtype=np.int64)


def _task_dirs(roots: list[Path]) -> list[Path]:
    result: list[Path] = []
    for root in roots:
        if (root / "meta" / "info.json").is_file():
            result.append(root)
            continue
        result.extend(path.parent.parent for path in root.rglob("meta/info.json"))
    return sorted(set(path.resolve() for path in result))


def _rows(table, name: str) -> np.ndarray:
    return np.asarray(table[name].combine_chunks().to_pylist(), dtype=np.float32)


def _episode_semantics(task_dir: Path) -> set[str]:
    path = task_dir / "meta" / "episodes.jsonl"
    if not path.exists():
        return set()
    semantics = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line).get("action_semantics")
            if value:
                semantics.add(str(value))
    return semantics


def audit_task(task_dir: Path, *, max_frames: int, seed: int) -> dict[str, object]:
    info = json.loads((task_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    if info.get("data_schema") != SCHEMA:
        raise ValueError(
            f"{task_dir}: data_schema={info.get('data_schema')!r}，期望 {SCHEMA!r}"
        )
    parquet_paths = sorted((task_dir / "data").rglob("*.parquet"))
    if not parquet_paths:
        raise ValueError(f"{task_dir}: 没有 parquet 文件")

    states: list[np.ndarray] = []
    state_masks: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    action_masks: list[np.ndarray] = []
    for path in parquet_paths:
        schema_names = set(pq.read_schema(path).names)
        missing = REQUIRED_COLUMNS - schema_names
        if missing:
            raise ValueError(f"{path}: 缺少列 {sorted(missing)}")
        table = pq.read_table(path, columns=sorted(REQUIRED_COLUMNS))
        states.append(_rows(table, "observation.state"))
        state_masks.append(_rows(table, "observation.state_valid_mask"))
        actions.append(_rows(table, "action"))
        action_masks.append(_rows(table, "action_valid_mask"))

    state = np.concatenate(states, axis=0)
    state_mask = np.concatenate(state_masks, axis=0)
    action = np.concatenate(actions, axis=0)
    action_mask = np.concatenate(action_masks, axis=0)
    if state.shape != action.shape or state.shape[1:] != (324,):
        raise ValueError(f"{task_dir}: state/action 形状异常 {state.shape}/{action.shape}")
    if state_mask.shape != state.shape or action_mask.shape != action.shape:
        raise ValueError(f"{task_dir}: valid mask 与数据形状不一致")

    rng = np.random.default_rng(seed)
    sample_count = min(max_frames, state.shape[0])
    indices = rng.choice(state.shape[0], size=sample_count, replace=False)
    wrist_valid = (
        (state_mask[indices][:, WRIST_POSITION_INDICES] > 0.5)
        & (action_mask[indices][:, WRIST_POSITION_INDICES] > 0.5)
    )
    wrist_delta = np.abs(
        action[indices][:, WRIST_POSITION_INDICES]
        - state[indices][:, WRIST_POSITION_INDICES]
    )
    valid_values = wrist_delta[wrist_valid]
    return {
        "task": task_dir.name,
        "frames": int(state.shape[0]),
        "sampled": int(sample_count),
        "mean_wrist_abs_delta_cm": (
            float(valid_values.mean() * 100.0) if valid_values.size else None
        ),
        "action_semantics": sorted(_episode_semantics(task_dir)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_roots", nargs="+", type=Path)
    parser.add_argument("--max-frames-per-task", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tasks = _task_dirs(args.dataset_roots)
    if not tasks:
        raise SystemExit("没有找到 LeRobot task 目录")
    failures = []
    for index, task_dir in enumerate(tasks):
        try:
            result = audit_task(
                task_dir,
                max_frames=max(1, int(args.max_frames_per_task)),
                seed=int(args.seed) + index,
            )
            print(json.dumps(result, ensure_ascii=False))
        except Exception as exc:
            failures.append(f"{task_dir}: {exc}")
    if failures:
        raise SystemExit("审计失败:\n" + "\n".join(failures))
    print(f"审计通过: {len(tasks)} 个任务，schema={SCHEMA}")


if __name__ == "__main__":
    main()
