#!/usr/bin/env python3
"""Generate explicit seed-0/50-episode configs for the published model bundle."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPO_ID = "modelarchivek7m29/model-checkpoints"
REVISION = "f0edb8d45f13332d9fcc7a4b94d56782a02876b2"
TASKS = ("click_mouse", "fold_glasses", "hammer_nail", "pick_bucket", "pinch_tongs", "water_plant",
         "bimanual_assembly", "bimanual_hanoi", "bimanual_microwave_cook", "bimanual_photograph", "bimanual_unlock_ipad")


def evaluation_config(bundle, model_id, demo_path, output_root, gpu_ids):
    bundle = Path(bundle).resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    rows = {row["id"]: row for row in manifest["stage2_models"]}
    if model_id not in rows:
        raise ValueError(f"Unknown Stage-2 model: {model_id}")
    row = rows[model_id]
    task_names = [model_id.split("/")[-1]] if model_id.startswith("single_task/") else list(TASKS)
    return dict(checkpoint_path=str(bundle / row["checkpoint"]), policy_config=str(bundle / row["config"]),
                demo_path=str(Path(demo_path).resolve()), output_root=str(Path(output_root).resolve()),
                batch_name=model_id.replace("/", "__"), tasks=task_names, config_set="rand_obj",
                test_mode="formal_seed0", seeds=[0], runs_per_seed=50, execution_mode="dexjoco_official",
                controller_hz=30, policy_hz=30, return_horizon=0, official_replan_ratio=0.6,
                official_overlap_mode="blend", official_blend_window=0, official_fast_observations=True,
                stats_path="", record_video=False, use_amp=True, resume=True, evaluation_gpu_ids=gpu_ids,
                post_train_eval=dict(checkpoint_global_step=row["training_step"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, default=ROOT / "checkpoints/iclr27_release")
    parser.add_argument("--download", action="store_true", help="Download the pinned public bundle before preparing configs")
    parser.add_argument("--model", action="append", help="Published model ID; repeat, or omit for all 15 Stage-2 models")
    parser.add_argument("--demo-path", type=Path, required=True, help="Local converted DexJoCo demonstrations")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/released_seed0")
    parser.add_argument("--config-root", type=Path, default=ROOT / "runtime/released_seed0_configs")
    parser.add_argument("--gpu-pool", default="0", help="Comma-separated physical GPU indices")
    args = parser.parse_args()
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(REPO_ID, revision=REVISION, local_dir=str(args.release_root))
    manifest = json.loads((args.release_root / "manifest.json").read_text())
    model_ids = args.model or [row["id"] for row in manifest["stage2_models"]]
    gpu_ids = [int(value) for value in args.gpu_pool.split(",")]
    if not gpu_ids or min(gpu_ids) < 0 or len(set(gpu_ids)) != len(gpu_ids):
        parser.error("GPU indices must be distinct nonnegative integers")
    import yaml
    from dex_runtime.linux_loacl.run_batch_eval import build_plans
    for model_id in model_ids:
        cfg = evaluation_config(args.release_root, model_id, args.demo_path, args.output_root, gpu_ids)
        build_plans(cfg)  # Fail before launching workers if assets or task configurations are missing.
        path = args.config_root / model_id.replace("/", "__") / "eval_verified.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(path.resolve())


if __name__ == "__main__":
    main()
