# Anonymous code snapshot for ICLR 2027 review

This snapshot contains the research source code, training and evaluation configurations, and environment specification for the submitted paper. It has no Git history or author account metadata.

## Anonymous project website

[Open the anonymous project website](https://anonymous.4open.science/w/arpg-review-homepage-D89E/) for robot demonstrations, the interactive action-space explanation, and experimental results.

## Setup

Create the environment from `environment.yml`, obtain the third-party datasets and model checkpoints under their respective licenses, then replace `/path/to/workspace` placeholders in local configuration files with paths on your machine. No raw restricted human videos, collected robot data, model weights, experiment logs, or tracker credentials are distributed in this review snapshot.

The main pipeline is organized under `dataset/` (conversion and preprocessing), `models/v3/` (action representation and generation), `train/` (training), `infer/` and `dex_runtime/` (inference and evaluation), and `configs/` (configuration). Hardware-specific deployment code is under `real_robot_deployment/`; its external robot assets are not included. Third-party software within this snapshot retains its original attribution and license files.

## Released weights and current action-chunk evaluation

The [public weight bundle](https://huggingface.co/modelarchivek7m29/model-checkpoints) contains the main paired action encoder/decoder, the main multi-task policy, eleven single-task policies, and the Raw Action, Action-MAE, and Action-iBOT ablations. The bundle's README lists training steps, codec contracts, model IDs and recorded evaluation results. Weights and associated metadata use **CC BY-NC 4.0 (noncommercial)**; third-party code and assets retain their respective licenses. The Action-iBOT archive retains its original codec metadata, including both its SigLIP and iBOT objective flags.

The source loader now reads the relocatable release directly, including its model-specific normalizer and latent statistics. Existing integrity and codec-contract checks remain enabled. Historical checkpoint layouts remain supported.

### Prepare the environment and assets

Use the environment described above, then install the small additional evaluation/download dependencies:

```bash
python -m pip install huggingface_hub psutil
```

Prepare the converted DexJoCo demonstrations and the simulator's required third-party assets separately. They are not included with the weights. Run all commands below from this repository's root directory. Download the published bundle (about 18 GiB), generate evaluation configurations, and validate that task and data paths exist:

```bash
python scripts/prepare_released_evaluation.py \
  --download \
  --release-root checkpoints/iclr27_release \
  --demo-path /path/to/DexJoCo-Datasets-LeRobot-converted \
  --gpu-pool 0,1
```

The download is pinned to weight-bundle revision `f0edb8d45f13332d9fcc7a4b94d56782a02876b2`. Omit `--download` to reuse an existing local bundle. By default this prepares all 15 Stage-2 policies; use `--model main_multitask` or `--model ablations/raw_action` to select one, and repeat `--model` for several. Single-task policies are restricted to their matching task; the multi-task policy and the three ablations cover all eleven tasks.

RGB inference additionally requires the frozen V-JEPA2.1 ViT-L16 384 vision weights. The bundle includes matching minimal V-JEPA source and a checksum-verifying download helper:

```bash
python checkpoints/iclr27_release/download_vision.py \
  --output /path/to/vjepa2_1_vitl_dist_vitG_384.pt
export ARPG_VJEPA_WEIGHTS=/path/to/vjepa2_1_vitl_dist_vitG_384.pt
# Optional: override the bundled source with a matching full V-JEPA repository.
# export ARPG_VJEPA_REPO=/path/to/vjepa2
```

The source loader resolves asset paths relative to the downloaded bundle. Do not edit normalizer or latent-statistics files; their content hashes are checked. `ARPG_RELEASE_FEATURES_ONLY=1` is reserved for inference on precomputed visual features and is not a simulator RGB evaluation setting.

### Run the current protocol

```bash
python scripts/run_parallel_episode_eval.py \
  --root runtime/released_eval \
  --config runtime/released_seed0_configs/main_multitask/eval_verified.yaml \
  --gpu-pool 0,1 --per-gpu 6 --chunk-size 5 --shared-pool
```

Repeat `--config` to share the GPU pool across policies, using the generated paths printed by the preparation script. The dispatcher divides each task's episodes among processes, including when only one task remains. It preserves global episode indices and the original reset stream, resumes completed fragments, and validates complete task/seed results before aggregating success rates. Choose concurrency for available GPU memory; six workers per GPU is an example.

Generated configurations explicitly use seed 0, 50 episodes per task, `dexjoco_official`, 30 Hz controller and policy rates, a 30-action model horizon, replan ratio 0.6, overlap blending over the full overlap, fast observations, and no RTC correction. Videos are disabled by default. The policy's own checkpoint determines its action horizon; `return_horizon=0` avoids truncating it. Results are written below `outputs/released_seed0/`, with process/fragment state below `runtime/released_eval/`.

These settings reproduce the **current released-weight evaluation protocol**. Earlier strict-scheduler/RTC configurations are retained for historical experiments; their results should be interpreted using their own protocol rather than pooled with the current action-chunk results. Preparing this source update did not rerun the full simulator benchmark.

### Check the updated runtime

```bash
python -m pytest -q tests/test_release_paths.py tests/test_dexjoco_official_execution.py \
  tests/test_official_dp_runtime.py tests/test_episode_ranges.py \
  tests/test_episode_process_pool.py tests/test_egl_device.py \
  tests/test_eval_resume_completed.py tests/test_seed0_eval_protocol.py \
  tests/test_v3_stage2_latent_flow.py
```

For standalone encoder loading and low-level RGB/feature inference examples, see the public weight bundle's README and `load_release.py`.
