#!/usr/bin/env python
# coding=utf-8
"""
Stage-2 可视化脚本（支持自动推理 + AR 视频渲染）

配置文件：configs/conversion/vis_processed_config.yaml
  包含模型路径、数据集筛选、配色方案、渲染参数等可配置项
  命令行参数优先级高于配置文件

工作流程（两种使用方式）：

方式一：直接可视化已有推理结果
  python validation/run_vis_processed.py \\
      --pred_dir outputs/infer_results \\
      --output_dir outputs/vis_results

方式二：一键推理+可视化（使用配置文件中的默认值）
  python validation/run_vis_processed.py

方式三：使用自定义配置文件
  python validation/run_vis_processed.py \\
      --vis_config configs/conversion/vis_processed_config.yaml

方式四：命令行覆盖配置文件参数
  python validation/run_vis_processed.py \\
      --dataset_filter ARCTIC H2O \\
      --num_samples 10 \\
      --render_mode pyrender

输入格式（来自 infer_stage2.py 的输出，每个样本一个子目录）：
  {pred_dir}/sample_{i:03d}_{task_id}/
    pred_denorm.npy        [T, 324] float32  反归一化预测动作
    gt_denorm.npy          [T, 324] float32  反归一化 Ground Truth
    background_frames.npy  [T, H, W, 3] uint8 真实视频帧序列（优先使用）
    background.npy         [H, W, 3] uint8   单帧（旧版兼容）
    meta.json              {task_id, norm_mse, combo_idx, ...}

数据约定（D324）：
  [0:162]   = 左手 D162
  [162:324] = 右手 D162
  关节位置（wrist-relative，物理单位：米）：左手 [99:162]，右手 [261:324]

配色方案（AR 可视化）：
  预测手 (Prediction):
    - 右手: 蓝色 (0.0, 0.5, 1.0)
    - 左手: 橙色 (1.0, 0.6, 0.2)
  Ground Truth:
    - 右手: 浅绿色 (0.3, 0.8, 0.3)
    - 左手: 黄绿色 (0.5, 0.8, 0.3)

注意：adapter.py 期望 [right(0:162) | left(162:324)]，与数据集约定相反。
      渲染前通过 swap_left_right() 交换，确保 MANO 左/右手层对应正确。
"""

import os
import sys
import json
import argparse
import re
import shutil
import csv
from pathlib import Path
from functools import lru_cache

import yaml
import cv2

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')


# ──────────────────────── 配置加载 ────────────────────────
DEFAULT_CONFIG_PATH = project_root / "configs" / "conversion" / "vis_processed_config.yaml"


def load_config(config_path: str = None) -> dict:
    """加载可视化配置文件。"""
    if config_path is None:
        config_path = DEFAULT_CONFIG_PATH
    
    config_path = Path(config_path)
    if not config_path.exists():
        print(f"⚠️  配置文件不存在: {config_path}，使用默认值")
        return _get_default_config()
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    print(f"✅ 加载配置文件: {config_path}")
    return config


def _get_default_config() -> dict:
    """返回默认配置（当配置文件不存在时使用）。"""
    return {
        'model': {
            'checkpoint': '/path/to/workspace/checkpoints/stage2/3.10/best_checkpoint.pth',
            'config': 'configs/train/stage2_vitra_config.yaml',
            'device': 'cuda',
            'use_amp': True,
        },
        'dataset': {
            'paths': [
                '/path/to/workspace/Dex/processed_data/ARCTIC',
                '/path/to/workspace/Dex/processed_data/DexYCB',
                '/path/to/workspace/Dex/processed_data/H2O',
                '/path/to/workspace/Dex/processed_data/HOI4D',
                '/path/to/workspace/Dex/processed_data/HOT3D',
                '/path/to/workspace/Dex/processed_data/TACO',
            ],
            'filter': [],
            'task_filter': [],
            'split': 'val',
            'sampling': {
                'num_samples': 5,
                'stride': 1,
                'random': False,
                'seed': 42,
                'pairing_mode': 'cross_episode',
            },
        },
        'data_convention': {
            'left_hand_dim': 162,
            'right_hand_dim': 162,
            'total_dim': 324,
            'left_joints_start': 99,
            'left_joints_end': 162,
            'right_joints_start': 261,
            'right_joints_end': 324,
            'joints_per_hand': 21,
            'joint_dim': 63,
        },
        'colors': {
            'prediction': {
                'right': [0.0, 0.5, 1.0],
                'left': [1.0, 0.6, 0.2],
            },
            'ground_truth': {
                'right': [0.3, 0.8, 0.3],
                'left': [0.5, 0.8, 0.3],
            },
            'intent': {
                'right': [1.0, 0.3, 0.3],
                'left': [1.0, 0.5, 0.3],
            },
        },
        'render': {
            'mode': 'pyrender',
            'blend_alpha': 0.8,
            'fps': 15,
            'dataset_render_overrides': {
                'TACO': {
                    'renderer': 'stored_joints',
                    'title': 'Stored Joints',
                },
            },
            'align_mano_to_stored_wrist': {
                'enabled': False,
                'datasets': ['HOI4D'],
            },
            'diagnostic_dual_view': {
                'enabled': False,
                'left_title': 'MANO Mesh',
                'right_title': 'Stored Joints',
                'intent_reference_video': {
                    'enabled': True,
                },
                'stored_joints_style': {
                    'joint_radius': 2,
                    'wrist_radius': 3,
                    'line_thickness': 2,
                    'outline_thickness': 1,
                    'finger_palette': [
                        [0, 215, 255],
                        [80, 220, 80],
                        [255, 200, 0],
                        [255, 140, 70],
                        [220, 90, 230],
                    ],
                },
            },
            'pyrender': {
                'background_color': [0.0, 0.0, 0.0],
                'render_res': None,
            },
        },
        'camera': {
            'focal_length_mode': 'fixed',
            'fixed_focal_length': 224.0,
            'fixed_focal_length_by_dataset': {
                'ARCTIC': {'fx': 765.5, 'fy': 677.2},
                'DexYCB': 287.7,
                'H2O': 198.1,
                'HOI4D': 222.7,
                'HOT3D': 97.0,
                'TACO': 285.5,
            },
            'cx': 112.0,
            'cy': 112.0,
            'principal_point_mode': 'center',
            'trans_mode': 'absolute',
            'fixed_z': 0.5,
        },
        'output': {
            'default_output_dir': 'outputs/vis_results',
            'infer_cache_dirname': 'infer_cache',
            'pred_video_suffix': '',
            'gt_video_suffix': '_GT',
        },
        'mpjpe': {
            'unit_scale': 1000.0,
            'skip_invalid_frames': True,
            'compute_mode': 'joints_direct',  # 'joints_direct' 或 'joints_mano'
        },
    }


def config_to_colors(colors_config: dict) -> dict:
    """将配置中的颜色列表转换为元组格式。"""
    result = {}
    for key, value in colors_config.items():
        if isinstance(value, dict):
            result[key] = {k: tuple(v) for k, v in value.items()}
        else:
            result[key] = tuple(value)
    return result


def recover_bimanual_valid_mask(
    action_denorm: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """从动作张量恢复/修正双手逐 DoF valid_mask。"""
    action_denorm = action_denorm.float()
    left_active = (action_denorm[:, :162].abs().amax(dim=1, keepdim=True) > eps).float()
    right_active = (action_denorm[:, 162:].abs().amax(dim=1, keepdim=True) > eps).float()
    inferred = torch.cat([
        left_active.expand(-1, 162),
        right_active.expand(-1, 162),
    ], dim=-1)

    if valid_mask is None:
        return inferred

    valid_mask = valid_mask.float()
    if valid_mask.shape != inferred.shape:
        return inferred

    corrected = valid_mask.clone()
    if torch.all(valid_mask[:, :162] > 0.5):
        corrected[:, :162] = inferred[:, :162]
    else:
        corrected[:, :162] = corrected[:, :162] * inferred[:, :162]

    if torch.all(valid_mask[:, 162:] > 0.5):
        corrected[:, 162:] = inferred[:, 162:]
    else:
        corrected[:, 162:] = corrected[:, 162:] * inferred[:, 162:]

    return corrected


def _should_enable_mano_wrist_alignment(config: dict, dataset_name: str | None) -> bool:
    """根据配置判断当前数据集是否需要将重建 MANO mesh 对齐到存储 wrist。"""
    render_cfg = config.get('render', {}) if config else {}
    align_cfg = render_cfg.get('align_mano_to_stored_wrist', {}) or {}
    if not bool(align_cfg.get('enabled', False)):
        return False

    datasets = align_cfg.get('datasets')
    if not datasets:
        return True
    if dataset_name is None:
        return False
    return dataset_name in set(datasets)


def _get_dataset_render_override(config: dict, dataset_name: str | None) -> dict:
    """读取按数据集配置的渲染覆写。"""
    if not config or not dataset_name:
        return {}
    render_cfg = config.get('render', {}) or {}
    overrides = render_cfg.get('dataset_render_overrides', {}) or {}
    override = overrides.get(dataset_name, {}) or {}
    return override if isinstance(override, dict) else {}


def _coerce_mano_beta_tensors(beta_value) -> dict[str, torch.Tensor] | None:
    """将 metadata 中的 mano_beta 标准化为 {'left': Tensor[10], 'right': Tensor[10]}。"""
    if not isinstance(beta_value, dict):
        return None

    result: dict[str, torch.Tensor] = {}
    for side in ("left", "right"):
        side_value = beta_value.get(side)
        if side_value is None:
            continue
        beta = np.asarray(side_value, dtype=np.float32).reshape(-1)
        if beta.size != 10:
            continue
        result[side] = torch.from_numpy(beta.copy())

    return result or None


@lru_cache(maxsize=512)
def _load_episode_metadata_map(dataset_path: str) -> dict[int, dict]:
    """从 task 级 processed_data 读取 episodes.jsonl，按 episode_index 建立索引。"""
    episodes_file = Path(dataset_path) / "meta" / "episodes.jsonl"
    if not episodes_file.exists():
        return {}

    metadata_by_index: dict[int, dict] = {}
    with open(episodes_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            episode_index = record.get("episode_index")
            if episode_index is None:
                continue
            metadata_by_index[int(episode_index)] = record
    return metadata_by_index


def _infer_cache_has_stale_hoi4d_grouping(pred_dir: Path) -> bool:
    """检测现有 infer cache 是否仍指向 HOI4D 旧版 task_Cx_Ty 粗粒度任务。"""
    sample_dirs = sorted(pred_dir.rglob("sample_*"))
    coarse_pattern = re.compile(r"^HOI4D/task_C\d+_T\d+$")

    for sample_dir in sample_dirs:
        meta_file = sample_dir / "meta.json"
        if not meta_file.exists():
            continue
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue

        task_id = str(meta.get("task_id", ""))
        dataset_path = meta.get("dataset_path")
        if not coarse_pattern.match(task_id) or not dataset_path:
            continue

        task_path = Path(dataset_path)
        hoi4d_root = task_path.parent
        prefix = task_path.name
        fine_grained_exists = any(hoi4d_root.glob(f"{prefix}_N*"))
        if fine_grained_exists:
            return True

    return False


def _resolve_render_beta(meta: dict) -> dict[str, torch.Tensor] | None:
    """优先从 sample meta.json，其次从 processed_data/meta/episodes.jsonl 解析真实 beta。"""
    if not isinstance(meta, dict):
        return None

    candidate_dicts = [meta]
    if isinstance(meta.get("episode_metadata"), dict):
        candidate_dicts.insert(0, meta["episode_metadata"])

    for candidate in candidate_dicts:
        beta = _coerce_mano_beta_tensors(candidate.get("mano_beta"))
        if beta:
            return beta

    dataset_path = meta.get("dataset_path")
    episode_index = meta.get("video_ep_idx")
    if dataset_path and episode_index is not None:
        episode_meta = _load_episode_metadata_map(str(dataset_path)).get(int(episode_index))
        if episode_meta:
            nested_meta = episode_meta.get("episode_metadata")
            for candidate in (nested_meta, episode_meta):
                if not isinstance(candidate, dict):
                    continue
                beta = _coerce_mano_beta_tensors(candidate.get("mano_beta"))
                if beta:
                    return beta

    return None


def _coerce_render_intrinsics(value) -> dict[str, float] | None:
    """将 metadata 中的 render_intrinsics 标准化为 {fx, fy, cx, cy, width, height}。"""
    if not isinstance(value, dict):
        return None

    required = ("fx", "fy", "cx", "cy")
    if not all(k in value for k in required):
        return None

    try:
        fx = float(value["fx"])
        fy = float(value["fy"])
        cx = float(value["cx"])
        cy = float(value["cy"])
        width = int(value.get("width", 224))
        height = int(value.get("height", 224))
    except (TypeError, ValueError):
        return None

    if width <= 0 or height <= 0:
        return None

    return {
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "width": width,
        "height": height,
    }


def _resolve_render_intrinsics(meta: dict) -> dict[str, float] | None:
    """优先从 sample meta，其次从 processed_data/meta/episodes.jsonl 解析真实渲染内参。"""
    if not isinstance(meta, dict):
        return None

    candidate_dicts = [meta]
    if isinstance(meta.get("episode_metadata"), dict):
        candidate_dicts.insert(0, meta["episode_metadata"])

    for candidate in candidate_dicts:
        intrinsics = _coerce_render_intrinsics(candidate.get("render_intrinsics"))
        if intrinsics:
            return intrinsics

    dataset_path = meta.get("dataset_path")
    episode_index = meta.get("video_ep_idx")
    if dataset_path and episode_index is not None:
        episode_meta = _load_episode_metadata_map(str(dataset_path)).get(int(episode_index))
        if episode_meta:
            nested_meta = episode_meta.get("episode_metadata")
            for candidate in (nested_meta, episode_meta):
                if not isinstance(candidate, dict):
                    continue
                intrinsics = _coerce_render_intrinsics(candidate.get("render_intrinsics"))
                if intrinsics:
                    return intrinsics

    return None


def _resolve_action_video_start_idx(meta: dict) -> int | None:
    """解析动作序列对应的视频起始帧。

    当前 Stage-2 `action_gt/pred_denorm` 表示从 `actor_start_idx + 1` 开始的未来动作。
    旧版 infer 输出没有保存 action_start_idx，这里做向后兼容。
    """
    if not isinstance(meta, dict):
        return None

    if meta.get("action_start_idx") is not None:
        return int(meta["action_start_idx"])
    if meta.get("actor_start_idx") is not None:
        return int(meta["actor_start_idx"]) + 1
    return None


def _align_hands_data_to_stored_wrist(
    hands_data: dict,
    action_for_adapter: torch.Tensor,
    eps: float = 1e-6,
) -> dict:
    """将重建 MANO mesh 平移到 D324 中存储的 absolute wrist position 上。"""
    if action_for_adapter.dim() != 2 or action_for_adapter.shape[-1] != 324:
        return hands_data

    side_offsets = {
        'right': 0,
        'left': 162,
    }

    for side, offset in side_offsets.items():
        if side not in hands_data:
            continue

        target_wrist = action_for_adapter[:, offset + 96 : offset + 99]
        if target_wrist.numel() == 0 or target_wrist.abs().amax() < eps:
            continue

        current_wrist = hands_data[side]['joints'][:, 0, :]
        n_frames = min(target_wrist.shape[0], current_wrist.shape[0])
        if n_frames == 0:
            continue

        delta = target_wrist[:n_frames].to(current_wrist.device, dtype=current_wrist.dtype) - current_wrist[:n_frames]
        hands_data[side]['verts'][:n_frames] = hands_data[side]['verts'][:n_frames] + delta.unsqueeze(1)
        hands_data[side]['joints'][:n_frames] = hands_data[side]['joints'][:n_frames] + delta.unsqueeze(1)

    return hands_data


# ──────────────────────── MPJPE ────────────────────────
def compute_mpjpe_physical(pred_denorm: torch.Tensor, gt_denorm: torch.Tensor,
                            valid_mask: torch.Tensor = None,
                            config: dict = None) -> dict:
    """
    在 wrist-relative 物理坐标系中计算 MPJPE（毫米）。

    D324 约定：[0:162]=左手，[162:324]=右手
    关节位置（denorm 后）已约定为 wrist-relative：左手 [99:162]，右手 [261:324]
    单位：米 → ×1000 = 毫米。

    valid_mask（可选）：[T, 324]，用于跳过无效手的帧。
    config: 配置字典，包含 data_convention 和 mpjpe 参数
    """
    # 从配置获取参数
    if config is None:
        config = _get_default_config()
    
    data_conv = config.get('data_convention', {})
    mpjpe_cfg = config.get('mpjpe', {})
    
    left_joints_start = data_conv.get('left_joints_start', 99)
    left_joints_end = data_conv.get('left_joints_end', 162)
    right_joints_start = data_conv.get('right_joints_start', 261)
    right_joints_end = data_conv.get('right_joints_end', 324)
    joint_dim = data_conv.get('joint_dim', 63)
    joints_per_hand = data_conv.get('joints_per_hand', 21)
    unit_scale = mpjpe_cfg.get('unit_scale', 1000.0)
    
    T = min(len(pred_denorm), len(gt_denorm))
    pred_np = pred_denorm[:T].numpy()
    gt_np   = gt_denorm[:T].numpy()

    results = {}
    for name, start, end in [("left", left_joints_start, left_joints_end), 
                              ("right", right_joints_start, right_joints_end)]:
        pred_j = pred_np[:, start:end].reshape(T, joints_per_hand, 3)
        gt_j   = gt_np[:,  start:end].reshape(T, joints_per_hand, 3)

        if valid_mask is not None:
            vm = valid_mask[:T, start:end].numpy()
            frame_valid = vm.sum(axis=1) > 0
            if frame_valid.sum() == 0:
                results[name] = float('nan')
                results[f"{name}_n_frames"] = 0
                continue
            pred_j = pred_j[frame_valid]
            gt_j   = gt_j[frame_valid]
            n_valid = int(frame_valid.sum())
        else:
            n_valid = T

        mpjpe_m = float(np.mean(np.sqrt(np.sum((pred_j - gt_j) ** 2, axis=-1))))
        results[name] = mpjpe_m * unit_scale   # 转换为目标单位
        results[f"{name}_n_frames"] = n_valid

    return results


def compute_mpjpe_from_mano(pred_denorm: torch.Tensor, gt_denorm: torch.Tensor,
                             valid_mask: torch.Tensor = None,
                             config: dict = None,
                             trans_mode: str = None,
                             ref_action_denorm: torch.Tensor = None,
                             default_beta: dict[str, torch.Tensor] | None = None) -> dict:
    """
    使用 MANO 计算的关节位置来统计 MPJPE（毫米）。
    
    与可视化渲染使用相同的数据流：
    - 从 D324 提取关节角度 [0:90]、手腕旋转 [90:96]、absolute wrist [96:99]
    - 通过 MANO 前向计算关节位置
    - 计算 wrist-relative 关节位置的 MPJPE
    
    若提供 trans_mode 与 ref_action_denorm，则对 pred 应用与渲染相同的平移替换，
    使 MPJPE 与视频中看到的 Pred 一致（避免 trans_mode=use_gt_trans 时视觉与数值脱节）。
    
    Args:
        pred_denorm: [T, 324] 预测动作（反归一化后）
        gt_denorm: [T, 324] GT 动作（反归一化后）
        valid_mask: [T, 324] 有效性掩码（可选）
        config: 配置字典
        trans_mode: 与 render_video 相同的平移模式（如 "use_gt_trans"）
        ref_action_denorm: trans_mode 的参考动作（通常为 gt_denorm）
        
    Returns:
        dict: {'left': mpjpe_mm, 'right': mpjpe_mm, ...}
    """
    from validation.adapter import prepare_hands_data_for_render
    from validation.mano_vis import mano_forward
    
    if config is None:
        config = _get_default_config()
    
    mpjpe_cfg = config.get('mpjpe', {})
    unit_scale = mpjpe_cfg.get('unit_scale', 1000.0)
    camera_cfg = config.get('camera', {})
    fixed_z = camera_cfg.get('fixed_z', 0.5)
    
    T = min(len(pred_denorm), len(gt_denorm))
    pred_work = pred_denorm[:T].clone()
    gt_work = gt_denorm[:T]
    
    # 与渲染一致：对 pred 应用 trans_mode（使 MPJPE 反映视频中实际显示的误差）
    if trans_mode is None:
        trans_mode = camera_cfg.get('trans_mode', 'absolute')
    if trans_mode and ref_action_denorm is not None:
        pred_work = apply_trans_mode(pred_work, trans_mode, ref_action_denorm[:T], fixed_z)
    
    # 准备用于 MANO 的参数（需要交换左右手顺序以匹配 adapter）
    pred_for_adapter = swap_left_right(pred_work, config)
    gt_for_adapter = swap_left_right(gt_work, config)
    
    # 获取 MANO 参数
    pred_params = prepare_hands_data_for_render(pred_for_adapter.unsqueeze(0), 
                                                 sides=['right', 'left'],
                                                 default_beta=default_beta)
    gt_params = prepare_hands_data_for_render(gt_for_adapter.unsqueeze(0),
                                               sides=['right', 'left'],
                                               default_beta=default_beta)
    
    # MANO 前向计算
    pred_hands = mano_forward(**pred_params, sides=['right', 'left'])
    gt_hands = mano_forward(**gt_params, sides=['right', 'left'])
    results = {}
    for side in ['right', 'left']:
        if side not in pred_hands or side not in gt_hands:
            results[side] = float('nan')
            results[f"{side}_n_frames"] = 0
            continue
            
        # 获取关节位置
        pred_joints = pred_hands[side]['joints']  # 可能是 [T, 21, 3] 或 [T*21, 3]
        gt_joints = gt_hands[side]['joints']
        
        # 确保维度正确 [T, 21, 3]
        if pred_joints.dim() == 2:
            # 如果是 [T*21, 3]，需要 reshape
            T = T
            pred_joints = pred_joints.reshape(T, 21, 3)
            gt_joints = gt_joints.reshape(T, 21, 3)
        elif pred_joints.dim() == 3 and pred_joints.shape[0] == 1:
            # 如果是 [1, T, 21, 3]，去掉 batch 维度
            pred_joints = pred_joints[0]
            gt_joints = gt_joints[0]

        if valid_mask is not None:
            if side == 'left':
                frame_valid = valid_mask[:T, :162].sum(dim=1) > 0
            else:
                frame_valid = valid_mask[:T, 162:].sum(dim=1) > 0
            if frame_valid.sum().item() == 0:
                results[side] = float('nan')
                results[f"{side}_global"] = float('nan')
                results[f"{side}_n_frames"] = 0
                continue
            pred_joints = pred_joints[frame_valid]
            gt_joints = gt_joints[frame_valid]
            n_valid = int(frame_valid.sum().item())
        else:
            n_valid = int(pred_joints.shape[0])
        
        # 转换为 wrist-relative（减去 wrist 位置）
        pred_joints_rel = pred_joints - pred_joints[:, 0:1, :]
        gt_joints_rel = gt_joints - gt_joints[:, 0:1, :]
        
        # 计算 MPJPE
        mpjpe_m = float(torch.mean(torch.sqrt(torch.sum(
            (pred_joints_rel - gt_joints_rel) ** 2, dim=-1))))
        results[side] = mpjpe_m * unit_scale
        results[f"{side}_n_frames"] = n_valid
        
        # 同时计算全局位置的误差（用于诊断）
        mpjpe_global_m = float(torch.mean(torch.sqrt(torch.sum(
            (pred_joints - gt_joints) ** 2, dim=-1))))
        results[f"{side}_global"] = mpjpe_global_m * unit_scale
    
    return results


# ──────────────────────── 评价指标 ────────────────────────
def _metric_hand_specs(config: dict = None) -> dict:
    """返回 D324 中左右手的关键字段索引。数据约定为 [left|right]。"""
    if config is None:
        config = _get_default_config()

    data_conv = config.get('data_convention', {}) or {}
    left_dim = int(data_conv.get('left_hand_dim', 162))
    joints_per_hand = int(data_conv.get('joints_per_hand', 21))

    return {
        "left": {
            "offset": 0,
            "hand_start": 0,
            "hand_end": left_dim,
            "wrist_start": 96,
            "global_rot_start": 90,
            "finger_rot_start": 0,
            "joints_start": int(data_conv.get('left_joints_start', 99)),
            "joints_end": int(data_conv.get('left_joints_end', 162)),
            "joints_per_hand": joints_per_hand,
        },
        "right": {
            "offset": left_dim,
            "hand_start": left_dim,
            "hand_end": left_dim * 2,
            "wrist_start": left_dim + 96,
            "global_rot_start": left_dim + 90,
            "finger_rot_start": left_dim,
            "joints_start": int(data_conv.get('right_joints_start', left_dim + 99)),
            "joints_end": int(data_conv.get('right_joints_end', left_dim + 162)),
            "joints_per_hand": joints_per_hand,
        },
    }


def _to_numpy_2d(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().float().numpy()


def _finite_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float('nan')
    return float(values.mean())


def _weighted_mean(items: list[tuple[float, int]]) -> float:
    total_weight = sum(weight for value, weight in items if weight > 0 and np.isfinite(value))
    if total_weight <= 0:
        return float('nan')
    return float(sum(value * weight for value, weight in items if weight > 0 and np.isfinite(value)) / total_weight)


def _hand_frame_valid(valid_mask_np: np.ndarray | None, spec: dict, T: int) -> np.ndarray:
    if valid_mask_np is None:
        return np.ones(T, dtype=bool)
    hand_mask = valid_mask_np[:T, spec["hand_start"]:spec["hand_end"]]
    return hand_mask.sum(axis=1) > 0


def _absolute_joints_and_wrist(action_np: np.ndarray, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    T = action_np.shape[0]
    n_joints = spec["joints_per_hand"]
    wrist = action_np[:, spec["wrist_start"]:spec["wrist_start"] + 3]
    local_joints = action_np[:, spec["joints_start"]:spec["joints_end"]].reshape(T, n_joints, 3)
    abs_joints = local_joints + wrist[:, None, :]
    return abs_joints, wrist


def _procrustes_align_points(
    pred_points: np.ndarray,
    gt_points: np.ndarray,
    *,
    with_scale: bool = True,
    eps: float = 1e-8,
) -> np.ndarray:
    """将 pred_points 通过相似变换对齐到 gt_points，返回对齐后的点。"""
    pred_points = np.asarray(pred_points, dtype=np.float64)
    gt_points = np.asarray(gt_points, dtype=np.float64)
    pred_mean = pred_points.mean(axis=0, keepdims=True)
    gt_mean = gt_points.mean(axis=0, keepdims=True)
    pred_centered = pred_points - pred_mean
    gt_centered = gt_points - gt_mean

    pred_var = float(np.sum(pred_centered ** 2))
    if pred_var < eps or float(np.sum(gt_centered ** 2)) < eps:
        return pred_points - pred_mean + gt_mean

    cov = pred_centered.T @ gt_centered
    try:
        U, singular_values, Vt = np.linalg.svd(cov)
    except np.linalg.LinAlgError:
        return pred_points - pred_mean + gt_mean

    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        singular_values[-1] *= -1
        R = U @ Vt

    scale = float(np.sum(singular_values) / pred_var) if with_scale else 1.0
    return scale * pred_centered @ R + gt_mean


def _pa_mpjpe_mm(pred_joints: np.ndarray, gt_joints: np.ndarray, unit_scale: float) -> float:
    frame_errors = []
    for pred_frame, gt_frame in zip(pred_joints, gt_joints):
        pred_aligned = _procrustes_align_points(pred_frame, gt_frame, with_scale=True)
        frame_errors.append(np.linalg.norm(pred_aligned - gt_frame, axis=-1))
    if not frame_errors:
        return float('nan')
    return _finite_mean(np.concatenate(frame_errors, axis=0)) * unit_scale


def _dtw_distance_mm(pred_traj: np.ndarray, gt_traj: np.ndarray, unit_scale: float) -> tuple[float, int]:
    """返回按 warping path 长度归一化的 wrist 轨迹 DTW 距离。"""
    pred_traj = np.asarray(pred_traj, dtype=np.float64)
    gt_traj = np.asarray(gt_traj, dtype=np.float64)
    n, m = len(pred_traj), len(gt_traj)
    if n == 0 or m == 0:
        return float('nan'), 0

    prev_cost = np.full(m + 1, np.inf, dtype=np.float64)
    prev_len = np.zeros(m + 1, dtype=np.int32)
    prev_cost[0] = 0.0

    for i in range(1, n + 1):
        curr_cost = np.full(m + 1, np.inf, dtype=np.float64)
        curr_len = np.zeros(m + 1, dtype=np.int32)
        for j in range(1, m + 1):
            step_cost = float(np.linalg.norm(pred_traj[i - 1] - gt_traj[j - 1]))
            candidates = (
                (prev_cost[j], prev_len[j]),
                (curr_cost[j - 1], curr_len[j - 1]),
                (prev_cost[j - 1], prev_len[j - 1]),
            )
            best_cost, best_len = min(candidates, key=lambda item: item[0])
            curr_cost[j] = step_cost + best_cost
            curr_len[j] = best_len + 1
        prev_cost, prev_len = curr_cost, curr_len

    path_len = int(prev_len[m])
    if path_len <= 0 or not np.isfinite(prev_cost[m]):
        return float('nan'), 0
    return float(prev_cost[m] / path_len * unit_scale), path_len


def _rotation_angle_errors_deg(pred_rot6d: np.ndarray, gt_rot6d: np.ndarray) -> np.ndarray:
    from validation.mano_utils import rot6d_to_rotmat

    if pred_rot6d.size == 0 or gt_rot6d.size == 0:
        return np.asarray([], dtype=np.float64)

    pred_tensor = torch.from_numpy(np.asarray(pred_rot6d, dtype=np.float32).reshape(-1, 6))
    gt_tensor = torch.from_numpy(np.asarray(gt_rot6d, dtype=np.float32).reshape(-1, 6))
    with torch.no_grad():
        pred_R = rot6d_to_rotmat(pred_tensor)
        gt_R = rot6d_to_rotmat(gt_tensor)
        rel_R = pred_R.transpose(1, 2) @ gt_R
        trace = rel_R[:, 0, 0] + rel_R[:, 1, 1] + rel_R[:, 2, 2]
        cos_angle = torch.clamp((trace - 1.0) * 0.5, -1.0, 1.0)
        angle = torch.rad2deg(torch.acos(cos_angle))
    return angle.detach().cpu().numpy().astype(np.float64)


def _combine_side_metrics(side_metrics: dict[str, dict]) -> dict:
    combined = {"n_frames": 0}
    metric_weights = {
        "mpjpe_mm": "mpjpe_count",
        "mwte_mm": "trajectory_count",
        "pa_mpjpe_mm": "mpjpe_count",
        "ade_mm": "trajectory_count",
        "dtw_mm": "dtw_count",
        "rot_deg": "rotation_count",
        "joint_rot_deg": "joint_rotation_count",
    }

    for metric_name, count_name in metric_weights.items():
        items = []
        total_count = 0
        for side in ("left", "right"):
            metrics = side_metrics.get(side, {})
            value = metrics.get(metric_name, float('nan'))
            count = int(metrics.get(count_name, 0) or 0)
            items.append((value, count))
            total_count += count
        combined[metric_name] = _weighted_mean(items)
        combined[count_name] = total_count

    combined["n_frames"] = int(sum(side_metrics.get(side, {}).get("n_frames", 0) for side in ("left", "right")))
    return combined


def compute_stage2_metrics(
    pred_denorm: torch.Tensor,
    gt_denorm: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    config: dict | None = None,
) -> dict:
    """计算 MPJPE/MWTE/PA-MPJPE/ADE/DTW/Rot/Joint-Rot。"""
    if config is None:
        config = _get_default_config()

    unit_scale = float((config.get('mpjpe', {}) or {}).get('unit_scale', 1000.0))
    T = min(len(pred_denorm), len(gt_denorm))
    pred_np = _to_numpy_2d(pred_denorm[:T])
    gt_np = _to_numpy_2d(gt_denorm[:T])
    valid_np = _to_numpy_2d(valid_mask[:T]) if valid_mask is not None else None
    specs = _metric_hand_specs(config)

    results: dict[str, dict] = {}
    for side, spec in specs.items():
        frame_valid = _hand_frame_valid(valid_np, spec, T)
        n_valid = int(frame_valid.sum())
        side_result = {
            "n_frames": n_valid,
            "mpjpe_mm": float('nan'),
            "mwte_mm": float('nan'),
            "pa_mpjpe_mm": float('nan'),
            "ade_mm": float('nan'),
            "dtw_mm": float('nan'),
            "rot_deg": float('nan'),
            "joint_rot_deg": float('nan'),
            "mpjpe_count": 0,
            "trajectory_count": 0,
            "dtw_count": 0,
            "rotation_count": 0,
            "joint_rotation_count": 0,
        }

        if n_valid == 0:
            results[side] = side_result
            continue

        pred_abs_joints, pred_wrist = _absolute_joints_and_wrist(pred_np, spec)
        gt_abs_joints, gt_wrist = _absolute_joints_and_wrist(gt_np, spec)
        pred_abs_joints = pred_abs_joints[frame_valid]
        gt_abs_joints = gt_abs_joints[frame_valid]
        pred_wrist = pred_wrist[frame_valid]
        gt_wrist = gt_wrist[frame_valid]

        joint_errors = np.linalg.norm(pred_abs_joints - gt_abs_joints, axis=-1)
        wrist_errors = np.linalg.norm(pred_wrist - gt_wrist, axis=-1)
        n_joints = int(pred_abs_joints.shape[1])

        side_result["mpjpe_mm"] = _finite_mean(joint_errors) * unit_scale
        side_result["mwte_mm"] = _finite_mean(wrist_errors) * unit_scale
        side_result["pa_mpjpe_mm"] = _pa_mpjpe_mm(pred_abs_joints, gt_abs_joints, unit_scale)
        side_result["ade_mm"] = side_result["mwte_mm"]
        side_result["mpjpe_count"] = n_valid * n_joints
        side_result["trajectory_count"] = n_valid

        dtw_value, dtw_count = _dtw_distance_mm(pred_wrist, gt_wrist, unit_scale)
        side_result["dtw_mm"] = dtw_value
        side_result["dtw_count"] = dtw_count

        pred_wrist_rot = pred_np[frame_valid, spec["global_rot_start"]:spec["global_rot_start"] + 6]
        gt_wrist_rot = gt_np[frame_valid, spec["global_rot_start"]:spec["global_rot_start"] + 6]
        side_result["rot_deg"] = _finite_mean(_rotation_angle_errors_deg(pred_wrist_rot, gt_wrist_rot))
        side_result["rotation_count"] = n_valid

        pred_joint_rot = pred_np[frame_valid, spec["finger_rot_start"]:spec["finger_rot_start"] + 90].reshape(-1, 6)
        gt_joint_rot = gt_np[frame_valid, spec["finger_rot_start"]:spec["finger_rot_start"] + 90].reshape(-1, 6)
        side_result["joint_rot_deg"] = _finite_mean(_rotation_angle_errors_deg(pred_joint_rot, gt_joint_rot))
        side_result["joint_rotation_count"] = n_valid * 15
        results[side] = side_result

    results["both"] = _combine_side_metrics(results)
    return results


def _format_metric_value(value: float, unit: str) -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{value:.2f} {unit}"


def _print_sample_metrics(metrics: dict) -> None:
    labels = (("left", "左手"), ("right", "右手"), ("both", "双手"))
    for side, label in labels:
        side_metrics = metrics.get(side, {})
        print(
            f"  {label} 指标: "
            f"MPJPE={_format_metric_value(side_metrics.get('mpjpe_mm'), 'mm')}  "
            f"MWTE={_format_metric_value(side_metrics.get('mwte_mm'), 'mm')}  "
            f"PA-MPJPE={_format_metric_value(side_metrics.get('pa_mpjpe_mm'), 'mm')}  "
            f"ADE={_format_metric_value(side_metrics.get('ade_mm'), 'mm')}  "
            f"DTW={_format_metric_value(side_metrics.get('dtw_mm'), 'mm')}  "
            f"Rot={_format_metric_value(side_metrics.get('rot_deg'), 'deg')}  "
            f"Joint-Rot={_format_metric_value(side_metrics.get('joint_rot_deg'), 'deg')}  "
            f"有效帧={side_metrics.get('n_frames', 0)}"
        )


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    return value


def _metric_to_csv_value(value) -> str:
    if isinstance(value, (np.floating, float)):
        return f"{float(value):.6f}" if np.isfinite(float(value)) else ""
    if value is None:
        return ""
    return str(value)


def summarize_stage2_metrics(sample_records: list[dict]) -> dict:
    metric_weights = {
        "mpjpe_mm": "mpjpe_count",
        "mwte_mm": "trajectory_count",
        "pa_mpjpe_mm": "mpjpe_count",
        "ade_mm": "trajectory_count",
        "dtw_mm": "dtw_count",
        "rot_deg": "rotation_count",
        "joint_rot_deg": "joint_rotation_count",
    }
    summary = {"n_samples": len(sample_records)}

    for side in ("left", "right", "both"):
        side_summary = {}
        side_values = [record["metrics"].get(side, {}) for record in sample_records]
        side_summary["n_valid_entries"] = int(sum(1 for item in side_values if int(item.get("n_frames", 0) or 0) > 0))
        side_summary["n_frames"] = int(sum(int(item.get("n_frames", 0) or 0) for item in side_values))
        for metric_name, count_name in metric_weights.items():
            items = [
                (float(item.get(metric_name, float('nan'))), int(item.get(count_name, 0) or 0))
                for item in side_values
            ]
            side_summary[metric_name] = _weighted_mean(items)
            side_summary[count_name] = int(sum(weight for _, weight in items))
        summary[side] = side_summary
    return summary


def write_single_metric_record(record: dict, metrics_dir: Path) -> None:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    sample_path = metrics_dir / f"{record['sample_name']}.json"
    with open(sample_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(record), f, ensure_ascii=False, indent=2, allow_nan=False)


def write_metrics_outputs(sample_records: list[dict], summary: dict, metrics_dir: Path, output_dir: Path) -> None:
    for record in sample_records:
        write_single_metric_record(record, metrics_dir)

    summary_path = output_dir / "metrics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(summary), f, ensure_ascii=False, indent=2, allow_nan=False)

    metric_names = ["mpjpe_mm", "mwte_mm", "pa_mpjpe_mm", "ade_mm", "dtw_mm", "rot_deg", "joint_rot_deg", "n_frames"]
    sides = ["left", "right", "both"]
    fieldnames = ["sample_name", "task_id", "dataset", "norm_mse"]
    for side in sides:
        fieldnames.extend([f"{side}_{name}" for name in metric_names])

    csv_path = output_dir / "metrics_per_sample.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in sample_records:
            row = {
                "sample_name": record.get("sample_name", ""),
                "task_id": record.get("task_id", ""),
                "dataset": record.get("dataset", ""),
                "norm_mse": _metric_to_csv_value(record.get("norm_mse")),
            }
            for side in sides:
                side_metrics = record["metrics"].get(side, {})
                for name in metric_names:
                    row[f"{side}_{name}"] = _metric_to_csv_value(side_metrics.get(name))
            writer.writerow(row)


# ──────────────────────── 渲染 ────────────────────────
def swap_left_right(action: torch.Tensor, config: dict = None) -> torch.Tensor:
    """
    将 [left(0:162) | right(162:324)] 交换为 [right(0:162) | left(162:324)]
    以匹配 adapter.py 的约定（adapter 将 [0:162] 视为 right）。
    
    config: 配置字典，包含 data_convention 参数
    """
    if config is None:
        config = _get_default_config()
    
    data_conv = config.get('data_convention', {})
    left_hand_dim = data_conv.get('left_hand_dim', 162)
    
    return torch.cat([action[:, left_hand_dim:], action[:, :left_hand_dim]], dim=-1)


def apply_trans_mode(action: torch.Tensor, trans_mode: str,
                     ref_action: torch.Tensor = None,
                     fixed_z: float = 0.5) -> torch.Tensor:
    """
    对 D324 中的 wrist position 维度（左手 96:99，右手 258:261）做替换，
    用于补偿 GT/Pred 之间绝对深度差异过大导致的手部大小悬殊问题。

    trans_mode:
      - "absolute"   : 不做任何替换（默认）
      - "use_gt_trans": 用 ref_action（GT）的 wrist position 替换当前 wrist position
      - "fixed_z"    : 将 wrist position 的 Z 分量替换为 fixed_z，X/Y 保留原始值
    """
    if trans_mode == "absolute" or trans_mode is None:
        return action

    action = action.clone()
    if trans_mode == "use_gt_trans":
        if ref_action is None:
            return action
        T = min(len(action), len(ref_action))
        action[:T, 96:99]   = ref_action[:T, 96:99]
        action[:T, 258:261] = ref_action[:T, 258:261]
    elif trans_mode == "fixed_z":
        action[:, 98]  = fixed_z
        action[:, 260] = fixed_z
    return action


def _dataset_name_from_task_id(task_id: str) -> str:
    """从 task_id 提取数据集名。格式为 "数据集名/任务ID"。"""
    if "/" in task_id:
        return task_id.split("/", 1)[0]
    return ""


def _select_intent_reference_record(
    records_by_actor_ep: dict[int, list[dict]],
    current_meta: dict,
) -> dict | None:
    """根据当前样本的 intent_ep_idx，选出最合适的参考样本视频。

    已弃用：保留仅为向后兼容。新逻辑见 _render_intent_reference_video。
    """
    intent_ep_idx = current_meta.get("intent_ep_idx")
    if intent_ep_idx is None:
        return None

    candidates = records_by_actor_ep.get(int(intent_ep_idx), [])
    if not candidates:
        return None

    def _rank(record: dict):
        meta = record["meta"]
        return (
            0 if bool(meta.get("same_episode_pair", False)) else 1,
            int(meta.get("actor_start_idx", 0)),
            record["sample_dir"].name,
        )

    return min(candidates, key=_rank)


def _render_intent_reference_video(
    sample_dir: Path,
    pred_render_path: Path,
    final_pred_path: Path,
    *,
    config: dict,
    render_mode: str | None,
    colors: dict,
    intent_ref_top_title: str | None,
    intent_ref_bottom_title: str | None,
    default_beta: dict | None,
    meta: dict,
    ds_name: str | None,
) -> Path | None:
    """渲染意图 episode 的 GT 参考视频，并拼接到预测视频上方。

    优先使用推理时保存的意图 episode 数据文件（intent_gt_denorm.npy 等），
    若不存在则回退尝试从原始数据集加载。

    Returns:
        拼接后的最终视频路径，或 None（无法渲染意图参考时）。
    """
    # ── 1. 加载意图 episode GT 数据 ──
    intent_gt_path = sample_dir / "intent_gt_denorm.npy"
    intent_bg_path = sample_dir / "intent_background_frames.npy"
    intent_vm_path = sample_dir / "intent_valid_mask_full.npy"

    if not intent_gt_path.exists() or not intent_bg_path.exists():
        # 旧版推理结果中没有意图数据，尝试从原始数据集加载
        intent_data = _load_intent_episode_from_dataset(sample_dir, meta)
        if intent_data is None:
            return None
        intent_gt_denorm = intent_data.get("gt_denorm")
        intent_bg_frames = intent_data.get("background_frames")
        intent_valid_mask = intent_data.get("valid_mask")
    else:
        intent_gt_denorm = torch.from_numpy(np.load(intent_gt_path))
        intent_bg_frames = np.load(intent_bg_path)
        intent_valid_mask = None
        if intent_vm_path.exists():
            intent_valid_mask = torch.from_numpy(np.load(intent_vm_path))

    if intent_gt_denorm is None or intent_bg_frames is None:
        return None

    # 对齐长度
    min_len = min(len(intent_gt_denorm), len(intent_bg_frames))
    intent_gt_denorm = intent_gt_denorm[:min_len]
    intent_bg_frames = intent_bg_frames[:min_len]
    if intent_valid_mask is not None:
        intent_valid_mask = intent_valid_mask[:min_len]
    else:
        intent_valid_mask = torch.ones(min_len, 324)

    # 恢复 bimanual valid mask
    intent_valid_mask = recover_bimanual_valid_mask(
        intent_gt_denorm[:min_len], intent_valid_mask[:min_len]
    )

    # 意图 episode 的 beta（优先从 meta 获取）
    intent_beta = None
    if "intent_mano_beta" in meta:
        intent_beta = _coerce_mano_beta(meta["intent_mano_beta"])
    if intent_beta is None:
        intent_beta = default_beta

    # ── 2. 将意图 episode 原始视频帧直接写出（不渲染手部叠加）──
    intent_ref_dir = sample_dir / "_intent_ref"
    intent_ref_dir.mkdir(parents=True, exist_ok=True)
    intent_ref_path = intent_ref_dir / "intent_raw.mp4"
    try:
        fps = (config.get('render', {}) or {}).get('fps', 15)
        h, w = intent_bg_frames.shape[1:3]
        writer = cv2.VideoWriter(
            str(intent_ref_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps, (w, h),
        )
        if not writer.isOpened():
            raise RuntimeError(f"无法创建意图参考视频: {intent_ref_path}")
        try:
            for frame in intent_bg_frames:
                writer.write(frame)
        finally:
            writer.release()
    except Exception as e:
        print(f"  ⚠️ 意图参考视频写出失败: {e}")
        return None

    # ── 3. 拼接意图参考（上）+ 预测输出（下） ──
    try:
        _stack_reference_video_on_top(
            top_video_path=intent_ref_path,
            bottom_video_path=pred_render_path,
            output_path=final_pred_path,
            top_label=intent_ref_top_title,
            bottom_label=intent_ref_bottom_title,
        )
    except Exception as e:
        print(f"  ⚠️ 意图参考拼接失败: {e}")
        return None

    return final_pred_path


def _load_intent_episode_from_dataset(
    sample_dir: Path, meta: dict,
) -> dict | None:
    """回退方案：当推理结果中没有意图 episode 数据时，从原始数据集加载。

    需要 meta.json 中包含 intent_dataset_path、intent_video_ep_idx、intent_ep_idx 等字段。
    """
    intent_ds_path = meta.get("intent_dataset_path")
    intent_video_ep_idx = meta.get("intent_video_ep_idx")

    if not intent_ds_path or intent_video_ep_idx is None:
        return None

    try:
        from decord import VideoReader, cpu as decord_cpu

        # 加载视频帧
        video_file = (
            Path(intent_ds_path) / 'videos' / 'chunk-000'
            / 'observation.images.first_person'
            / f'file-{int(intent_video_ep_idx):06d}.mp4'
        )
        if not video_file.exists():
            return None

        vr = VideoReader(str(video_file), ctx=decord_cpu(0))
        total = len(vr)
        frames = vr.get_batch(list(range(total))).asnumpy()  # [T, H, W, 3]

        # 尝试从 parquet 加载动作数据
        gt_denorm = None
        valid_mask = None
        try:
            from dataset.lerobot_dataset import TaskLeRobotDataset
            import json as _json
            task_lerobot_ds = TaskLeRobotDataset(Path(intent_ds_path))
            # intent_ep_idx 是全局索引，无法直接定位，回退
            # 此路径仅作 best-effort 尝试
        except Exception:
            pass

        return {
            "gt_denorm": gt_denorm,
            "background_frames": frames,
            "valid_mask": valid_mask,
        }
    except Exception as e:
        return None


def _coerce_mano_beta(beta_value) -> dict | None:
    """将 meta 中的 mano_beta 标准化为 {'left': [10], 'right': [10]}。"""
    if not isinstance(beta_value, dict):
        return None

    result: dict[str, list[float]] = {}
    for side in ("left", "right"):
        side_value = beta_value.get(side)
        if side_value is None:
            continue
        beta = np.asarray(side_value, dtype=np.float32).reshape(-1)
        if beta.size != 10:
            continue
        result[side] = beta.tolist()

    return result or None


def _resize_frame_keep_aspect(frame: np.ndarray, target_width: int) -> np.ndarray:
    """按目标宽度等比缩放视频帧。"""
    src_h, src_w = frame.shape[:2]
    if src_w == target_width:
        return frame

    target_height = max(1, int(round(src_h * (target_width / max(src_w, 1)))))
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_LINEAR)


def _draw_section_label(
    frame: np.ndarray,
    label: str | None,
    *,
    origin: tuple[int, int] = (14, 34),
    font_scale: float = 0.95,
) -> np.ndarray:
    """在视频帧左上角绘制段落标签。"""
    if not label:
        return frame

    out = frame.copy()
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    pad_x = 12
    pad_y = 10
    box_x1 = max(0, x - pad_x)
    box_y1 = max(0, y - text_h - pad_y)
    box_x2 = min(out.shape[1], x + text_w + pad_x)
    box_y2 = min(out.shape[0], y + baseline + pad_y)

    overlay = out.copy()
    cv2.rectangle(overlay, (box_x1, box_y1), (box_x2, box_y2), (24, 24, 24), -1)
    out = cv2.addWeighted(overlay, 0.65, out, 0.35, 0)
    cv2.rectangle(out, (box_x1, box_y1), (box_x2, box_y2), (240, 240, 240), 1)
    cv2.putText(out, label, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def _copy_video_with_label(
    input_path: Path,
    output_path: Path,
    label: str | None,
) -> None:
    """复制视频并在每帧上叠加统一标签。"""
    cap = cv2.VideoCapture(str(input_path))
    try:
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise RuntimeError(f"无法读取视频首帧: {input_path}")

        height, width = first_frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1e-6:
            fps = 15.0

        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"无法创建输出视频: {output_path}")

        try:
            writer.write(_draw_section_label(first_frame, label))
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                writer.write(_draw_section_label(frame, label))
        finally:
            writer.release()
    finally:
        cap.release()


def _stack_reference_video_on_top(
    top_video_path: Path,
    bottom_video_path: Path,
    output_path: Path,
    *,
    top_label: str | None = None,
    bottom_label: str | None = None,
) -> None:
    """将参考样本视频拼接到当前样本视频上方。"""
    cap_top = cv2.VideoCapture(str(top_video_path))
    cap_bottom = cv2.VideoCapture(str(bottom_video_path))

    try:
        ok_top, first_top = cap_top.read()
        ok_bottom, first_bottom = cap_bottom.read()
        if not ok_top or first_top is None:
            raise RuntimeError(f"无法读取参考视频首帧: {top_video_path}")
        if not ok_bottom or first_bottom is None:
            raise RuntimeError(f"无法读取当前视频首帧: {bottom_video_path}")

        bottom_h, bottom_w = first_bottom.shape[:2]
        top_frame = _resize_frame_keep_aspect(first_top, bottom_w)
        top_h = top_frame.shape[0]

        fps = cap_bottom.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1e-6:
            fps = cap_top.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1e-6:
            fps = 15.0

        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (bottom_w, top_h + bottom_h),
        )
        if not writer.isOpened():
            raise RuntimeError(f"无法创建输出视频: {output_path}")

        try:
            last_top = top_frame
            first_bottom_frame = first_bottom if first_bottom.shape[1] == bottom_w else cv2.resize(first_bottom, (bottom_w, bottom_h), interpolation=cv2.INTER_LINEAR)
            writer.write(np.concatenate([
                _draw_section_label(last_top, top_label),
                _draw_section_label(first_bottom_frame, bottom_label),
            ], axis=0))

            while True:
                ok_bottom, bottom_frame = cap_bottom.read()
                if not ok_bottom or bottom_frame is None:
                    break

                ok_top, top_frame = cap_top.read()
                if ok_top and top_frame is not None:
                    last_top = _resize_frame_keep_aspect(top_frame, bottom_w)

                if bottom_frame.shape[1] != bottom_w or bottom_frame.shape[0] != bottom_h:
                    bottom_frame = cv2.resize(bottom_frame, (bottom_w, bottom_h), interpolation=cv2.INTER_LINEAR)

                writer.write(np.concatenate([
                    _draw_section_label(last_top, top_label),
                    _draw_section_label(bottom_frame, bottom_label),
                ], axis=0))
        finally:
            writer.release()
    finally:
        cap_top.release()
        cap_bottom.release()


def render_video(action_denorm: torch.Tensor, background_frames: np.ndarray,
                 output_path: str, config: dict = None,
                 render_mode: str = None,
                 mesh_colors: dict = None, blend_alpha: float = None,
                 swap_hands: bool = True,
                 trans_mode: str = None,
                 ref_action_denorm: torch.Tensor = None,
                 valid_mask: torch.Tensor = None,
                 dataset_name: str = None,
                 default_beta: dict[str, torch.Tensor] | None = None,
                 sample_meta: dict | None = None):
    """
    将反归一化后的 D324 动作渲染为 AR 叠加视频。

    action_denorm:     [T, 324] 反归一化后的动作，数据约定 [left|right]
    background_frames: [T, H, W, 3] uint8 背景帧序列（每帧对应一个动作时刻）
    config:            配置字典，包含渲染、相机、颜色等参数
    render_mode:       "mesh" (简单投影) 或 "pyrender" (高质量3D渲染)，覆盖配置
    mesh_colors:       颜色配置，格式 {'left': (r,g,b), 'right': (r,g,b)}，覆盖配置
    blend_alpha:       与背景帧的混合透明度 (0.0-1.0)，覆盖配置
    swap_hands:        是否交换左右手顺序（adapter 期望 [right|left]），默认为 True
    trans_mode:        平移替换模式，覆盖配置；"absolute"/"use_gt_trans"/"fixed_z"
    ref_action_denorm: trans_mode="use_gt_trans" 时使用的参考动作（通常为 GT）
    valid_mask:        [T, 324] 逐 DoF 有效性掩码；单手样本会在渲染前清零无效手
    dataset_name:      数据集名，用于从 fixed_focal_length_by_dataset 查找对应焦距
    sample_meta:       当前样本 meta.json，用于解析逐样本真实渲染内参
    """
    from validation.adapter import get_hands_data_from_d324
    from validation.mano_vis import (
        hand_plot,
        hand_2d_render,
        hand_2d_render_diagnostic_dual_view,
        hand_2d_render_stored_joints,
    )

    if config is None:
        config = _get_default_config()
    
    # 从配置获取参数
    render_cfg = config.get('render', {})
    camera_cfg = config.get('camera', {})
    colors_cfg = config.get('colors', {})
    
    # 参数优先级：函数参数 > 配置文件 > 默认值
    if render_mode is None:
        render_mode = render_cfg.get('mode', 'pyrender')
    if blend_alpha is None:
        blend_alpha = render_cfg.get('blend_alpha', 0.8)
    fps = render_cfg.get('fps', 15)
    
    # 默认使用预测配色
    if mesh_colors is None:
        colors = config_to_colors(colors_cfg)
        mesh_colors = colors.get('prediction', {'left': (1.0, 0.6, 0.2), 'right': (0.0, 0.5, 1.0)})
    dual_view_cfg = render_cfg.get('diagnostic_dual_view', {}) or {}
    dual_view_enabled = bool(dual_view_cfg.get('enabled', False))
    joints_style_cfg = dual_view_cfg.get('stored_joints_style', {}) or {}
    dataset_render_override = _get_dataset_render_override(config, dataset_name)
    dataset_renderer = str(dataset_render_override.get('renderer', '')).strip().lower()

    if valid_mask is not None:
        valid_mask = valid_mask[:len(action_denorm)].to(action_denorm.dtype)
        action_denorm = action_denorm[:len(valid_mask)] * valid_mask
        if ref_action_denorm is not None and len(ref_action_denorm) >= len(valid_mask):
            ref_action_denorm = ref_action_denorm[:len(valid_mask)] * valid_mask

    # wrist position 替换（trans_mode）：处理 GT/Pred 绝对深度差异
    if trans_mode is None:
        trans_mode = camera_cfg.get('trans_mode', 'absolute')
    fixed_z = camera_cfg.get('fixed_z', 0.5)
    action_denorm = apply_trans_mode(action_denorm, trans_mode, ref_action_denorm, fixed_z)

    # 获取渲染分辨率配置
    pyrender_cfg = render_cfg.get('pyrender', {})
    render_res = pyrender_cfg.get('render_res', None)
    
    # 如果需要，将背景帧缩放到目标分辨率
    if render_res is not None:
        import cv2
        target_h, target_w = render_res
        orig_h, orig_w = background_frames.shape[1:3]
        if (orig_h, orig_w) != (target_h, target_w):
            # 缩放所有帧到目标分辨率
            resized_frames = []
            for frame in background_frames:
                resized = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                resized_frames.append(resized)
            background_frames = np.stack(resized_frames, axis=0)
            print(f"  背景帧已缩放: {orig_h}x{orig_w} -> {target_h}x{target_w}")
        H, W = target_h, target_w
    else:
        # 使用原始帧尺寸
        H, W = background_frames.shape[1:3]
    
    # 焦距/主点：
    # 1) 若 metadata 中带有真实的 224 图渲染内参，则优先使用并按输出分辨率缩放
    # 2) 否则回退到配置里的按数据集近似内参
    NORM_SIZE = 224.0  # 数据预处理的目标图像尺寸
    render_intrinsics = _resolve_render_intrinsics(sample_meta or {})
    if render_intrinsics is not None:
        src_w = float(render_intrinsics['width'])
        src_h = float(render_intrinsics['height'])
        fx = render_intrinsics['fx'] * (W / src_w)
        fy = render_intrinsics['fy'] * (H / src_h)
        cx = render_intrinsics['cx'] * (W / src_w)
        cy = render_intrinsics['cy'] * (H / src_h)
    else:
        focal_mode = camera_cfg.get('focal_length_mode', 'max_hw')
        if focal_mode == 'fixed':
            default_f = camera_cfg.get('fixed_focal_length', 500.0)
            by_dataset = camera_cfg.get('fixed_focal_length_by_dataset') or {}
            if dataset_name and isinstance(by_dataset, dict) and dataset_name in by_dataset:
                entry = by_dataset[dataset_name]
                if isinstance(entry, dict):
                    fx = float(entry.get('fx', default_f)) * (W / NORM_SIZE)
                    fy = float(entry.get('fy', default_f)) * (H / NORM_SIZE)
                else:
                    fx = float(entry) * (W / NORM_SIZE)
                    fy = float(entry) * (H / NORM_SIZE)
            else:
                fx = float(default_f) * (W / NORM_SIZE)
                fy = float(default_f) * (H / NORM_SIZE)
        else:
            fx = fy = float(max(H, W))

        principal_point_mode = str(camera_cfg.get('principal_point_mode', 'center')).lower()
        if principal_point_mode == 'center':
            cx, cy = W / 2.0, H / 2.0
        else:
            cx = float(camera_cfg.get('cx', NORM_SIZE / 2.0)) * (W / NORM_SIZE)
            cy = float(camera_cfg.get('cy', NORM_SIZE / 2.0)) * (H / NORM_SIZE)

    K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32)

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    # 获取坐标系变换参数
    coord_transform = camera_cfg.get('coordinate_transform', {})
    rotation_angle = coord_transform.get('rotation_angle', 180)
    rotation_axis = coord_transform.get('rotation_axis', 'x')
    flip_horizontal = coord_transform.get('flip_horizontal', False)
    custom_transform = coord_transform.get('custom_transform', None)

    # adapter 期望 [right|left]，数据约定为 [left|right]，默认需交换
    if swap_hands:
        action_for_adapter = swap_left_right(action_denorm, config)
    else:
        action_for_adapter = action_denorm

    if dataset_renderer in {"stored_joints", "stored_joints_only"}:
        hand_2d_render_stored_joints(
            action_d324=action_denorm,
            camera_intrinsic=K,
            output_path=output_path,
            raw_frames=background_frames,
            joints_are_wrist_relative=True,
            fps=fps,
            panel_title=dataset_render_override.get('title'),
            line_thickness=int(joints_style_cfg.get('line_thickness', 2)),
            joint_radius=int(joints_style_cfg.get('joint_radius', 2)),
            wrist_radius=int(joints_style_cfg.get('wrist_radius', 3)),
            outline_thickness=int(joints_style_cfg.get('outline_thickness', 1)),
            finger_palette=joints_style_cfg.get('finger_palette'),
            palm_color=joints_style_cfg.get('palm_color'),
        )
        return

    hands_data = get_hands_data_from_d324(
        action_for_adapter.unsqueeze(0),   # [1, T, 324]
        sides=["right", "left"],
        default_beta=default_beta,
    )

    if _should_enable_mano_wrist_alignment(config, dataset_name):
        hands_data = _align_hands_data_to_stored_wrist(hands_data, action_for_adapter)

    if dual_view_enabled:
        hand_2d_render_diagnostic_dual_view(
            hands_data=hands_data,
            action_d324=action_denorm,
            camera_intrinsic=K,
            output_path=output_path,
            raw_frames=background_frames,
            fps=fps,
            mesh_colors=mesh_colors,
            blend_alpha=blend_alpha,
            background_color=tuple(pyrender_cfg.get('background_color', [0.0, 0.0, 0.0])),
            rotation_angle=rotation_angle,
            rotation_axis=rotation_axis,
            flip_horizontal=flip_horizontal,
            custom_transform=custom_transform,
            left_title=dual_view_cfg.get('left_title', 'MANO Mesh'),
            right_title=dual_view_cfg.get('right_title', 'Stored Joints'),
            joints_line_thickness=int(joints_style_cfg.get('line_thickness', 2)),
            joints_radius=int(joints_style_cfg.get('joint_radius', 2)),
            joints_wrist_radius=int(joints_style_cfg.get('wrist_radius', 3)),
            joints_outline_thickness=int(joints_style_cfg.get('outline_thickness', 1)),
            joints_finger_palette=joints_style_cfg.get('finger_palette'),
            joints_palm_color=joints_style_cfg.get('palm_color'),
            joints_are_wrist_relative=True,
        )
    elif render_mode == "pyrender":
        # 高质量 PyRender 渲染，支持自定义颜色和透明度
        hand_2d_render(
            hands_data=hands_data,
            camera_intrinsic=K,
            output_path=output_path,
            raw_frames=background_frames,
            fps=fps,
            mesh_colors=mesh_colors,
            blend_alpha=blend_alpha,
            rotation_angle=rotation_angle,
            rotation_axis=rotation_axis,
            flip_horizontal=flip_horizontal,
            custom_transform=custom_transform
        )
    else:
        # 简单 mesh 投影渲染（颜色由 hand_plot 内部硬编码）
        hand_plot(
            hands_data=hands_data,
            camera_intrinsic=K,
            output_path=output_path,
            raw_frames=background_frames,
            fps=fps,
            render_mode="mesh"
        )


# ──────────────────────── 数据加载 ────────────────────────
def _load_video_from_dataset(dataset_path: str, episode_index: int,
                             start_idx: int, num_frames: int) -> np.ndarray | None:
    """从 LeRobot 任务目录加载视频帧，确保与动作来自同一相机。失败返回 None。"""
    try:
        from decord import VideoReader, cpu as decord_cpu
        video_file = (
            Path(dataset_path) / 'videos' / 'chunk-000'
            / 'observation.images.first_person'
            / f'file-{episode_index:06d}.mp4'
        )
        if not video_file.exists():
            return None
        vr = VideoReader(str(video_file), ctx=decord_cpu(0))
        total = len(vr)
        start_idx = max(0, min(start_idx, total - 1))
        end = min(start_idx + num_frames, total)
        frame_indices = list(range(start_idx, end))
        frames = vr.get_batch(frame_indices).asnumpy()
        if frames.shape[0] < num_frames:
            last = frames[-1:]
            pad = np.repeat(last, num_frames - frames.shape[0], axis=0)
            frames = np.concatenate([frames, pad], axis=0)
        return frames.astype(np.uint8)
    except Exception:
        return None


def load_sample_dir(sample_dir: Path):
    """
    从推理结果子目录加载单个样本数据。

    视频加载优先级：
    1. 若 meta.json 含 dataset_path、video_ep_idx、actor_start_idx，则从数据集重新加载视频
       （确保视频与动作来自同一相机，解决 DexYCB 等多相机数据的外参对应问题）
    2. 否则使用 background_frames.npy
    3. 若不存在则回退到 background.npy 并扩展为 T 帧

    返回：
        pred_denorm      : [T, 324] float32 tensor
        gt_denorm        : [T, 324] float32 tensor
        valid_mask       : [T, 324] float32 tensor
        background_frames: [T, H, W, 3] uint8 ndarray
        meta             : dict
    """
    pred_denorm = torch.from_numpy(np.load(sample_dir / "pred_denorm.npy"))
    gt_denorm   = torch.from_numpy(np.load(sample_dir / "gt_denorm.npy"))
    valid_mask = None
    valid_mask_path = sample_dir / "action_gt_valid_mask.npy"
    if valid_mask_path.exists():
        valid_mask = torch.from_numpy(np.load(valid_mask_path))

    T = len(pred_denorm)
    with open(sample_dir / "meta.json") as f:
        meta = json.load(f)

    background_frames = None
    if meta.get("dataset_path") and "video_ep_idx" in meta and "actor_start_idx" in meta:
        ds_path = meta["dataset_path"]
        video_ep_idx = meta["video_ep_idx"]
        video_start_idx = _resolve_action_video_start_idx(meta)
        if video_start_idx is not None:
            background_frames = _load_video_from_dataset(
                ds_path, video_ep_idx, video_start_idx, T
            )

    if background_frames is None:
        if (sample_dir / "background_frames.npy").exists():
            background_frames = np.load(sample_dir / "background_frames.npy")
            if background_frames.shape[0] < T:
                pad = np.repeat(background_frames[-1:], T - background_frames.shape[0], axis=0)
                background_frames = np.concatenate([background_frames, pad], axis=0)
            else:
                background_frames = background_frames[:T]
        else:
            bg = np.load(sample_dir / "background.npy")
            background_frames = np.stack([bg] * T, axis=0)

    valid_mask = recover_bimanual_valid_mask(gt_denorm[:T], valid_mask[:T] if valid_mask is not None else None)
    return pred_denorm, gt_denorm, valid_mask, background_frames, meta


# ──────────────────────── 自动推理 ────────────────────────
def _run_inference(args, pred_dir: Path, config: dict = None):
    """在当前进程内调用推理代码，将结果保存到 pred_dir。
    
    每个筛选的数据集单独生成 num_samples 个样本。
    例如：filter=["DexYCB", "ARCTIC"] 且 num_samples=5，则每个数据集生成 5 个样本，共 10 个。
    """
    from infer.infer_stage2 import (
        Stage2Inference,
        run_inference_processed_data,
        _DEFAULT_DATASET_PATHS,
    )

    print("\n" + "=" * 60)
    print("自动推理模式：加载模型并生成推理结果")
    print("=" * 60)
    
    # 获取模型配置
    model_cfg = config.get('model', {}) if config else {}
    use_amp = model_cfg.get('use_amp', True)

    inference_model = Stage2Inference(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=args.device,
        use_amp=use_amp,
        intent_checkpoint_path=args.intent_checkpoint,
    )

    # 数据集路径：应用数据集过滤
    dataset_paths = args.dataset_paths or _DEFAULT_DATASET_PATHS
    
    # 根据 dataset_filter 为每个数据集单独生成样本
    if args.dataset_filter:
        # 为每个数据集单独运行推理，每个生成 num_samples 个样本
        collected_total = 0
        for ds_name in args.dataset_filter:
            # 找到匹配当前数据集名称的路径
            ds_paths = [p for p in dataset_paths if ds_name in str(p)]
            if not ds_paths:
                print(f"  ⚠️ 未找到数据集 '{ds_name}' 的路径，跳过")
                continue
            
            # 为当前数据集创建子目录
            ds_pred_dir = pred_dir / ds_name
            ds_pred_dir.mkdir(parents=True, exist_ok=True)
            
            print(f"\n  📁 处理数据集: {ds_name}")
            print(f"     路径: {ds_paths}")
            print(f"     样本数: {args.num_samples}")
            
            run_inference_processed_data(
                inference_model,
                inference_model.config,
                dataset_paths=ds_paths,
                output_dir=str(ds_pred_dir),
                num_samples=args.num_samples,
                sample_stride=args.sample_stride,
                seed=args.seed,
                task_filter=args.task_filter if args.task_filter else None,
                split=args.split,
                random_sample=args.random_sample,
                pairing_mode=args.pairing_mode,
                actor_start_mode=args.actor_start_mode,
                fixed_actor_start_idx=args.fixed_actor_start_idx,
            )
            collected_total += args.num_samples
        
        print(f"\n✅ 推理完成，共 {len(args.dataset_filter)} 个数据集，总计 {collected_total} 个样本")
    else:
        # 无过滤时，按原逻辑处理所有数据集，总共生成 num_samples 个样本
        run_inference_processed_data(
            inference_model,
            inference_model.config,
            dataset_paths=dataset_paths,
            output_dir=str(pred_dir),
            num_samples=args.num_samples,
            sample_stride=args.sample_stride,
            seed=args.seed,
            task_filter=args.task_filter if args.task_filter else None,
            split=args.split,
            random_sample=args.random_sample,
            pairing_mode=args.pairing_mode,
            actor_start_mode=args.actor_start_mode,
            fixed_actor_start_idx=args.fixed_actor_start_idx,
        )
        print(f"\n✅ 推理完成，结果已保存到: {pred_dir}")


# ──────────────────────── 主函数 ────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Stage-2 可视化脚本 — 支持自动推理和 AR 视频渲染",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # 方式一：直接可视化已有推理结果
  python validation/run_vis_processed.py \\
      --pred_dir outputs/infer_results \\
      --task_filter H2O

  # 方式二：一键推理+可视化
  python validation/run_vis_processed.py \\
      --checkpoint outputs/stage2_xxx/checkpoint.pth \\
      --num_samples 5 \\
      --task_filter H2O
        """)

    # ── 数据来源（二选一）──
    source = parser.add_argument_group("数据来源（--pred_dir 和 --checkpoint 至少指定一个）")
    source.add_argument("--pred_dir",    type=str, default=None,
                        help="已有推理结果目录（infer_stage2.py 的输出）")
    source.add_argument("--checkpoint",  type=str, default=None,
                        help="模型权重路径（覆盖配置文件中的值）")
    source.add_argument("--intent_checkpoint", type=str, default=None,
                        help="意图支路权重路径（可选，覆盖主 checkpoint 中的 intent_branch）")
    
    # ── 可视化配置 ──
    vis_g = parser.add_argument_group("可视化配置")
    vis_g.add_argument("--vis_config", type=str, default=str(DEFAULT_CONFIG_PATH),
                       help=f"可视化配置文件路径 (默认: {DEFAULT_CONFIG_PATH.name})")

    # ── 模型参数 ──
    model_g = parser.add_argument_group("模型参数")
    model_g.add_argument("--config",        type=str, default=None,
                         help="模型配置文件路径（覆盖配置文件）")
    model_g.add_argument("--device",        type=str, default=None,
                         help="推理设备（覆盖配置文件）")

    # ── 数据集参数 ──
    dataset_g = parser.add_argument_group("数据集参数")
    dataset_g.add_argument("--dataset_paths", nargs="+", default=None,
                           help="processed_data 各子集路径（覆盖配置文件）")
    dataset_g.add_argument("--dataset_filter", nargs="+", default=None,
                           help="数据集过滤，如 --dataset_filter ARCTIC H2O")
    dataset_g.add_argument("--task_filter",  nargs="+", default=None,
                           help="任务过滤，如 --task_filter pour drink")
    dataset_g.add_argument("--split", type=str, default=None, choices=["train", "val"],
                           help="数据划分（覆盖配置文件）")
    dataset_g.add_argument("--num_samples",   type=int, default=None,
                           help="推理样本数")
    dataset_g.add_argument("--sample_stride", type=int, default=None,
                           help="采样步长")
    dataset_g.add_argument("--seed",          type=int, default=None,
                           help="随机种子")
    dataset_g.add_argument("--random_sample", action="store_true",
                           help="随机采样样本")
    dataset_g.add_argument("--pairing_mode", type=str, default=None,
                           choices=["cross_episode", "same_episode", "all"],
                           help="意图支路与执行支路的样本配对方式：cross_episode(跨样本) / same_episode(同样本) / all")
    dataset_g.add_argument("--actor_start_mode", type=str, default=None,
                           choices=["inherit", "random", "fixed"],
                           help="actor 起始帧选择方式：inherit(沿用stage2配置) / random(随机起始帧) / fixed(固定起始帧)")
    dataset_g.add_argument("--fixed_actor_start_idx", type=int, default=None,
                           help="当 actor_start_mode=fixed 时使用的固定起始帧索引")

    # ── 输出 ──
    out_g = parser.add_argument_group("输出")
    out_g.add_argument("--output_dir",  type=str, default=None,
                       help="可视化结果输出目录")
    out_g.add_argument("--render_mode", type=str, default=None,
                       choices=["mesh", "pyrender"],
                       help="渲染模式")

    args = parser.parse_args()
    
    # ── 加载可视化配置 ──
    config = load_config(args.vis_config)
    colors = config_to_colors(config.get('colors', {}))
    
    # 从配置获取各模块配置
    model_cfg = config.get('model', {})
    dataset_cfg = config.get('dataset', {})
    output_cfg = config.get('output', {})
    render_cfg = config.get('render', {})
    sampling_cfg = dataset_cfg.get('sampling', {})
    actor_start_cfg = sampling_cfg.get('actor_start_frame', {})
    
    # ── 参数合并：命令行 > 配置文件 > 默认值 ──
    # 模型参数
    if args.checkpoint is None:
        args.checkpoint = model_cfg.get('checkpoint')
    if getattr(args, 'intent_checkpoint', None) is None:
        args.intent_checkpoint = model_cfg.get('intent_checkpoint')
    if args.config is None:
        args.config = model_cfg.get('config', 'configs/train/stage2_vitra_config.yaml')
    if args.device is None:
        args.device = model_cfg.get('device', 'cuda')
    
    # 数据集参数
    if args.dataset_paths is None:
        args.dataset_paths = dataset_cfg.get('paths')
    if args.dataset_filter is None:
        args.dataset_filter = dataset_cfg.get('filter', [])
    if args.task_filter is None:
        args.task_filter = dataset_cfg.get('task_filter', [])
    if args.split is None:
        args.split = dataset_cfg.get('split', 'val')
    if args.num_samples is None:
        args.num_samples = sampling_cfg.get('num_samples', 5)
    if args.sample_stride is None:
        args.sample_stride = sampling_cfg.get('stride', 1)
    if args.seed is None:
        args.seed = sampling_cfg.get('seed', 42)
    if not args.random_sample:
        args.random_sample = sampling_cfg.get('random', False)
    if args.pairing_mode is None:
        args.pairing_mode = sampling_cfg.get('pairing_mode', 'cross_episode')
    if args.actor_start_mode is None:
        args.actor_start_mode = actor_start_cfg.get('mode', 'inherit')
    if args.fixed_actor_start_idx is None and actor_start_cfg.get('fixed_index') is not None:
        args.fixed_actor_start_idx = actor_start_cfg.get('fixed_index')
    
    # 输出参数
    if args.output_dir is None:
        args.output_dir = output_cfg.get('default_output_dir', 'outputs/vis_results')
    if args.render_mode is None:
        args.render_mode = render_cfg.get('mode', 'pyrender')
    
    # 打印配置信息
    print("\n" + "=" * 60)
    print("配置信息")
    print("=" * 60)
    print(f"  配置文件: {args.vis_config}")
    print(f"  模型权重: {args.checkpoint}")
    if args.intent_checkpoint:
        print(f"  意图支路权重: {args.intent_checkpoint}")
    print(f"  模型配置: {args.config}")
    print(f"  设备: {args.device}")
    print(f"  数据划分: {args.split}")
    print(f"  样本数: {args.num_samples}")
    print(f"  随机采样: {args.random_sample}")
    print(f"  起始帧模式: {args.actor_start_mode}")
    if args.actor_start_mode == "fixed":
        print(f"  固定起始帧: {args.fixed_actor_start_idx}")
    print(f"  渲染模式: {args.render_mode}")
    if args.dataset_filter:
        print(f"  数据集过滤: {args.dataset_filter}")
    if args.task_filter:
        print(f"  任务过滤: {args.task_filter}")
    print("=" * 60)

    # ── 确定推理结果目录 ──
    if args.checkpoint:
        # 自动推理模式
        if args.pred_dir:
            pred_dir = Path(args.pred_dir)
        else:
            pred_dir = Path(args.output_dir) / "infer_cache"

        # 检查是否存在样本（支持子目录结构）
        has_samples = any(pred_dir.rglob("sample_*"))
        if has_samples and _infer_cache_has_stale_hoi4d_grouping(pred_dir):
            refreshed_pred_dir = pred_dir.parent / f"{pred_dir.name}_refreshed"
            print("⚠️  检测到当前 infer_cache 中包含 HOI4D 旧版 task_Cx_Ty 样本缓存。")
            print(f"   旧缓存目录: {pred_dir}")
            print(f"   将改用新缓存目录重新推理: {refreshed_pred_dir}")
            pred_dir = refreshed_pred_dir
            has_samples = any(pred_dir.rglob("sample_*"))

        if not has_samples:
            # 推理结果不存在，先运行推理
            _run_inference(args, pred_dir, config=config)
        else:
            print(f"ℹ️  使用已有推理结果: {pred_dir}")
    elif args.pred_dir:
        pred_dir = Path(args.pred_dir)
    else:
        parser.error("必须提供 --pred_dir 或 --checkpoint 之一")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 加载样本目录 ──
    # 支持子目录结构：递归查找所有 sample_* 目录
    sample_dirs = sorted(pred_dir.rglob("sample_*"))
    if not sample_dirs:
        print(f"❌ 未找到样本目录: {pred_dir}/sample_*")
        print("   请先运行: python infer/infer_stage2.py --processed_data --output_dir <pred_dir>")
        return

    # ── 数据集过滤 ──
    if args.dataset_filter:
        filtered = []
        for sd in sample_dirs:
            try:
                with open(sd / "meta.json") as f:
                    meta_tmp = json.load(f)
                task_id_tmp = meta_tmp.get("task_id", "")
                # 检查 task_id 是否包含任一数据集名称
                if any(ds_name in task_id_tmp for ds_name in args.dataset_filter):
                    filtered.append(sd)
            except Exception:
                filtered.append(sd)  # 无法读取 meta 时保留
        if not filtered:
            print(f"⚠️  过滤后无匹配样本（dataset_filter={args.dataset_filter}）")
            return
        sample_dirs = filtered

    # ── 任务过滤 ──
    if args.task_filter:
        filtered = []
        for sd in sample_dirs:
            try:
                with open(sd / "meta.json") as f:
                    meta_tmp = json.load(f)
                task_id_tmp = meta_tmp.get("task_id", "")
                if any(kw in task_id_tmp for kw in args.task_filter):
                    filtered.append(sd)
            except Exception:
                filtered.append(sd)  # 无法读取 meta 时保留
        if not filtered:
            print(f"⚠️  过滤后无匹配样本（task_filter={args.task_filter}）")
            return
        sample_dirs = filtered

    print("\n" + "=" * 60)
    print("Stage-2 可视化")
    print(f"  推理结果目录: {pred_dir}")
    print(f"  样本数: {len(sample_dirs)}")
    if args.dataset_filter:
        print(f"  数据集过滤: {args.dataset_filter}")
    if args.task_filter:
        print(f"  任务过滤: {args.task_filter}")
    print(f"  输出目录: {output_dir}")
    print("=" * 60)

    sample_metric_records: list[dict] = []
    metrics_dir = output_dir / "metrics"
    render_cfg = config.get('render', {}) or {}
    dual_view_cfg = render_cfg.get('diagnostic_dual_view', {}) or {}
    intent_ref_cfg = dual_view_cfg.get('intent_reference_video', {}) or {}
    compose_intent_reference = bool(dual_view_cfg.get('enabled', False)) and bool(intent_ref_cfg.get('enabled', True))
    intent_ref_top_title = intent_ref_cfg.get('top_title', 'Intent Input')
    intent_ref_bottom_title = intent_ref_cfg.get('bottom_title', 'Model Output')
    pred_base_dir = output_dir / "_pred_base" if compose_intent_reference else output_dir
    pred_base_dir.mkdir(parents=True, exist_ok=True)

    for sample_dir in sample_dirs:
        pred_denorm, gt_denorm, valid_mask, background_frames, meta = load_sample_dir(sample_dir)
        task_id  = meta['task_id']
        norm_mse = meta.get('norm_mse', float('nan'))
        safe_task = task_id.replace('/', '_').replace(' ', '_')
        ds_name = _dataset_name_from_task_id(task_id)
        default_beta = _resolve_render_beta(meta)

        print(f"\n── {sample_dir.name}  (task={task_id})")
        if ds_name == "TACO" and default_beta is None:
            print("  ⚠️ 未找到 TACO 真实 beta；这会让 MANO mesh 与 stored joints 之间继续保留额外形状误差。")

        # ── 评价指标（毫米 / 角度）──
        metrics = compute_stage2_metrics(pred_denorm, gt_denorm, valid_mask=valid_mask, config=config)
        _print_sample_metrics(metrics)
        metric_record = {
            "sample_name": sample_dir.name,
            "task_id": task_id,
            "dataset": ds_name,
            "norm_mse": norm_mse,
            "metrics": metrics,
        }
        sample_metric_records.append(metric_record)
        write_single_metric_record(metric_record, metrics_dir)

        mpjpe_cfg = config.get('mpjpe', {})
        if mpjpe_cfg.get('debug_hand_validity', False):
            lt = gt_denorm[:, 96:99].abs().max().item()
            rt = gt_denorm[:, 258:261].abs().max().item()
            print(f"  [诊断] GT wrist 幅度: 左[96:99]={lt:.4f} 右[258:261]={rt:.4f} (非零=该手有数据)")

        if isinstance(norm_mse, float) and not np.isnan(norm_mse):
            print(f"  归一化 MSE: {norm_mse:.6f}")
        # 打印视频背景信息
        print(f"  背景帧: {background_frames.shape[0]} 帧  {background_frames.shape[2]}×{background_frames.shape[1]}")

        # ── 渲染预测视频（手部动作叠加在原始视频上）──
        # 预测使用配置中的 prediction 配色
        final_pred_path = output_dir / f"{sample_dir.name}.mp4"
        pred_render_path = pred_base_dir / f"{sample_dir.name}.mp4"
        try:
            render_video(
                pred_denorm, background_frames, str(pred_render_path), config=config,
                render_mode=args.render_mode,
                mesh_colors=colors.get('prediction'),
                ref_action_denorm=gt_denorm,
                valid_mask=valid_mask,
                dataset_name=ds_name,
                default_beta=default_beta,
                sample_meta=meta,
            )
            if not compose_intent_reference:
                print(f"  ✅ 预测视频: {final_pred_path}")
            else:
                print(f"  ✅ 预测基础视频: {pred_render_path}")
        except Exception as e:
            import traceback
            print(f"  ❌ 渲染失败: {e}")
            traceback.print_exc()
            continue

        # ── 渲染 GT 视频（供对比）──
        # 根据 render.render_gt_video 配置决定是否渲染
        render_gt_video = render_cfg.get('render_gt_video', True)
        if render_gt_video:
            gt_path = str(output_dir / f"{sample_dir.name}_GT.mp4")
            try:
                render_video(
                    gt_denorm, background_frames, gt_path, config=config,
                    render_mode=args.render_mode,
                    mesh_colors=colors.get('ground_truth'),
                    valid_mask=valid_mask,
                    dataset_name=ds_name,
                    default_beta=default_beta,
                    sample_meta=meta,
                )
                print(f"  ✅ GT 视频: {gt_path}")
            except Exception as e:
                print(f"  ⚠️ GT 渲染失败: {e}")
        else:
            print(f"  ℹ️ GT 视频渲染已跳过 (render_gt_video=false)")

        # ── 逐样本即时拼接意图参考视频 ──
        if compose_intent_reference:
            # 尝试加载意图 episode 的 GT 数据和背景帧
            intent_ref_video_path = _render_intent_reference_video(
                sample_dir, pred_render_path, final_pred_path,
                config=config, render_mode=args.render_mode,
                colors=colors, intent_ref_top_title=intent_ref_top_title,
                intent_ref_bottom_title=intent_ref_bottom_title,
                default_beta=default_beta, meta=meta, ds_name=ds_name,
            )
            if intent_ref_video_path is not None:
                print(f"  ✅ 意图参考拼接视频: {intent_ref_video_path}")
            else:
                # fallback: 无意图数据时直接加标签输出基础视频
                try:
                    _copy_video_with_label(pred_render_path, final_pred_path, intent_ref_bottom_title)
                    print(f"  ℹ️ 未找到意图参考数据，输出基础视频: {final_pred_path}")
                except Exception as e:
                    print(f"  ⚠️ 基础视频回退失败: {e}")

    # ── 汇总 ──
    metrics_summary = summarize_stage2_metrics(sample_metric_records)
    write_metrics_outputs(sample_metric_records, metrics_summary, metrics_dir, output_dir)

    print("\n" + "=" * 60)
    print("可视化完成")
    print("  总平均指标（双手加权）:")
    both_summary = metrics_summary.get("both", {})
    print(
        f"    MPJPE={_format_metric_value(both_summary.get('mpjpe_mm'), 'mm')}  "
        f"MWTE={_format_metric_value(both_summary.get('mwte_mm'), 'mm')}  "
        f"PA-MPJPE={_format_metric_value(both_summary.get('pa_mpjpe_mm'), 'mm')}  "
        f"ADE={_format_metric_value(both_summary.get('ade_mm'), 'mm')}  "
        f"DTW={_format_metric_value(both_summary.get('dtw_mm'), 'mm')}  "
        f"Rot={_format_metric_value(both_summary.get('rot_deg'), 'deg')}  "
        f"Joint-Rot={_format_metric_value(both_summary.get('joint_rot_deg'), 'deg')}"
    )
    for side, label in (("left", "左手"), ("right", "右手")):
        side_summary = metrics_summary.get(side, {})
        if int(side_summary.get("n_valid_entries", 0) or 0) == 0:
            continue
        print(
            f"  平均指标 {label}: "
            f"MPJPE={_format_metric_value(side_summary.get('mpjpe_mm'), 'mm')}  "
            f"MWTE={_format_metric_value(side_summary.get('mwte_mm'), 'mm')}  "
            f"PA-MPJPE={_format_metric_value(side_summary.get('pa_mpjpe_mm'), 'mm')}  "
            f"ADE={_format_metric_value(side_summary.get('ade_mm'), 'mm')}  "
            f"DTW={_format_metric_value(side_summary.get('dtw_mm'), 'mm')}  "
            f"Rot={_format_metric_value(side_summary.get('rot_deg'), 'deg')}  "
            f"Joint-Rot={_format_metric_value(side_summary.get('joint_rot_deg'), 'deg')}"
        )
    print(f"  逐样本指标目录: {metrics_dir}")
    print(f"  逐样本 CSV: {output_dir / 'metrics_per_sample.csv'}")
    print(f"  汇总 JSON: {output_dir / 'metrics_summary.json'}")
    print(f"  输出目录: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
