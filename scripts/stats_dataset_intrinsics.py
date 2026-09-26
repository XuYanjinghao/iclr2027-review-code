#!/usr/bin/env python
# coding=utf-8
"""
统计原始数据集的分辨率和相机内参，并计算转换到 224x224 后的等效内参。

转换流程（base_converter._resize_images）：
- 非正方形：中心裁剪为 min(H,W)×min(H,W)
- 缩放到 target_image_size (224)

输出内参计算公式（中心裁剪 + resize 到 224）：
  fx_out = fx_src * (224 / min(H, W))
  fy_out = fy_src * (224 / min(H, W))
  cx_out = cy_out = 112
"""

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

TARGET_SIZE = 224
DATA_ROOT = project_root.parent / "data"


def _get_resolution_image(img_path: Path) -> tuple[int, int] | None:
    img = cv2.imread(str(img_path))
    if img is not None:
        return img.shape[1], img.shape[0]
    return None


def _get_resolution_video(video_path: Path) -> tuple[int, int] | None:
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if w > 0 and h > 0:
            return w, h
    return None


def _load_arctic_intrinsics(data_root: Path) -> list[dict[str, Any]]:
    """ARCTIC: misc/meta/meta/misc.json 中 intris_mat 和 image_size（每个 subject）。
    ARCTIC 图像是从原图裁剪缩放后的，内参需要根据原图尺寸与实际图像尺寸比例缩放。
    返回所有 subject/view 的 (W, H, fx, fy) 列表，W/H 为实际图像尺寸。
    """
    misc_file = data_root / "ARCTIC" / "misc" / "meta" / "meta" / "misc.json"
    if not misc_file.exists():
        return []
    try:
        with open(misc_file) as f:
            misc = json.load(f)
    except Exception:
        return []

    image_dir = data_root / "ARCTIC" / "image"
    if not image_dir.exists():
        return []

    # 取一张实际图像确认实际分辨率
    actual_res: dict[int, tuple[int, int]] = {}
    for img_d in image_dir.iterdir():
        if not img_d.is_dir():
            continue
        for view_idx in range(8):
            view_dir = img_d / str(view_idx)
            if not view_dir.exists():
                continue
            imgs = sorted(view_dir.glob("*.jpg")) or sorted(view_dir.glob("*.png"))
            if imgs and view_idx not in actual_res:
                res = _get_resolution_image(imgs[0])
                if res is not None:
                    actual_res[view_idx] = res
        if len(actual_res) >= 8:
            break

    records: list[dict[str, Any]] = []
    for subj_id, subj_data in misc.items():
        if not isinstance(subj_data, dict):
            continue
        intris_list = subj_data.get("intris_mat", [])
        img_size_list = subj_data.get("image_size", [])
        for view_idx, K_list in enumerate(intris_list):
            K = np.array(K_list)
            if K.shape != (3, 3):
                continue
            # 原图尺寸（W, H）
            if view_idx < len(img_size_list):
                orig_wh = img_size_list[view_idx]
                orig_w, orig_h = int(orig_wh[0]), int(orig_wh[1])
            else:
                continue
            # 实际图像尺寸
            if view_idx in actual_res:
                act_w, act_h = actual_res[view_idx]
            else:
                continue
            # 内参对应原图，需要按缩放比例调整到实际图像
            scale_x = act_w / orig_w
            scale_y = act_h / orig_h
            fx = float(K[0, 0]) * scale_x
            fy = float(K[1, 1]) * scale_y
            records.append({
                "dataset": "ARCTIC",
                "W": act_w,
                "H": act_h,
                "fx": fx,
                "fy": fy,
            })
    return records


def _load_dexycb_intrinsics(data_root: Path, camera_serial: str) -> dict[str, float] | None:
    """DexYCB: calibration/intrinsics/{serial}_*.yml，字段为 fx/fy/ppx/ppy"""
    cal_dir = data_root / "DexYCB" / "calibration" / "intrinsics"
    if not cal_dir.exists():
        return None
    for f in cal_dir.glob(f"{camera_serial}_*.yml"):
        try:
            with open(f) as fp:
                data = yaml.full_load(fp)
            color = data.get("color") or data.get("Color")
            if isinstance(color, dict):
                fx = color.get("fx")
                fy = color.get("fy")
                cx = color.get("ppx") or color.get("cx")
                cy = color.get("ppy") or color.get("cy")
                if fx is not None and fy is not None and cx is not None and cy is not None:
                    return {"fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy)}
            # 兼容矩阵格式
            if isinstance(color, list):
                K = np.array(color)
                if K.shape == (3, 3):
                    return {
                        "fx": float(K[0, 0]),
                        "fy": float(K[1, 1]),
                        "cx": float(K[0, 2]),
                        "cy": float(K[1, 2]),
                    }
        except Exception:
            pass
    return None


def _load_h2o_intrinsics(intrinsics_file: Path) -> dict[str, float] | None:
    """H2O: cam_intrinsics.txt，格式为 fx fy cx cy w h（单行）或 3x3 矩阵"""
    if not intrinsics_file.exists():
        return None
    try:
        text = intrinsics_file.read_text().strip()
        lines = text.split("\n")
        first_line_vals = [float(x) for x in lines[0].split()]
        if len(first_line_vals) >= 4:
            return {
                "fx": first_line_vals[0],
                "fy": first_line_vals[1],
                "cx": first_line_vals[2],
                "cy": first_line_vals[3],
            }
        # 3x3 矩阵格式
        rows = []
        for ln in lines[:3]:
            v = [float(x) for x in ln.split()]
            rows.append(v[:3])
        K = np.array(rows)
        return {
            "fx": float(K[0, 0]),
            "fy": float(K[1, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
        }
    except Exception:
        return None


def _load_hoi4d_intrinsics(data_root: Path, subj_id: str) -> dict[str, float] | None:
    """HOI4D: camera_params/{ZY_subject_id}/intrin.npy（3x3 矩阵）"""
    intrin_file = data_root / "HOI4D" / "camera_params" / subj_id / "intrin.npy"
    if not intrin_file.exists():
        return None
    try:
        K = np.load(str(intrin_file))
        if K.shape == (3, 3):
            return {
                "fx": float(K[0, 0]),
                "fy": float(K[1, 1]),
                "cx": float(K[0, 2]),
                "cy": float(K[1, 2]),
            }
    except Exception:
        pass
    return None


def _load_hot3d_intrinsics(cameras_file: Path) -> dict[str, float] | None:
    """HOT3D: cameras.json 中 214-1 的 calibration.projection_params（FISHEYE624 模型）。
    FISHEYE624 参数布局：[f, cx, cy, k0, k1, ...]
    """
    if not cameras_file.exists():
        return None
    try:
        with open(cameras_file) as f:
            data = json.load(f)
        cam = data.get("214-1", {})
        cal = cam.get("calibration", {})
        pp = cal.get("projection_params")
        if pp and len(pp) >= 3:
            # FISHEYE624: params[0]=f, params[1]=cx, params[2]=cy
            f = float(pp[0])
            cx = float(pp[1])
            cy = float(pp[2])
            return {"fx": f, "fy": f, "cx": cx, "cy": cy}
    except Exception:
        pass
    return None


def _load_taco_intrinsics(intrinsic_file: Path) -> dict[str, float] | None:
    """TACO: egocentric_intrinsic.txt 3x3 矩阵"""
    if not intrinsic_file.exists():
        return None
    try:
        lines = intrinsic_file.read_text().strip().split("\n")
        rows = []
        for line in lines[:3]:
            vals = [float(x) for x in line.split()]
            rows.append(vals[:3])
        K = np.array(rows)
        return {
            "fx": float(K[0, 0]),
            "fy": float(K[1, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
        }
    except Exception:
        return None


def _compute_output_intrinsics(
    w: int, h: int, fx: float, fy: float, cx: float, cy: float
) -> dict[str, float]:
    """中心裁剪 + resize 到 224 后的内参"""
    side = min(w, h)
    scale = TARGET_SIZE / side
    return {
        "fx": fx * scale,
        "fy": fy * scale,
        "cx": 112.0,
        "cy": 112.0,
    }


def collect_arctic(data_root: Path) -> list[dict[str, Any]]:
    records_raw = _load_arctic_intrinsics(data_root)
    if not records_raw:
        return []
    seen: set[tuple[int, int]] = set()
    result: list[dict[str, Any]] = []
    for r in records_raw:
        w, h = r["W"], r["H"]
        out = _compute_output_intrinsics(w, h, r["fx"], r["fy"], r["fx"], r["fy"])
        result.append({
            "dataset": "ARCTIC",
            "W": w,
            "H": h,
            "fx": r["fx"],
            "fy": r["fy"],
            "fx_out": out["fx"],
            "fy_out": out["fy"],
        })
        seen.add((w, h))
        if len(result) >= 20:
            break
    return result


def collect_dexycb(data_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    base = data_root / "DexYCB"
    if not base.exists():
        return records
    count = 0
    for subj in sorted(base.iterdir())[:3]:
        if not subj.is_dir() or not subj.name.startswith("202"):
            continue
        for seq in sorted(subj.iterdir())[:3]:
            if not seq.is_dir():
                continue
            meta_file = seq / "meta.yml"
            if not meta_file.exists():
                continue
            with open(meta_file) as f:
                meta = yaml.full_load(f)
            serials = meta.get("serials", [])
            for serial in serials[:2]:
                cam_dir = seq / serial
                if not cam_dir.exists():
                    continue
                img_file = cam_dir / "color_000000.jpg"
                if not img_file.exists():
                    img_file = cam_dir / "color_000000.png"
                if not img_file.exists():
                    continue
                res = _get_resolution_image(img_file)
                if res is None:
                    res = (640, 480)
                w, h = res
                intr = _load_dexycb_intrinsics(data_root, serial)
                if intr is None:
                    intr = {"fx": 615.0, "fy": 615.0, "cx": w / 2, "cy": h / 2}
                out_intr = _compute_output_intrinsics(w, h, intr["fx"], intr["fy"], intr["cx"], intr["cy"])
                records.append({
                    "dataset": "DexYCB",
                    "W": w,
                    "H": h,
                    "fx": intr["fx"],
                    "fy": intr["fy"],
                    "fx_out": out_intr["fx"],
                    "fy_out": out_intr["fy"],
                })
                count += 1
                if count >= 10:
                    return records
    return records


def collect_h2o(data_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    base: Path | None = None
    for base_candidate in [data_root / "H2O" / "H2O", data_root / "H2O", data_root / "h2odataset-main"]:
        if base_candidate.exists():
            base = base_candidate
            break
    if base is None:
        return records
    count = 0
    for subj in sorted(base.iterdir()):
        if not subj.is_dir() or "ego" not in subj.name:
            continue
        for stype in sorted(subj.iterdir()):
            if not stype.is_dir():
                continue
            for seq_id in sorted(stype.iterdir()):
                if not seq_id.is_dir():
                    continue
                cam4 = seq_id / "cam4"
                if not cam4.exists():
                    continue
                rgb_dir = cam4 / "rgb"
                intr_file = cam4 / "cam_intrinsics.txt"
                if not rgb_dir.exists():
                    continue
                imgs = sorted(rgb_dir.glob("*.jpg")) or sorted(rgb_dir.glob("*.png"))
                if not imgs:
                    continue
                res = _get_resolution_image(imgs[0])
                if res is None:
                    continue
                w, h = res
                intr = _load_h2o_intrinsics(intr_file)
                if intr is None:
                    intr = {"fx": 500.0, "fy": 500.0, "cx": w / 2, "cy": h / 2}
                out_intr = _compute_output_intrinsics(w, h, intr["fx"], intr["fy"], intr["cx"], intr["cy"])
                records.append({
                    "dataset": "H2O",
                    "W": w,
                    "H": h,
                    "fx": intr["fx"],
                    "fy": intr["fy"],
                    "fx_out": out_intr["fx"],
                    "fy_out": out_intr["fy"],
                })
                count += 1
                if count >= 10:
                    return records
    return records


def collect_hoi4d(data_root: Path) -> list[dict[str, Any]]:
    """HOI4D: 内参来自 camera_params/{ZY_subject_id}/intrin.npy，视频在 HOI4D_release/{ZY_id}/..."""
    records: list[dict[str, Any]] = []
    release = data_root / "HOI4D" / "HOI4D_release"
    if not release.exists():
        return records
    count = 0
    for subj_dir in sorted(release.iterdir())[:3]:
        if not subj_dir.is_dir():
            continue
        subj_id = subj_dir.name  # e.g. ZY20210800001
        # 加载该 subject 的内参
        intr = _load_hoi4d_intrinsics(data_root, subj_id)
        # 找到该 subject 下第一个视频
        for video_path in subj_dir.rglob("align_rgb/image.mp4"):
            res = _get_resolution_video(video_path)
            if res is None:
                continue
            w, h = res
            if intr is None:
                intr_use = {"fx": 500.0, "fy": 500.0, "cx": w / 2, "cy": h / 2}
            else:
                intr_use = intr
            out_intr = _compute_output_intrinsics(w, h, intr_use["fx"], intr_use["fy"], intr_use["cx"], intr_use["cy"])
            records.append({
                "dataset": "HOI4D",
                "W": w,
                "H": h,
                "fx": intr_use["fx"],
                "fy": intr_use["fy"],
                "fx_out": out_intr["fx"],
                "fy_out": out_intr["fy"],
            })
            count += 1
            if count >= 10:
                return records
            break  # 每个 subject 只取一个视频
    return records


def collect_hot3d(data_root: Path) -> list[dict[str, Any]]:
    """HOT3D: 内参来自 cameras.json 的 calibration.projection_params（FISHEYE624）"""
    records: list[dict[str, Any]] = []
    split_dir = data_root / "HOT3D_Aria" / "train_aria"
    if not split_dir.exists():
        split_dir = data_root / "HOT3D_Aria" / "test_aria"
    if not split_dir.exists():
        return records
    count = 0
    for clip_dir in sorted(split_dir.iterdir())[:10]:
        if not clip_dir.is_dir() or not clip_dir.name.startswith("clip-"):
            continue
        # 优先使用 214-1 彩色相机图像
        imgs = sorted(clip_dir.glob("*.image_214-1.jpg"))
        if not imgs:
            imgs = sorted(clip_dir.glob("*.image_214-2.jpg"))
        if not imgs:
            imgs = sorted(clip_dir.glob("*.image_*.jpg"))
        if not imgs:
            continue
        res = _get_resolution_image(imgs[0])
        if res is None:
            continue
        w, h = res
        # 找对应的 cameras.json
        cam_file: Path | None = None
        for cf in sorted(clip_dir.glob("*.cameras.json")):
            cam_file = cf
            break
        intr = _load_hot3d_intrinsics(cam_file) if cam_file is not None else None
        if intr is None:
            intr = {"fx": 610.0, "fy": 610.0, "cx": w / 2, "cy": h / 2}
        out_intr = _compute_output_intrinsics(w, h, intr["fx"], intr["fy"], intr["cx"], intr["cy"])
        records.append({
            "dataset": "HOT3D",
            "W": w,
            "H": h,
            "fx": intr["fx"],
            "fy": intr["fy"],
            "fx_out": out_intr["fx"],
            "fy_out": out_intr["fy"],
        })
        count += 1
        if count >= 10:
            break
    return records


def collect_taco(data_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    hand_dir = data_root / "TACO" / "Hand_Poses"
    video_dir = data_root / "TACO" / "Egocentric_RGB_Videos"
    cam_dir = data_root / "TACO" / "Egocentric_Camera_Parameters"
    if not hand_dir.exists() or not video_dir.exists():
        return records
    count = 0
    for trip in sorted(hand_dir.iterdir())[:5]:
        if not trip.is_dir():
            continue
        for seq in sorted(trip.iterdir())[:2]:
            if not seq.is_dir():
                continue
            video_file = video_dir / trip.name / seq.name / "color.mp4"
            intrinsic_file = cam_dir / trip.name / seq.name / "egocentric_intrinsic.txt" if cam_dir.exists() else None
            if not video_file.exists():
                continue
            res = _get_resolution_video(video_file)
            if res is None:
                continue
            w, h = res
            intr = _load_taco_intrinsics(intrinsic_file) if intrinsic_file is not None else None
            if intr is None:
                intr = {"fx": 500.0, "fy": 500.0, "cx": w / 2, "cy": h / 2}
            out_intr = _compute_output_intrinsics(w, h, intr["fx"], intr["fy"], intr["cx"], intr["cy"])
            records.append({
                "dataset": "TACO",
                "W": w,
                "H": h,
                "fx": intr["fx"],
                "fy": intr["fy"],
                "fx_out": out_intr["fx"],
                "fy_out": out_intr["fy"],
            })
            count += 1
            if count >= 10:
                return records
    return records


def aggregate_and_print(records: list[dict[str, Any]]) -> None:
    by_ds: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        ds = r["dataset"]
        if ds not in by_ds:
            by_ds[ds] = []
        by_ds[ds].append(r)

    print("\n" + "=" * 100)
    print("原始数据集分辨率与内参统计（转换后统一 224×224，中心裁剪 + resize）")
    print("=" * 100)
    print(f"\n转换公式: fx_out = fx_src × (224 / min(W,H)), fy_out = fy_src × (224 / min(W,H)), cx=cy=112")
    print()

    all_rows = []
    for ds_name in ["ARCTIC", "DexYCB", "H2O", "HOI4D", "HOT3D", "TACO"]:
        rows = by_ds.get(ds_name, [])
        if not rows:
            print(f"{ds_name}: 无数据或路径不存在")
            continue
        res_set = set((r["W"], r["H"]) for r in rows)
        fx_vals = [r["fx"] for r in rows]
        fy_vals = [r["fy"] for r in rows]
        fx_out_vals = [r["fx_out"] for r in rows]
        fy_out_vals = [r["fy_out"] for r in rows]
        res_str = ", ".join(f"{w}×{h}" for w, h in sorted(res_set))
        fx_min, fx_max = min(fx_vals), max(fx_vals)
        fy_min, fy_max = min(fy_vals), max(fy_vals)
        fx_out_min, fx_out_max = min(fx_out_vals), max(fx_out_vals)
        fy_out_min, fy_out_max = min(fy_out_vals), max(fy_out_vals)
        fx_out_avg = float(np.mean(fx_out_vals))
        fy_out_avg = float(np.mean(fy_out_vals))
        print(f"{ds_name}:")
        print(f"  原始分辨率: {res_str}")
        print(f"  原始 fx: {fx_min:.1f} ~ {fx_max:.1f},  fy: {fy_min:.1f} ~ {fy_max:.1f}")
        print(f"  转换后(224×224) fx: {fx_out_min:.1f} ~ {fx_out_max:.1f},  fy: {fy_out_min:.1f} ~ {fy_out_max:.1f}")
        print(f"  建议 fixed_focal_length (取平均): fx={fx_out_avg:.1f}, fy={fy_out_avg:.1f}")
        all_rows.append({
            "dataset": ds_name,
            "resolutions": res_str,
            "fx_range": f"{fx_min:.1f}~{fx_max:.1f}",
            "fy_range": f"{fy_min:.1f}~{fy_max:.1f}",
            "fx_out_avg": round(fx_out_avg, 1),
            "fy_out_avg": round(fy_out_avg, 1),
        })
        print()

    print("=" * 100)
    print("建议配置 fixed_focal_length_by_dataset:")
    print("=" * 100)
    for r in all_rows:
        print(f"  {r['dataset']}: fx={r['fx_out_avg']:.1f}, fy={r['fy_out_avg']:.1f}")
    print()


def main() -> None:
    data_root = DATA_ROOT
    if len(sys.argv) > 1:
        data_root = Path(sys.argv[1])
    if not data_root.exists():
        print(f"数据根目录不存在: {data_root}")
        sys.exit(1)
    print(f"数据根目录: {data_root}")

    all_records: list[dict[str, Any]] = []
    all_records.extend(collect_arctic(data_root))
    all_records.extend(collect_dexycb(data_root))
    all_records.extend(collect_h2o(data_root))
    all_records.extend(collect_hoi4d(data_root))
    all_records.extend(collect_hot3d(data_root))
    all_records.extend(collect_taco(data_root))

    if not all_records:
        print("未采集到任何数据，请检查数据路径")
        sys.exit(1)

    aggregate_and_print(all_records)


if __name__ == "__main__":
    main()
