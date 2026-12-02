import os
import re
import csv
import cv2
import shutil
import argparse
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


DEFAULT_RESULTS_ROOT = "./results"
DEFAULT_GT_DIR = "./data/ms2thermal/proj_depth/_2021-08-13-22-36-41_val/nir/depth_filtered_myrefine"
DEFAULT_INPUT_DIR = "./data/ms2thermal/sync_data/_2021-08-13-22-36-41_val/nir/img_left"
DEFAULT_OUT_DIR = "./best_cases_overlay_with_error_v1"

DEFAULT_METHODS = [
    "DeblurGANv2",
    "fftformer_infer",
    "HM-TIR",
    "MIMO",
    "stripe_former",
    "Ours",
]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def natural_key(s):
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', str(s))]


def load_depth_file(path):
    path = str(path)
    suffix = Path(path).suffix.lower()

    if suffix == ".npy":
        arr = np.load(path)
        return arr.astype(np.float32)

    if suffix in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
        arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError(f"Failed to read image: {path}")
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        return arr.astype(np.float32)

    raise ValueError(f"Unsupported file format: {path}")


def load_input_image(img_path):
    if img_path is None:
        return None

    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return img


def resize_to_match(pred, gt):
    if pred.shape != gt.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
    return pred


def valid_mask_from_gt(gt, min_depth=1e-6, max_depth=None):
    mask = np.isfinite(gt) & (gt > min_depth)
    if max_depth is not None:
        mask = mask & (gt < max_depth)
    return mask


def median_scale_align(pred, gt, mask, eps=1e-8):
    joint_mask = mask & np.isfinite(pred) & np.isfinite(gt)
    pred_valid = pred[joint_mask]
    gt_valid = gt[joint_mask]

    pred_valid = pred_valid[pred_valid > eps]
    gt_valid = gt_valid[gt_valid > eps]

    if pred_valid.size == 0 or gt_valid.size == 0:
        return pred, 1.0

    pred_med = np.median(pred_valid)
    gt_med = np.median(gt_valid)

    if abs(pred_med) < eps:
        return pred, 1.0

    scale = gt_med / pred_med
    return pred * scale, float(scale)


def compute_metrics(pred, gt, mask, eps=1e-8):
    pred = pred.astype(np.float64)
    gt = gt.astype(np.float64)

    joint_mask = mask & np.isfinite(pred) & np.isfinite(gt)
    valid_pixels = int(joint_mask.sum())

    if valid_pixels == 0:
        return {
            "abs_rel": float("inf"),
            "rmse": float("inf"),
            "log10": float("inf"),
            "silog": float("inf"),
            "a1": 0.0,
            "a2": 0.0,
            "a3": 0.0,
            "mae": float("inf"),
            "valid_pixels": 0,
        }

    pred_v = np.clip(pred[joint_mask], eps, None)
    gt_v = np.clip(gt[joint_mask], eps, None)

    diff = pred_v - gt_v
    abs_rel = np.mean(np.abs(diff) / gt_v)
    rmse = np.sqrt(np.mean(diff ** 2))
    log10_err = np.mean(np.abs(np.log10(pred_v) - np.log10(gt_v)))

    log_diff = np.log(pred_v) - np.log(gt_v)
    silog_sq = np.mean(log_diff ** 2) - (np.mean(log_diff) ** 2)
    silog_sq = max(silog_sq, 0.0)
    silog = np.sqrt(silog_sq) * 100.0

    ratio = np.maximum(gt_v / pred_v, pred_v / gt_v)
    a1 = np.mean(ratio < 1.25)
    a2 = np.mean(ratio < 1.25 ** 2)
    a3 = np.mean(ratio < 1.25 ** 3)
    mae = np.mean(np.abs(diff))

    return {
        "abs_rel": float(abs_rel),
        "rmse": float(rmse),
        "log10": float(log10_err),
        "silog": float(silog),
        "a1": float(a1),
        "a2": float(a2),
        "a3": float(a3),
        "mae": float(mae),
        "valid_pixels": valid_pixels,
    }


def get_case_id_from_pred_name(path):
    name = Path(path).stem
    if name.endswith("_pred"):
        return name[:-5]
    return name


def build_file_index(folder):
    folder = Path(folder)
    file_map = {}
    exts = ["*.npy", "*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]
    for ext in exts:
        for p in folder.glob(ext):
            file_map[p.stem] = str(p)
    return file_map


def find_matching_path(case_id, file_map):
    if case_id in file_map:
        return file_map[case_id]

    case_id_nozero = case_id.lstrip("0")
    if case_id_nozero in file_map:
        return file_map[case_id_nozero]

    try:
        cid_int = int(case_id)
        for k, v in file_map.items():
            try:
                if int(k) == cid_int:
                    return v
            except Exception:
                pass
    except Exception:
        pass

    return None


def find_input_for_case(case_id, input_dir):
    input_dir = Path(input_dir)
    for ext in ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]:
        p = input_dir / f"{case_id}.{ext}"
        if p.exists():
            return str(p)

    case_id_nozero = case_id.lstrip("0")
    for ext in ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]:
        p = input_dir / f"{case_id_nozero}.{ext}"
        if p.exists():
            return str(p)

    return None


def colorize_map(arr, vmin=None, vmax=None, cmap="turbo", valid_mask=None, gamma=0.7, blur_ksize=0):
    arr_vis = arr.copy().astype(np.float32)
    arr_vis[~np.isfinite(arr_vis)] = 0

    if valid_mask is None:
        valid_mask = np.isfinite(arr_vis)

    if valid_mask.sum() == 0:
        if vmin is None:
            vmin = 0.0
        if vmax is None:
            vmax = 1.0
    else:
        if vmin is None:
            vmin = np.percentile(arr_vis[valid_mask], 2)
        if vmax is None:
            vmax = np.percentile(arr_vis[valid_mask], 98)

    if abs(vmax - vmin) < 1e-8:
        vmax = vmin + 1.0

    norm = np.clip((arr_vis - vmin) / (vmax - vmin + 1e-8), 0, 1)

    if gamma is not None and gamma > 0 and abs(gamma - 1.0) > 1e-6:
        norm = np.power(norm, gamma)

    if blur_ksize is not None and blur_ksize >= 3 and blur_ksize % 2 == 1:
        norm = cv2.GaussianBlur(norm, (blur_ksize, blur_ksize), 0)

    colored = plt.get_cmap(cmap)(norm)[..., :3]
    return (colored * 255).astype(np.uint8)


def compute_relative_error_map(pred, gt, mask):
    err = np.zeros_like(gt, dtype=np.float32)
    joint_mask = mask & np.isfinite(pred) & np.isfinite(gt)
    err[joint_mask] = np.abs(pred[joint_mask] - gt[joint_mask]) / (gt[joint_mask] + 1e-6)
    return err


def make_overlay(input_img, color_map_rgb, mask=None, alpha=0.75):
    if input_img is None:
        raise ValueError("input_img is None")

    h, w = input_img.shape[:2]
    if color_map_rgb.shape[:2] != (h, w):
        color_map_rgb = cv2.resize(color_map_rgb, (w, h), interpolation=cv2.INTER_LINEAR)

    if mask is None:
        mask = np.ones((h, w), dtype=bool)
    elif mask.shape != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

    inp = input_img.astype(np.float32)
    cm = color_map_rgb.astype(np.float32)

    overlay = inp.copy()
    overlay[mask] = (1.0 - alpha) * inp[mask] + alpha * cm[mask]
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return overlay


def save_rgb(path, rgb_img):
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def select_top_cases(args):
    pred_files = {}
    for method in args.methods:
        method_dir = Path(args.results_root) / method
        if not method_dir.exists():
            print(f"[Warning] method dir not found: {method_dir}")
            continue

        files = sorted(method_dir.glob("*_pred.npy"), key=natural_key)
        if len(files) == 0:
            print(f"[Warning] no *_pred.npy found in {method_dir}")
            continue

        pred_files[method] = files

    if "Ours" not in pred_files:
        raise RuntimeError("Ours not found or has no *_pred.npy files.")

    gt_map = build_file_index(args.gt_dir)
    if len(gt_map) == 0:
        raise RuntimeError(f"No GT files found in {args.gt_dir}")

    ours_files = pred_files["Ours"]
    all_rows = []
    skipped = 0

    for ours_pred_path in ours_files:
        case_id = get_case_id_from_pred_name(ours_pred_path)
        gt_path = find_matching_path(case_id, gt_map)

        if gt_path is None:
            skipped += 1
            continue

        try:
            gt = load_depth_file(gt_path)
            gt = gt / args.gt_scale
        except Exception as e:
            print(f"[Skip] failed to load GT for {case_id}: {e}")
            skipped += 1
            continue

        mask = valid_mask_from_gt(gt, min_depth=args.min_depth, max_depth=args.max_depth)
        if mask.sum() == 0:
            skipped += 1
            continue

        case_metrics = {}
        case_preds = {}
        case_scales = {}
        ok = True

        for method in args.methods:
            pred_path = Path(args.results_root) / method / f"{case_id}_pred.npy"
            if not pred_path.exists():
                ok = False
                break

            try:
                pred = load_depth_file(pred_path)
                pred = resize_to_match(pred, gt)

                if not args.disable_median_align:
                    pred, scale = median_scale_align(pred, gt, mask)
                else:
                    scale = 1.0

                metrics = compute_metrics(pred, gt, mask)
                case_preds[method] = pred
                case_metrics[method] = metrics
                case_scales[method] = scale
            except Exception as e:
                print(f"[Skip] failed on {case_id} - {method}: {e}")
                ok = False
                break

        if not ok:
            skipped += 1
            continue

        abs_sorted = sorted([(m, case_metrics[m]["abs_rel"]) for m in args.methods], key=lambda x: x[1])
        rmse_sorted = sorted([(m, case_metrics[m]["rmse"]) for m in args.methods], key=lambda x: x[1])
        silog_sorted = sorted([(m, case_metrics[m]["silog"]) for m in args.methods], key=lambda x: x[1])

        abs_rank = [m for m, _ in abs_sorted].index("Ours") + 1
        rmse_rank = [m for m, _ in rmse_sorted].index("Ours") + 1
        silog_rank = [m for m, _ in silog_sorted].index("Ours") + 1

        ours_abs = case_metrics["Ours"]["abs_rel"]
        ours_rmse = case_metrics["Ours"]["rmse"]
        ours_silog = case_metrics["Ours"]["silog"]

        baseline_abs = [case_metrics[m]["abs_rel"] for m in args.methods if m != "Ours"]
        baseline_rmse = [case_metrics[m]["rmse"] for m in args.methods if m != "Ours"]
        baseline_silog = [case_metrics[m]["silog"] for m in args.methods if m != "Ours"]

        best_baseline_abs = min(baseline_abs)
        best_baseline_rmse = min(baseline_rmse)
        best_baseline_silog = min(baseline_silog)

        abs_margin = best_baseline_abs - ours_abs
        rmse_margin = best_baseline_rmse - ours_rmse
        silog_margin = best_baseline_silog - ours_silog

        score = (
            5.0 * (abs_rank == 1) +
            4.0 * (rmse_rank == 1) +
            3.0 * (silog_rank == 1) +
            120.0 * abs_margin +
            25.0 * rmse_margin +
            15.0 * silog_margin
        )

        row = {
            "case_id": case_id,
            "gt_path": gt_path,
            "score": score,
            "abs_rank": abs_rank,
            "rmse_rank": rmse_rank,
            "silog_rank": silog_rank,
            "ours_abs_rel": ours_abs,
            "ours_rmse": ours_rmse,
            "ours_silog": ours_silog,
            "ours_a1": case_metrics["Ours"]["a1"],
            "best_baseline_abs_rel": best_baseline_abs,
            "best_baseline_rmse": best_baseline_rmse,
            "best_baseline_silog": best_baseline_silog,
            "abs_margin": abs_margin,
            "rmse_margin": rmse_margin,
            "silog_margin": silog_margin,
            "valid_pixels": int(mask.sum()),
        }

        for m in args.methods:
            row[f"{m}_scale"] = case_scales[m]
            row[f"{m}_abs_rel"] = case_metrics[m]["abs_rel"]
            row[f"{m}_rmse"] = case_metrics[m]["rmse"]
            row[f"{m}_silog"] = case_metrics[m]["silog"]
            row[f"{m}_a1"] = case_metrics[m]["a1"]
            row[f"{m}_mae"] = case_metrics[m]["mae"]

        all_rows.append((row, gt, mask, case_preds, case_metrics))

    print(f"Total valid cases: {len(all_rows)}")
    print(f"Skipped cases: {skipped}")

    if len(all_rows) == 0:
        raise RuntimeError("No valid cases found.")

    all_rows = sorted(all_rows, key=lambda x: x[0]["score"], reverse=True)

    filtered = [
        x for x in all_rows
        if x[0]["abs_rank"] == 1 or x[0]["rmse_rank"] == 1
    ]
    if len(filtered) < args.topk:
        filtered = all_rows

    return filtered[:args.topk]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", type=str, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--gt_dir", type=str, default=DEFAULT_GT_DIR)
    parser.add_argument("--input_dir", type=str, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--gt_scale", type=float, default=1000.0, help="divide GT by this value, e.g. 1000 for mm->m")
    parser.add_argument("--disable_median_align", action="store_true")
    parser.add_argument("--min_depth", type=float, default=1e-6)
    parser.add_argument("--max_depth", type=float, default=None)

    # 调大透明度，让 overlay 更明显
    parser.add_argument("--depth_alpha", type=float, default=0.75)
    parser.add_argument("--error_alpha", type=float, default=0.80)

    # 改更平滑的 colormap
    parser.add_argument("--depth_cmap", type=str, default="turbo")
    parser.add_argument("--error_cmap", type=str, default="viridis")

    # 可视化增强参数
    parser.add_argument("--depth_gamma", type=float, default=0.7)
    parser.add_argument("--error_gamma", type=float, default=0.7)
    parser.add_argument("--depth_blur_ksize", type=int, default=5)
    parser.add_argument("--error_blur_ksize", type=int, default=5)

    # mask 膨胀，让覆盖区域别只像点
    parser.add_argument("--mask_dilate_kernel", type=int, default=9)

    # 是否整图叠加。默认 False，更适合论文图；想更明显可设 True
    parser.add_argument("--full_overlay", action="store_true")

    args = parser.parse_args()

    ensure_dir(args.out_dir)

    top_cases = select_top_cases(args)

    csv_path = os.path.join(args.out_dir, "top_cases_summary.csv")
    fieldnames = list(top_cases[0][0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row, _, _, _, _ in top_cases:
            writer.writerow(row)

    for rank_idx, (row, gt, mask, case_preds, case_metrics) in enumerate(top_cases, start=1):
        case_id = row["case_id"]
        case_dir = os.path.join(args.out_dir, f"rank_{rank_idx:02d}_{case_id}")
        ensure_dir(case_dir)

        input_path = find_input_for_case(case_id, args.input_dir)
        input_img = load_input_image(input_path)

        if input_img is None:
            print(f"[Skip Overlay] input not found for {case_id}")
            continue

        h, w = input_img.shape[:2]

        gt_resized = gt
        mask_resized = mask
        if gt.shape != (h, w):
            gt_resized = cv2.resize(gt, (w, h), interpolation=cv2.INTER_LINEAR)
            mask_resized = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

        # 可视化用 mask：膨胀一下，避免只显示成零散点
        k = max(1, int(args.mask_dilate_kernel))
        if k % 2 == 0:
            k += 1
        kernel = np.ones((k, k), np.uint8)
        mask_vis = cv2.dilate(mask_resized.astype(np.uint8), kernel, iterations=1).astype(bool)

        overlay_mask = None if args.full_overlay else mask_vis

        # 统一一组的 depth 显示范围
        depth_vals = []
        all_depth_maps = [gt_resized]
        for m in args.methods:
            pred = case_preds[m]
            if pred.shape != (h, w):
                pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
            all_depth_maps.append(pred)

        for arr in all_depth_maps:
            valid = np.isfinite(arr) & (arr > 0)
            if valid.sum() > 0:
                depth_vals.append(arr[valid])

        if len(depth_vals) == 0:
            depth_vmin, depth_vmax = 0.0, 1.0
        else:
            depth_vals = np.concatenate(depth_vals, axis=0)
            depth_vmin, depth_vmax = np.percentile(depth_vals, [2, 98])

        # 统一一组的 error 显示范围
        error_vals = []
        gt_zero_err = np.zeros_like(gt_resized, dtype=np.float32)
        for m in args.methods:
            pred = case_preds[m]
            if pred.shape != (h, w):
                pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
            err = compute_relative_error_map(pred, gt_resized, mask_resized)
            valid = mask_resized & np.isfinite(err)
            if valid.sum() > 0:
                error_vals.append(err[valid])

        if len(error_vals) == 0:
            error_vmin, error_vmax = 0.0, 1.0
        else:
            error_vals = np.concatenate(error_vals, axis=0)
            error_vmin = 0.0
            error_vmax = np.percentile(error_vals, 95)
            error_vmax = max(error_vmax, 1e-6)

        # 保存 input
        save_rgb(os.path.join(case_dir, "input.png"), input_img)

        # GT depth color
        gt_depth_color = colorize_map(
            gt_resized,
            vmin=depth_vmin,
            vmax=depth_vmax,
            cmap=args.depth_cmap,
            valid_mask=mask_resized,
            gamma=args.depth_gamma,
            blur_ksize=args.depth_blur_ksize
        )

        gt_depth_overlay = make_overlay(
            input_img=input_img,
            color_map_rgb=gt_depth_color,
            mask=overlay_mask,
            alpha=args.depth_alpha
        )
        save_rgb(os.path.join(case_dir, "GT_depth_overlay.png"), gt_depth_overlay)

        # GT raw colormap
        save_rgb(os.path.join(case_dir, "GT_colormap.png"), gt_depth_color)

        # GT error overlay（全0）
        gt_error_color = colorize_map(
            gt_zero_err,
            vmin=error_vmin,
            vmax=error_vmax,
            cmap=args.error_cmap,
            valid_mask=mask_resized,
            gamma=args.error_gamma,
            blur_ksize=args.error_blur_ksize
        )
        gt_error_overlay = make_overlay(
            input_img=input_img,
            color_map_rgb=gt_error_color,
            mask=overlay_mask,
            alpha=args.error_alpha
        )
        save_rgb(os.path.join(case_dir, "GT_error_overlay.png"), gt_error_overlay)

        # 各方法保存 depth + error overlay
        for method in args.methods:
            pred = case_preds[method]
            if pred.shape != (h, w):
                pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)

            # depth overlay
            pred_depth_color = colorize_map(
                pred,
                vmin=depth_vmin,
                vmax=depth_vmax,
                cmap=args.depth_cmap,
                valid_mask=mask_resized,
                gamma=args.depth_gamma,
                blur_ksize=args.depth_blur_ksize
            )
            pred_depth_overlay = make_overlay(
                input_img=input_img,
                color_map_rgb=pred_depth_color,
                mask=overlay_mask,
                alpha=args.depth_alpha
            )
            save_rgb(os.path.join(case_dir, f"{method}_depth_overlay.png"), pred_depth_overlay)

            # error overlay
            pred_err = compute_relative_error_map(pred, gt_resized, mask_resized)
            pred_error_color = colorize_map(
                pred_err,
                vmin=error_vmin,
                vmax=error_vmax,
                cmap=args.error_cmap,
                valid_mask=mask_resized,
                gamma=args.error_gamma,
                blur_ksize=args.error_blur_ksize
            )
            pred_error_overlay = make_overlay(
                input_img=input_img,
                color_map_rgb=pred_error_color,
                mask=overlay_mask,
                alpha=args.error_alpha
            )
            save_rgb(os.path.join(case_dir, f"{method}_error_overlay.png"), pred_error_overlay)

        # 保存指标
        txt_path = os.path.join(case_dir, "metrics.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"case_id: {case_id}\n")
            f.write(f"input: {input_path}\n")
            f.write(f"gt: {row['gt_path']}\n\n")
            for method in args.methods:
                mm = case_metrics[method]
                f.write(f"[{method}]\n")
                f.write(f"abs_rel = {mm['abs_rel']:.6f}\n")
                f.write(f"rmse    = {mm['rmse']:.6f}\n")
                f.write(f"silog   = {mm['silog']:.6f}\n")
                f.write(f"a1      = {mm['a1']:.6f}\n")
                f.write(f"mae     = {mm['mae']:.6f}\n\n")

        gt_src = Path(row["gt_path"])
        if gt_src.exists():
            shutil.copy2(gt_src, os.path.join(case_dir, gt_src.name))

        if input_path is not None and Path(input_path).exists():
            shutil.copy2(input_path, os.path.join(case_dir, Path(input_path).name))

        for method in args.methods:
            pred_npy = Path(args.results_root) / method / f"{case_id}_pred.npy"
            pred_png = Path(args.results_root) / method / f"{case_id}_pred.png"
            if pred_npy.exists():
                shutil.copy2(pred_npy, os.path.join(case_dir, f"{method}_{pred_npy.name}"))
            if pred_png.exists():
                shutil.copy2(pred_png, os.path.join(case_dir, f"{method}_{pred_png.name}"))

    print("Done.")
    print(f"Output dir: {args.out_dir}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()