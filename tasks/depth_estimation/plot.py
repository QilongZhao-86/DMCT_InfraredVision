#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Select top-K qualitative depth-estimation cases, colorize prediction maps, and package results.

What it does:
1. Read predicted depth maps from multiple methods under results/<method>/<id>_pred.npy|png
2. Match them with GT depth maps and input images
3. Compute per-image metrics for each method
4. Rank images by:
   - Ours absolute quality
   - Ours margin over other baselines
5. Export top-K cases into grouped folders:
   output_dir/
     top10_cases/
       000123/
         input.png
         gt_color.png
         Ours_color.png
         panel_main.png
         panel_all_methods.png
         raw/
           gt.npy
           Ours_pred.npy
           ...
     metrics_summary.csv
     per_case_metrics.csv
     top10_cases.zip

Usage example:
python select_best_depth_cases.py \
  --results_root ./results \
  --gt_dir ./data/ms2thermal/proj_depth/_2021-08-13-22-36-41_val/nir/depth_filtered_myrefine \
  --input_dir ./data/ms2thermal/sync_data/_2021-08-13-22-36-41_val/nir/img_left \
  --output_dir ./analysis_top10 \
  --topk 10
"""

import argparse
import csv
import json
import math
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------
# IO utilities
# ---------------------------
IMG_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]
PRED_SUFFIX = "_pred"


def mkdir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def load_image_any(path: Path):
    img = Image.open(path)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    return img


def find_input_path(input_dir: Path, stem: str):
    for ext in IMG_EXTS:
        p = input_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def find_gt_path(gt_dir: Path, stem: str):
    # Prefer npy GT if available, otherwise image
    npy = gt_dir / f"{stem}.npy"
    if npy.exists():
        return npy
    for ext in IMG_EXTS:
        p = gt_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def load_depth(path: Path):
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr.squeeze()
        return arr
    img = Image.open(path)
    arr = np.array(img)
    if arr.ndim == 3:
        # if GT is encoded RGB, fallback to grayscale
        arr = np.mean(arr.astype(np.float32), axis=2)
    return arr.astype(np.float32)


# ---------------------------
# Depth normalization / metrics
# ---------------------------
def robust_valid_mask(arr):
    arr = np.asarray(arr, dtype=np.float32)
    mask = np.isfinite(arr)
    # often depth GT invalid values may be <= 0
    mask &= (arr > 0)
    return mask


def robust_minmax(arr, valid_mask=None, lower=2.0, upper=98.0):
    arr = np.asarray(arr, dtype=np.float32)
    if valid_mask is None:
        valid_mask = np.isfinite(arr)
    vals = arr[valid_mask]
    if vals.size == 0:
        return np.zeros_like(arr, dtype=np.float32), (0.0, 1.0)
    lo = np.percentile(vals, lower)
    hi = np.percentile(vals, upper)
    if not np.isfinite(lo):
        lo = float(np.min(vals))
    if not np.isfinite(hi):
        hi = float(np.max(vals))
    if hi <= lo:
        hi = lo + 1e-6
    out = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    out[~np.isfinite(arr)] = 0.0
    return out.astype(np.float32), (float(lo), float(hi))


def colorize_depth(depth, valid_mask=None, cmap="turbo", invert=False):
    norm, _ = robust_minmax(depth, valid_mask=valid_mask)
    if invert:
        norm = 1.0 - norm
    cm = plt.get_cmap(cmap)
    rgb = cm(norm)[..., :3]
    rgb = (rgb * 255.0).astype(np.uint8)
    if valid_mask is not None:
        rgb[~valid_mask] = 0
    return rgb


def normalize_prediction_to_gt(pred, gt, mask):
    """
    Align prediction scale to GT using least-squares affine fit on valid pixels:
        pred_aligned = a * pred + b
    """
    pred = np.asarray(pred, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    if mask.sum() < 16:
        return pred.copy()

    x = pred[mask].reshape(-1)
    y = gt[mask].reshape(-1)

    mx = x.mean()
    my = y.mean()
    vx = np.mean((x - mx) ** 2)
    if vx < 1e-12:
        a = 1.0
        b = my - mx
    else:
        a = np.mean((x - mx) * (y - my)) / vx
        b = my - a * mx
    aligned = a * pred + b
    return aligned.astype(np.float32)


def compute_metrics(pred, gt, mask):
    if mask.sum() == 0:
        return {
            "mae": np.nan,
            "rmse": np.nan,
            "abs_rel": np.nan,
            "delta1": np.nan,
            "silog": np.nan,
        }

    p = pred[mask].astype(np.float64)
    g = gt[mask].astype(np.float64)

    mae = np.mean(np.abs(p - g))
    rmse = np.sqrt(np.mean((p - g) ** 2))

    g_safe = np.clip(g, 1e-6, None)
    p_safe = np.clip(p, 1e-6, None)
    abs_rel = np.mean(np.abs(p - g) / g_safe)

    ratio = np.maximum(g_safe / p_safe, p_safe / g_safe)
    delta1 = np.mean(ratio < 1.25)

    d = np.log(p_safe) - np.log(g_safe)
    silog = np.sqrt(max(np.mean(d ** 2) - (np.mean(d) ** 2), 0.0)) * 100.0

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "abs_rel": float(abs_rel),
        "delta1": float(delta1),
        "silog": float(silog),
    }


def quality_score(metrics):
    """
    Higher is better.
    """
    if any(not np.isfinite(v) for v in metrics.values()):
        return -1e9
    return (
        -1.0 * metrics["mae"]
        -0.8 * metrics["rmse"]
        -2.0 * metrics["abs_rel"]
        +2.0 * metrics["delta1"]
        -0.05 * metrics["silog"]
    )


# ---------------------------
# Visualization
# ---------------------------
def add_title_bar(img: Image.Image, title: str, bar_h=30):
    img = img.convert("RGB")
    w, h = img.size
    canvas = Image.new("RGB", (w, h + bar_h), (255, 255, 255))
    canvas.paste(img, (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), title, fill=(0, 0, 0))
    return canvas


def make_grid(images, cols=2, bg=(255, 255, 255), pad=8):
    if not images:
        return Image.new("RGB", (100, 100), bg)
    widths = [im.size[0] for im in images]
    heights = [im.size[1] for im in images]
    cell_w = max(widths)
    cell_h = max(heights)
    rows = math.ceil(len(images) / cols)
    grid = Image.new(
        "RGB",
        (cols * cell_w + (cols + 1) * pad, rows * cell_h + (rows + 1) * pad),
        bg,
    )
    for idx, im in enumerate(images):
        r = idx // cols
        c = idx % cols
        x = pad + c * (cell_w + pad)
        y = pad + r * (cell_h + pad)
        if im.size != (cell_w, cell_h):
            canvas = Image.new("RGB", (cell_w, cell_h), bg)
            px = (cell_w - im.size[0]) // 2
            py = (cell_h - im.size[1]) // 2
            canvas.paste(im, (px, py))
            im = canvas
        grid.paste(im, (x, y))
    return grid


def save_depth_color_png(depth_arr, out_path, valid_mask=None, cmap="turbo", invert=False):
    rgb = colorize_depth(depth_arr, valid_mask=valid_mask, cmap=cmap, invert=invert)
    Image.fromarray(rgb).save(out_path)


# ---------------------------
# Main logic
# ---------------------------
def collect_methods(results_root: Path):
    methods = []
    for p in sorted(results_root.iterdir()):
        if p.is_dir():
            methods.append(p.name)
    return methods


def collect_case_ids(results_root: Path, methods):
    common = None
    per_method = {}
    for m in methods:
        ids = set()
        mp = results_root / m
        for f in mp.iterdir():
            if f.is_file() and f.name.endswith("_pred.npy"):
                ids.add(f.name.replace("_pred.npy", ""))
            elif f.is_file() and f.name.endswith("_pred.png"):
                ids.add(f.name.replace("_pred.png", ""))
        per_method[m] = ids
        common = ids if common is None else (common & ids)
    return sorted(common), per_method


def zscore_safe(arr):
    arr = np.asarray(arr, dtype=np.float64)
    valid = np.isfinite(arr)
    out = np.zeros_like(arr, dtype=np.float64)
    if valid.sum() <= 1:
        return out
    mu = arr[valid].mean()
    sd = arr[valid].std()
    if sd < 1e-12:
        return out
    out[valid] = (arr[valid] - mu) / sd
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", type=str, required=True)
    parser.add_argument("--gt_dir", type=str, required=True)
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--ours_name", type=str, default="Ours")
    parser.add_argument("--main_cmap", type=str, default="turbo")
    parser.add_argument("--invert_colormap", action="store_true")
    args = parser.parse_args()

    results_root = Path(args.results_root)
    gt_dir = Path(args.gt_dir)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    cases_dir = output_dir / "top10_cases"
    raw_dir = output_dir / "raw_cache"

    mkdir(output_dir)
    mkdir(cases_dir)
    mkdir(raw_dir)

    methods = collect_methods(results_root)
    if args.ours_name not in methods:
        raise ValueError(f"Cannot find ours_name={args.ours_name}. Available methods: {methods}")

    case_ids, per_method = collect_case_ids(results_root, methods)
    if not case_ids:
        raise RuntimeError("No common case ids found across methods.")

    all_rows = []
    valid_case_ids = []

    print(f"[INFO] methods: {methods}")
    print(f"[INFO] common case count: {len(case_ids)}")

    # -------- evaluate all cases --------
    for stem in case_ids:
        gt_path = find_gt_path(gt_dir, stem)
        inp_path = find_input_path(input_dir, stem)
        if gt_path is None or inp_path is None:
            continue

        gt = load_depth(gt_path)
        gt_mask = robust_valid_mask(gt)

        row = {
            "case_id": stem,
            "gt_path": str(gt_path),
            "input_path": str(inp_path),
        }
        ok = True

        ours_metrics = None
        method_scores = {}

        for m in methods:
            pred_npy = results_root / m / f"{stem}_pred.npy"
            pred_png = results_root / m / f"{stem}_pred.png"
            pred_path = pred_npy if pred_npy.exists() else pred_png
            if not pred_path.exists():
                ok = False
                break
            pred = load_depth(pred_path)
            pred = normalize_prediction_to_gt(pred, gt, gt_mask)
            metrics = compute_metrics(pred, gt, gt_mask)
            score = quality_score(metrics)
            method_scores[m] = score

            for k, v in metrics.items():
                row[f"{m}_{k}"] = v
            row[f"{m}_score"] = score
            row[f"{m}_pred_path"] = str(pred_path)

            if m == args.ours_name:
                ours_metrics = metrics

        if not ok or ours_metrics is None:
            continue

        # margin vs best baseline
        baseline_scores = [v for k, v in method_scores.items() if k != args.ours_name and np.isfinite(v)]
        if baseline_scores:
            row["ours_margin_vs_best_baseline"] = method_scores[args.ours_name] - max(baseline_scores)
        else:
            row["ours_margin_vs_best_baseline"] = np.nan
        row["ours_quality_score"] = method_scores[args.ours_name]

        all_rows.append(row)
        valid_case_ids.append(stem)

    if not all_rows:
        raise RuntimeError("No valid matched cases found after checking GT/input.")

    # -------- global ranking --------
    ours_quality = np.array([r["ours_quality_score"] for r in all_rows], dtype=np.float64)
    ours_margin = np.array([r["ours_margin_vs_best_baseline"] for r in all_rows], dtype=np.float64)
    ours_mae = np.array([r[f"{args.ours_name}_mae"] for r in all_rows], dtype=np.float64)
    ours_rmse = np.array([r[f"{args.ours_name}_rmse"] for r in all_rows], dtype=np.float64)
    ours_delta1 = np.array([r[f"{args.ours_name}_delta1"] for r in all_rows], dtype=np.float64)

    rank_score = (
        1.2 * zscore_safe(ours_quality)
        + 1.0 * zscore_safe(ours_margin)
        - 0.8 * zscore_safe(ours_mae)
        - 0.8 * zscore_safe(ours_rmse)
        + 0.6 * zscore_safe(ours_delta1)
    )

    for r, s in zip(all_rows, rank_score):
        r["final_rank_score"] = float(s)

    all_rows = sorted(all_rows, key=lambda x: x["final_rank_score"], reverse=True)
    top_rows = all_rows[: args.topk]

    # -------- export summary csv --------
    summary_csv = output_dir / "per_case_metrics.csv"
    fieldnames = sorted({k for r in all_rows for k in r.keys()})
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_rows:
            writer.writerow(r)

    # method average summary
    ms_rows = []
    for m in methods:
        rec = {"method": m}
        for met in ["mae", "rmse", "abs_rel", "delta1", "silog", "score"]:
            vals = [r.get(f"{m}_{met}", np.nan) for r in all_rows]
            vals = np.array(vals, dtype=np.float64)
            rec[met] = float(np.nanmean(vals))
        ms_rows.append(rec)

    ms_csv = output_dir / "metrics_summary.csv"
    with open(ms_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "mae", "rmse", "abs_rel", "delta1", "silog", "score"])
        writer.writeheader()
        for r in sorted(ms_rows, key=lambda x: x["score"], reverse=True):
            writer.writerow(r)

    # -------- export top-k panels --------
    for rank_idx, row in enumerate(top_rows, start=1):
        stem = row["case_id"]
        case_dir = cases_dir / f"{rank_idx:02d}_{stem}"
        mkdir(case_dir)
        mkdir(case_dir / "raw")

        gt = load_depth(Path(row["gt_path"]))
        gt_mask = robust_valid_mask(gt)
        input_img = load_image_any(Path(row["input_path"]))

        input_img.save(case_dir / "input.png")
        shutil.copy2(row["gt_path"], case_dir / "raw" / Path(row["gt_path"]).name)

        gt_color = Image.fromarray(colorize_depth(gt, valid_mask=gt_mask, cmap=args.main_cmap, invert=args.invert_colormap))
        gt_color.save(case_dir / "gt_color.png")

        # ours
        ours_pred_path = Path(row[f"{args.ours_name}_pred_path"])
        ours_pred = load_depth(ours_pred_path)
        ours_pred_aligned = normalize_prediction_to_gt(ours_pred, gt, gt_mask)
        ours_color = Image.fromarray(colorize_depth(ours_pred_aligned, valid_mask=gt_mask, cmap=args.main_cmap, invert=args.invert_colormap))
        ours_color.save(case_dir / f"{args.ours_name}_color.png")
        shutil.copy2(ours_pred_path, case_dir / "raw" / ours_pred_path.name)

        # main panel: input / GT / Ours
        inp_vis = input_img.convert("RGB")
        gt_vis = gt_color.convert("RGB")
        ours_vis = ours_color.convert("RGB")
        # unify size
        target_size = gt_vis.size
        inp_vis = ImageOps.contain(inp_vis, target_size)
        gt_vis = ImageOps.contain(gt_vis, target_size)
        ours_vis = ImageOps.contain(ours_vis, target_size)

        main_imgs = [
            add_title_bar(inp_vis, "Input"),
            add_title_bar(gt_vis, "GT"),
            add_title_bar(ours_vis, f"{args.ours_name}"),
        ]
        panel_main = make_grid(main_imgs, cols=3)
        panel_main.save(case_dir / "panel_main.png")

        # all methods panel
        all_imgs = [add_title_bar(inp_vis, "Input"), add_title_bar(gt_vis, "GT")]
        for m in methods:
            pred_path = Path(row[f"{m}_pred_path"])
            pred = load_depth(pred_path)
            pred_aligned = normalize_prediction_to_gt(pred, gt, gt_mask)
            pred_rgb = Image.fromarray(colorize_depth(pred_aligned, valid_mask=gt_mask, cmap=args.main_cmap, invert=args.invert_colormap))
            pred_rgb = ImageOps.contain(pred_rgb, target_size)
            title = f"{m} | MAE={row[f'{m}_mae']:.4f}, RMSE={row[f'{m}_rmse']:.4f}"
            all_imgs.append(add_title_bar(pred_rgb, title))
            shutil.copy2(pred_path, case_dir / "raw" / pred_path.name)

        cols = 3 if len(all_imgs) <= 6 else 2
        panel_all = make_grid(all_imgs, cols=cols)
        panel_all.save(case_dir / "panel_all_methods.png")

        # text report for this case
        report = {
            "rank": rank_idx,
            "case_id": stem,
            "final_rank_score": row["final_rank_score"],
            "ours_margin_vs_best_baseline": row["ours_margin_vs_best_baseline"],
            "methods": {},
        }
        for m in methods:
            report["methods"][m] = {
                "mae": row[f"{m}_mae"],
                "rmse": row[f"{m}_rmse"],
                "abs_rel": row[f"{m}_abs_rel"],
                "delta1": row[f"{m}_delta1"],
                "silog": row[f"{m}_silog"],
                "score": row[f"{m}_score"],
                "pred_path": row[f"{m}_pred_path"],
            }
        with open(case_dir / "report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    # -------- zip --------
    zip_path = output_dir / "top10_cases.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in cases_dir.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(output_dir))

    # save simple README
    readme = output_dir / "README.txt"
    readme.write_text(
        f"""Top-{args.topk} cases exported successfully.

Ranking rule:
- Prefer samples where {args.ours_name} has high absolute quality
- Prefer samples where {args.ours_name} beats the strongest baseline by a larger margin

Files:
- per_case_metrics.csv: all sample metrics
- metrics_summary.csv: per-method average metrics
- top10_cases/: grouped qualitative results
- top10_cases.zip: zipped package

Color map:
- {args.main_cmap}
- robust percentile normalization: 2% ~ 98%
""",
        encoding="utf-8",
    )

    print(f"[DONE] Output saved to: {output_dir}")
    print(f"[DONE] Zip saved to: {zip_path}")


if __name__ == "__main__":
    main()
