# import json
# import re
# from pathlib import Path
# from collections import defaultdict
# import numpy as np
# from PIL import Image

# # =========================
# # 1. 配置
# # =========================
# ROOT = Path(".")

# GT_DIR = ROOT / "data/segmif/ann_dir/val"
# STRIPE_ROOT = ROOT / "test_data_stripe"

# TASKS = ["mild", "moderate", "severe"]
# METHODS = ["ASCNet", "GF", "HM-TIR", "LRSID", "WFAF", "Ours"]

# IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# TOPK = 2
# OUT_JSON = ROOT / "topk_case_summary_stripe.json"

# # =========================
# # 2. palette / label_map
# # =========================
# PALETTE = np.array([
#     [0, 0, 0],
#     [64, 0, 128],
#     [64, 64, 0],
#     [0, 128, 192],
#     [0, 0, 192],
#     [128, 128, 0],
#     [64, 64, 128],
#     [192, 128, 128],
#     [192, 64, 0],
#     [255, 0, 0],
#     [0, 255, 0],
#     [0, 0, 255],
#     [255, 255, 0],
#     [255, 0, 255],
#     [0, 255, 255],
# ], dtype=np.uint8)

# LABEL_MAP = {i: i for i in range(15)}
# NUM_CLASSES = 15
# IGNORE_INDEX = 255

# COLOR_TO_LABEL = {}
# for src_idx, dst_idx in LABEL_MAP.items():
#     r, g, b = PALETTE[src_idx]
#     code = (int(r) << 16) + (int(g) << 8) + int(b)
#     COLOR_TO_LABEL[code] = dst_idx


# def is_image_file(p: Path):
#     return p.is_file() and p.suffix.lower() in IMG_EXTS


# def extract_image_key(name: str):
#     stem = Path(name).stem
#     m = re.findall(r"\d{5}", stem)
#     if m:
#         return m[-1]
#     m2 = re.findall(r"\d+", stem)
#     if m2:
#         return m2[-1].zfill(5)
#     return stem


# def build_gt_map(gt_dir: Path):
#     gt_map = {}
#     for p in sorted(gt_dir.iterdir()):
#         if is_image_file(p):
#             key = extract_image_key(p.name)
#             gt_map[key] = p
#     return gt_map


# def rgb_to_label_fast(arr_rgb: np.ndarray):
#     arr_rgb = arr_rgb[:, :, :3].astype(np.uint32)
#     code = (arr_rgb[:, :, 0] << 16) + (arr_rgb[:, :, 1] << 8) + arr_rgb[:, :, 2]
#     out = np.full(code.shape, IGNORE_INDEX, dtype=np.uint8)
#     for c, lab in COLOR_TO_LABEL.items():
#         out[code == c] = lab
#     return out


# def load_mask(path: Path):
#     img = Image.open(path)
#     arr = np.array(img)
#     if arr.ndim == 2:
#         return arr.astype(np.uint8)
#     if arr.ndim == 3:
#         return rgb_to_label_fast(arr)
#     raise ValueError(f"Unsupported image shape: {path}, shape={arr.shape}")


# def resize_pred_to_gt(pred: np.ndarray, gt_shape):
#     if pred.shape == gt_shape:
#         return pred
#     pred_img = Image.fromarray(pred)
#     pred_resized = pred_img.resize((gt_shape[1], gt_shape[0]), Image.NEAREST)
#     return np.array(pred_resized)


# def fast_hist(gt, pred, num_classes=15, ignore_index=255):
#     mask = (gt != ignore_index) & (pred != ignore_index)
#     gt = gt[mask]
#     pred = pred[mask]
#     if gt.size == 0:
#         return np.zeros((num_classes, num_classes), dtype=np.int64)
#     hist = np.bincount(
#         num_classes * gt.astype(np.int64) + pred.astype(np.int64),
#         minlength=num_classes ** 2
#     ).reshape(num_classes, num_classes)
#     return hist


# def compute_metrics(gt: np.ndarray, pred: np.ndarray):
#     pred = resize_pred_to_gt(pred, gt.shape)
#     hist = fast_hist(gt, pred, NUM_CLASSES, IGNORE_INDEX)
#     pix_acc = np.diag(hist).sum() / max(hist.sum(), 1)
#     iou = np.diag(hist) / np.maximum(
#         hist.sum(axis=1) + hist.sum(axis=0) - np.diag(hist), 1
#     )
#     miou = np.nanmean(iou)
#     return {"pixAcc": float(pix_acc), "mIoU": float(miou)}


# def collect_prediction_paths():
#     pred_dict = defaultdict(lambda: defaultdict(dict))
#     for method in METHODS:
#         for task in TASKS:
#             vis_dir = STRIPE_ROOT / method / task / "vis_data" / "vis_image"
#             print(f"[CHECK] method={method}, task={task}, dir={vis_dir}")
#             if not vis_dir.exists():
#                 print(f"[WARN] Not found: {vis_dir}")
#                 continue
#             for p in sorted(vis_dir.iterdir()):
#                 if is_image_file(p):
#                     key = extract_image_key(p.name)
#                     pred_dict[task][method][key] = p
#     return pred_dict


# def main():
#     print(f"[INFO] TOPK = {TOPK}")
#     gt_path_map = build_gt_map(GT_DIR)
#     print(f"[INFO] GT count = {len(gt_path_map)}")

#     print("[INFO] Preloading GT masks ...")
#     gt_data = {}
#     for i, (key, p) in enumerate(sorted(gt_path_map.items()), 1):
#         gt_data[key] = load_mask(p)
#         if i % 50 == 0 or i == len(gt_path_map):
#             print(f"  loaded GT {i}/{len(gt_path_map)}")

#     pred_dict = collect_prediction_paths()
#     task_candidates = defaultdict(list)

#     for task in TASKS:
#         if task not in pred_dict:
#             continue

#         methods = list(pred_dict[task].keys())
#         if "Ours" not in methods:
#             print(f"[WARN] Task {task} has no Ours")
#             continue

#         all_keys = set()
#         for method in methods:
#             all_keys.update(pred_dict[task][method].keys())

#         valid_keys = [k for k in sorted(all_keys) if k in gt_data]
#         print(f"\n[INFO] Start task={task}, valid_keys={len(valid_keys)}")

#         for idx, key in enumerate(valid_keys, 1):
#             gt = gt_data[key]
#             gt_path = gt_path_map[key]

#             records = []
#             for method in methods:
#                 pred_path = pred_dict[task][method].get(key)
#                 if pred_path is None:
#                     continue
#                 try:
#                     pred = load_mask(pred_path)
#                     metrics = compute_metrics(gt, pred)
#                     records.append({
#                         "method": method,
#                         "path": str(pred_path),
#                         "metrics": metrics,
#                         "score": metrics["mIoU"],
#                     })
#                 except Exception as e:
#                     print(f"[WARN] Failed on {pred_path}: {e}")

#             if len(records) < 2:
#                 continue

#             ours_records = [r for r in records if r["method"] == "Ours"]
#             comp_records = [r for r in records if r["method"] != "Ours"]
#             if not ours_records or not comp_records:
#                 continue

#             ranked = sorted(records, key=lambda x: x["score"], reverse=True)
#             if ranked[0]["method"] != "Ours":
#                 continue

#             our = ours_records[0]
#             worst = sorted(comp_records, key=lambda x: x["score"])[0]
#             gap = our["score"] - worst["score"]

#             task_candidates[task].append({
#                 "image_key": key,
#                 "gt_path": str(gt_path),
#                 "our": our,
#                 "worst": worst,
#                 "all_ranked": ranked,
#                 "gap": float(gap),
#             })

#             if idx % 20 == 0 or idx == len(valid_keys):
#                 print(f"  progress {idx}/{len(valid_keys)}")

#         print(f"[INFO] Finished task={task}, candidate_count={len(task_candidates[task])}")

#     topk_per_task = {}
#     for task in TASKS:
#         cands = task_candidates.get(task, [])
#         cands = sorted(cands, key=lambda x: x["gap"], reverse=True)[:TOPK]
#         topk_per_task[task] = cands

#     print("\n" + "=" * 100)
#     print("【Stripe TopK】")
#     for task in TASKS:
#         print(f"\n--- Task: {task} ---")
#         items = topk_per_task[task]
#         if not items:
#             print("No valid case found.")
#             continue
#         for i, item in enumerate(items, 1):
#             print(
#                 f"[{i}] key={item['image_key']}, "
#                 f"our={item['our']['metrics']['mIoU']:.4f}, "
#                 f"worst={item['worst']['method']}:{item['worst']['metrics']['mIoU']:.4f}, "
#                 f"gap={item['gap']:.4f}"
#             )

#     with open(OUT_JSON, "w", encoding="utf-8") as f:
#         json.dump(topk_per_task, f, ensure_ascii=False, indent=2)

#     print(f"\n[INFO] Saved to: {OUT_JSON}")


# if __name__ == "__main__":
#     main()


import json
import re
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image

# =========================
# 1. 配置
# =========================
ROOT = Path(".")

GT_DIR = ROOT / "data/segmif/ann_dir/val"
STRIPE_ROOT = ROOT / "test_data_stripe"

# 只处理 severe
TASKS = ["severe"]
METHODS = ["ASCNet", "GF", "HM-TIR", "LRSID", "WFAF", "Ours"]

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

TOPK = 4
OUT_JSON = ROOT / "topk_case_summary_stripe_severe.json"

# =========================
# 2. palette / label_map
# =========================
PALETTE = np.array([
    [0, 0, 0],
    [64, 0, 128],
    [64, 64, 0],
    [0, 128, 192],
    [0, 0, 192],
    [128, 128, 0],
    [64, 64, 128],
    [192, 128, 128],
    [192, 64, 0],
    [255, 0, 0],
    [0, 255, 0],
    [0, 0, 255],
    [255, 255, 0],
    [255, 0, 255],
    [0, 255, 255],
], dtype=np.uint8)

LABEL_MAP = {i: i for i in range(15)}
NUM_CLASSES = 15
IGNORE_INDEX = 255

COLOR_TO_LABEL = {}
for src_idx, dst_idx in LABEL_MAP.items():
    r, g, b = PALETTE[src_idx]
    code = (int(r) << 16) + (int(g) << 8) + int(b)
    COLOR_TO_LABEL[code] = dst_idx


def is_image_file(p: Path):
    return p.is_file() and p.suffix.lower() in IMG_EXTS


def extract_image_key(name: str):
    stem = Path(name).stem
    m = re.findall(r"\d{5}", stem)
    if m:
        return m[-1]
    m2 = re.findall(r"\d+", stem)
    if m2:
        return m2[-1].zfill(5)
    return stem


def build_gt_map(gt_dir: Path):
    gt_map = {}
    for p in sorted(gt_dir.iterdir()):
        if is_image_file(p):
            key = extract_image_key(p.name)
            gt_map[key] = p
    return gt_map


def rgb_to_label_fast(arr_rgb: np.ndarray):
    arr_rgb = arr_rgb[:, :, :3].astype(np.uint32)
    code = (arr_rgb[:, :, 0] << 16) + (arr_rgb[:, :, 1] << 8) + arr_rgb[:, :, 2]
    out = np.full(code.shape, IGNORE_INDEX, dtype=np.uint8)
    for c, lab in COLOR_TO_LABEL.items():
        out[code == c] = lab
    return out


def load_mask(path: Path):
    img = Image.open(path)
    arr = np.array(img)
    if arr.ndim == 2:
        return arr.astype(np.uint8)
    if arr.ndim == 3:
        return rgb_to_label_fast(arr)
    raise ValueError(f"Unsupported image shape: {path}, shape={arr.shape}")


def resize_pred_to_gt(pred: np.ndarray, gt_shape):
    if pred.shape == gt_shape:
        return pred
    pred_img = Image.fromarray(pred)
    pred_resized = pred_img.resize((gt_shape[1], gt_shape[0]), Image.NEAREST)
    return np.array(pred_resized)


def fast_hist(gt, pred, num_classes=15, ignore_index=255):
    mask = (gt != ignore_index) & (pred != ignore_index)
    gt = gt[mask]
    pred = pred[mask]
    if gt.size == 0:
        return np.zeros((num_classes, num_classes), dtype=np.int64)
    hist = np.bincount(
        num_classes * gt.astype(np.int64) + pred.astype(np.int64),
        minlength=num_classes ** 2
    ).reshape(num_classes, num_classes)
    return hist


def compute_metrics(gt: np.ndarray, pred: np.ndarray):
    pred = resize_pred_to_gt(pred, gt.shape)
    hist = fast_hist(gt, pred, NUM_CLASSES, IGNORE_INDEX)
    pix_acc = np.diag(hist).sum() / max(hist.sum(), 1)
    iou = np.diag(hist) / np.maximum(
        hist.sum(axis=1) + hist.sum(axis=0) - np.diag(hist), 1
    )
    miou = np.nanmean(iou)
    return {"pixAcc": float(pix_acc), "mIoU": float(miou)}


def collect_prediction_paths():
    pred_dict = defaultdict(lambda: defaultdict(dict))
    for method in METHODS:
        for task in TASKS:
            vis_dir = STRIPE_ROOT / method / task / "vis_data" / "vis_image"
            print(f"[CHECK] method={method}, task={task}, dir={vis_dir}")
            if not vis_dir.exists():
                print(f"[WARN] Not found: {vis_dir}")
                continue
            for p in sorted(vis_dir.iterdir()):
                if is_image_file(p):
                    key = extract_image_key(p.name)
                    pred_dict[task][method][key] = p
    return pred_dict


def main():
    print(f"[INFO] TOPK = {TOPK}")
    gt_path_map = build_gt_map(GT_DIR)
    print(f"[INFO] GT count = {len(gt_path_map)}")

    print("[INFO] Preloading GT masks ...")
    gt_data = {}
    for i, (key, p) in enumerate(sorted(gt_path_map.items()), 1):
        gt_data[key] = load_mask(p)
        if i % 50 == 0 or i == len(gt_path_map):
            print(f"  loaded GT {i}/{len(gt_path_map)}")

    pred_dict = collect_prediction_paths()
    task_candidates = defaultdict(list)

    for task in TASKS:
        if task not in pred_dict:
            continue

        methods = list(pred_dict[task].keys())
        if "Ours" not in methods:
            print(f"[WARN] Task {task} has no Ours")
            continue

        all_keys = set()
        for method in methods:
            all_keys.update(pred_dict[task][method].keys())

        valid_keys = [k for k in sorted(all_keys) if k in gt_data]
        print(f"\n[INFO] Start task={task}, valid_keys={len(valid_keys)}")

        for idx, key in enumerate(valid_keys, 1):
            gt = gt_data[key]
            gt_path = gt_path_map[key]

            records = []
            for method in methods:
                pred_path = pred_dict[task][method].get(key)
                if pred_path is None:
                    continue
                try:
                    pred = load_mask(pred_path)
                    metrics = compute_metrics(gt, pred)
                    records.append({
                        "method": method,
                        "path": str(pred_path),
                        "metrics": metrics,
                        "score": metrics["mIoU"],
                    })
                except Exception as e:
                    print(f"[WARN] Failed on {pred_path}: {e}")

            if len(records) < 2:
                continue

            ours_records = [r for r in records if r["method"] == "Ours"]
            comp_records = [r for r in records if r["method"] != "Ours"]
            if not ours_records or not comp_records:
                continue

            ranked = sorted(records, key=lambda x: x["score"], reverse=True)
            if ranked[0]["method"] != "Ours":
                continue

            our = ours_records[0]
            worst = sorted(comp_records, key=lambda x: x["score"])[0]
            gap = our["score"] - worst["score"]

            task_candidates[task].append({
                "image_key": key,
                "gt_path": str(gt_path),
                "our": our,
                "worst": worst,
                "all_ranked": ranked,
                "gap": float(gap),
            })

            if idx % 20 == 0 or idx == len(valid_keys):
                print(f"  progress {idx}/{len(valid_keys)}")

        print(f"[INFO] Finished task={task}, candidate_count={len(task_candidates[task])}")

    topk_per_task = {}
    for task in TASKS:
        cands = task_candidates.get(task, [])
        cands = sorted(cands, key=lambda x: x["gap"], reverse=True)[:TOPK]
        topk_per_task[task] = cands

    print("\n" + "=" * 100)
    print("【Stripe Severe TopK】")
    for task in TASKS:
        print(f"\n--- Task: {task} ---")
        items = topk_per_task[task]
        if not items:
            print("No valid case found.")
            continue
        for i, item in enumerate(items, 1):
            print(
                f"[{i}] key={item['image_key']}, "
                f"our={item['our']['metrics']['mIoU']:.4f}, "
                f"worst={item['worst']['method']}:{item['worst']['metrics']['mIoU']:.4f}, "
                f"gap={item['gap']:.4f}"
            )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(topk_per_task, f, ensure_ascii=False, indent=2)

    print(f"\n[INFO] Saved to: {OUT_JSON}")


if __name__ == "__main__":
    main()