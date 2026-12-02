import json
import re
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw

# =========================
# 1. 配置
# =========================
ROOT = Path(".")

TOPK_JSON = ROOT / "topk_case_summary.json"

GT_DIR = ROOT / "data/segmif/ann_dir/val"

STRIPE_INPUT = ROOT / "degrade_test/stripe"
SUPER_INPUT_X2 = ROOT / "super/our_x2/bi"
SUPER_INPUT_X4 = ROOT / "super/our_x4/bi"

STRIPE_RESULT = ROOT / "test_data_stripe"
SUPER_RESULT = ROOT / "test_data_super"

TASK_ORDER = ["x2", "x4", "mild", "moderate", "severe"]

# 这里控制每个任务拼几张。会取 min(这个值, json里实际数量)
NUM_PER_TASK = 2

# 图像版式参数
CELL_W = 320
GAP_X = 12
GAP_Y = 16
OUTER_PAD = 20
HEADER_H = 36
TASK_TITLE_H = 34
BORDER = 2

OUT_NAME = ROOT / "paper_compare_figure.png"

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# =========================
# 2. palette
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


def build_index(folder: Path):
    idx = {}
    if not folder.exists():
        return idx
    for p in sorted(folder.rglob("*")):
        if is_image_file(p):
            key = extract_image_key(p.name)
            if key not in idx:
                idx[key] = p
    return idx


def gt_to_color(path: Path):
    arr = np.array(Image.open(path))
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    arr = arr.astype(np.int64)
    h, w = arr.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    valid = (arr >= 0) & (arr < len(PALETTE))
    color[valid] = PALETTE[arr[valid]]
    return Image.fromarray(color)


def open_rgb(path: Path):
    return Image.open(path).convert("RGB")


def resize_keep_ratio(img: Image.Image, target_w: int):
    w, h = img.size
    new_h = int(round(h * target_w / w))
    return img.resize((target_w, new_h), Image.BICUBIC)


def add_header(img: Image.Image, text: str):
    img = img.convert("RGB")
    w, h = img.size
    canvas = Image.new("RGB", (w, h + HEADER_H), (255, 255, 255))
    canvas.paste(img, (0, HEADER_H))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), text, fill=(0, 0, 0))
    return canvas


def format_cell(img: Image.Image, title: str):
    img = resize_keep_ratio(img, CELL_W)
    img = add_header(img, title)
    img = ImageOps.expand(img, border=BORDER, fill=(0, 0, 0))
    return img


def get_input_path(task: str, key: str, stripe_index, x2_index, x4_index):
    if task in ["mild", "moderate", "severe"]:
        return stripe_index[task].get(key)
    if task == "x2":
        return x2_index.get(key)
    if task == "x4":
        return x4_index.get(key)
    return None


def get_gt_path(key: str, gt_index):
    return gt_index.get(key)


def get_ours_path(task: str, key: str, stripe_ours_idx, super_ours_idx):
    if task in ["mild", "moderate", "severe"]:
        return stripe_ours_idx[task].get(key)
    if task in ["x2", "x4"]:
        return super_ours_idx[task].get(key)
    return None


def get_worst_path(task: str, worst_method: str, key: str, stripe_result_idx, super_result_idx):
    if task in ["mild", "moderate", "severe"]:
        return stripe_result_idx[task][worst_method].get(key)
    if task in ["x2", "x4"]:
        return super_result_idx[task][worst_method].get(key)
    return None


def main():
    if not TOPK_JSON.exists():
        raise FileNotFoundError(f"Not found: {TOPK_JSON}")

    with open(TOPK_JSON, "r", encoding="utf-8") as f:
        summary = json.load(f)

    gt_index = build_index(GT_DIR)

    stripe_input_index = {
        "mild": build_index(STRIPE_INPUT / "mild"),
        "moderate": build_index(STRIPE_INPUT / "moderate"),
        "severe": build_index(STRIPE_INPUT / "severe"),
    }
    x2_input_index = build_index(SUPER_INPUT_X2)
    x4_input_index = build_index(SUPER_INPUT_X4)

    stripe_ours_idx = {
        "mild": build_index(STRIPE_RESULT / "Ours" / "mild" / "vis_data" / "vis_image"),
        "moderate": build_index(STRIPE_RESULT / "Ours" / "moderate" / "vis_data" / "vis_image"),
        "severe": build_index(STRIPE_RESULT / "Ours" / "severe" / "vis_data" / "vis_image"),
    }
    super_ours_idx = {
        "x2": build_index(SUPER_RESULT / "Ours" / "x2" / "vis_data" / "vis_image"),
        "x4": build_index(SUPER_RESULT / "Ours" / "x4" / "vis_data" / "vis_image"),
    }

    stripe_methods = ["ASCNet", "GF", "HM-TIR", "LRSID", "WFAF"]
    super_methods = ["CAT", "CATA", "DAT", "HAT"]

    stripe_result_idx = {
        task: {
            method: build_index(STRIPE_RESULT / method / task / "vis_data" / "vis_image")
            for method in stripe_methods
        }
        for task in ["mild", "moderate", "severe"]
    }

    super_result_idx = {
        task: {
            method: build_index(SUPER_RESULT / method / task / "vis_data" / "vis_image")
            for method in super_methods
        }
        for task in ["x2", "x4"]
    }

    print("=" * 100)
    print("【拼接顺序】")

    row_groups = []
    for task in TASK_ORDER:
        items = summary.get(task, [])
        items = items[:NUM_PER_TASK]

        if not items:
            print(f"[SKIP] {task}: no items")
            continue

        group_rows = []
        for i, item in enumerate(items, 1):
            key = item["image_key"]
            worst_method = item["worst"]["method"]

            input_path = get_input_path(task, key, stripe_input_index, x2_input_index, x4_input_index)
            gt_path = get_gt_path(key, gt_index)
            ours_path = get_ours_path(task, key, stripe_ours_idx, super_ours_idx)
            worst_path = get_worst_path(task, worst_method, key, stripe_result_idx, super_result_idx)

            print(f"{task} [{i}]")
            print(f"  key       : {key}")
            print(f"  input     : {input_path}")
            print(f"  gt        : {gt_path}")
            print(f"  ours      : {ours_path}")
            print(f"  worst({worst_method}): {worst_path}")

            if input_path is None or gt_path is None or ours_path is None or worst_path is None:
                print("  [WARN] missing path, skip this row")
                continue

            group_rows.append({
                "task": task,
                "key": key,
                "worst_method": worst_method,
                "input_path": input_path,
                "gt_path": gt_path,
                "ours_path": ours_path,
                "worst_path": worst_path,
            })

        if group_rows:
            row_groups.append((task, group_rows))

    if not row_groups:
        raise RuntimeError("No valid rows to compose.")

    # 先构造每一行 4 列
    rendered_groups = []
    max_row_w = 0

    for task, rows in row_groups:
        rendered_rows = []
        for row in rows:
            c1 = format_cell(open_rgb(row["input_path"]), "Input")
            c2 = format_cell(gt_to_color(row["gt_path"]), "GT")
            c3 = format_cell(open_rgb(row["ours_path"]), "Ours")
            c4 = format_cell(open_rgb(row["worst_path"]), row["worst_method"])

            row_h = max(c1.size[1], c2.size[1], c3.size[1], c4.size[1])
            row_w = c1.size[0] + c2.size[0] + c3.size[0] + c4.size[0] + GAP_X * 3

            row_canvas = Image.new("RGB", (row_w, row_h), (255, 255, 255))
            x = 0
            for cell in [c1, c2, c3, c4]:
                y = (row_h - cell.size[1]) // 2
                row_canvas.paste(cell, (x, y))
                x += cell.size[0] + GAP_X

            rendered_rows.append(row_canvas)
            max_row_w = max(max_row_w, row_w)

        rendered_groups.append((task, rendered_rows))

    # 算总高度
    total_h = OUTER_PAD
    for task, rows in rendered_groups:
        total_h += TASK_TITLE_H
        total_h += sum(r.size[1] for r in rows)
        total_h += GAP_Y * (len(rows) - 1)
        total_h += GAP_Y * 2
    total_h += OUTER_PAD

    total_w = max_row_w + OUTER_PAD * 2
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    y = OUTER_PAD
    for task, rows in rendered_groups:
        draw.text((OUTER_PAD, y + 6), f"Task: {task}", fill=(0, 0, 0))
        y += TASK_TITLE_H

        for row_img in rows:
            x = (total_w - row_img.size[0]) // 2
            canvas.paste(row_img, (x, y))
            y += row_img.size[1] + GAP_Y

        y += GAP_Y

    canvas.save(OUT_NAME)
    print("\n" + "=" * 100)
    print(f"[DONE] Saved figure to: {OUT_NAME}")


if __name__ == "__main__":
    main()