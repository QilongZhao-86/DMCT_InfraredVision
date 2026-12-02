import json
import re
from pathlib import Path
import numpy as np
from PIL import Image

# =========================
# 1. 配置
# =========================
ROOT = Path(".")

TOPK_JSON = ROOT / "topk_case_summary_stripe_severe.json"
GT_DIR = ROOT / "data/segmif/ann_dir/val"

INPUT_ROOT = ROOT / "degrade_test/stripe"
RESULT_ROOT = ROOT / "test_data_stripe"

TASK_ORDER = ["severe"]
METHOD_ORDER = ["Input", "GT", "Ours", "ASCNet", "GF", "HM-TIR", "LRSID", "WFAF"]

NUM_PER_TASK = 4

CELL_W = 235
GAP_X = 10
GAP_Y = 12
OUTER_PAD = 20

OUT_NAME = ROOT / "paper_stripe_severe_figure.png"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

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


def format_cell(img: Image.Image):
    return resize_keep_ratio(img, CELL_W)


def pad_to_same_height(img: Image.Image, target_h: int):
    w, h = img.size
    if h == target_h:
        return img
    canvas = Image.new("RGB", (w, target_h), (255, 255, 255))
    y = (target_h - h) // 2
    canvas.paste(img, (0, y))
    return canvas


def main():
    with open(TOPK_JSON, "r", encoding="utf-8") as f:
        summary = json.load(f)

    gt_index = build_index(GT_DIR)

    input_index = {
        "severe": build_index(INPUT_ROOT / "severe"),
    }

    result_index = {
        "severe": {
            "Ours": build_index(RESULT_ROOT / "Ours" / "severe" / "vis_data" / "vis_image"),
            "ASCNet": build_index(RESULT_ROOT / "ASCNet" / "severe" / "vis_data" / "vis_image"),
            "GF": build_index(RESULT_ROOT / "GF" / "severe" / "vis_data" / "vis_image"),
            "HM-TIR": build_index(RESULT_ROOT / "HM-TIR" / "severe" / "vis_data" / "vis_image"),
            "LRSID": build_index(RESULT_ROOT / "LRSID" / "severe" / "vis_data" / "vis_image"),
            "WFAF": build_index(RESULT_ROOT / "WFAF" / "severe" / "vis_data" / "vis_image"),
        },
    }

    print("=" * 100)
    print("【每一行拼接顺序】")

    row_items = []
    for task in TASK_ORDER:
        items = summary.get(task, [])
        if isinstance(items, dict):
            items = [items]
        items = items[:NUM_PER_TASK]

        for i, item in enumerate(items, 1):
            key = item["image_key"]

            paths = {
                "Input": input_index[task].get(key),
                "GT": gt_index.get(key),
                "Ours": result_index[task]["Ours"].get(key),
                "ASCNet": result_index[task]["ASCNet"].get(key),
                "GF": result_index[task]["GF"].get(key),
                "HM-TIR": result_index[task]["HM-TIR"].get(key),
                "LRSID": result_index[task]["LRSID"].get(key),
                "WFAF": result_index[task]["WFAF"].get(key),
            }

            if any(v is None for v in paths.values()):
                print(f"[WARN] row {i} key={key} missing path, skip")
                continue

            print(f"row {len(row_items)+1}: key={key}")
            print("  order: " + " | ".join(METHOD_ORDER))
            for name in METHOD_ORDER:
                print(f"  {name:7s}: {paths[name]}")

            row_items.append({
                "task": task,
                "key": key,
                "paths": paths
            })

    if not row_items:
        raise RuntimeError("No valid rows to compose.")

    rendered_rows = []
    max_row_w = 0

    for row in row_items:
        cells = []
        for name in METHOD_ORDER:
            if name == "GT":
                img = gt_to_color(row["paths"][name])
            else:
                img = open_rgb(row["paths"][name])
            cells.append(format_cell(img))

        row_h = max(c.size[1] for c in cells)
        cells = [pad_to_same_height(c, row_h) for c in cells]

        row_w = sum(c.size[0] for c in cells) + GAP_X * (len(cells) - 1)
        row_canvas = Image.new("RGB", (row_w, row_h), (255, 255, 255))

        x = 0
        for cell in cells:
            row_canvas.paste(cell, (x, 0))
            x += cell.size[0] + GAP_X

        rendered_rows.append(row_canvas)
        max_row_w = max(max_row_w, row_w)

    total_h = OUTER_PAD * 2 + sum(r.size[1] for r in rendered_rows) + GAP_Y * (len(rendered_rows) - 1)
    total_w = OUTER_PAD * 2 + max_row_w

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))

    y = OUTER_PAD
    for row_img in rendered_rows:
        x = (total_w - row_img.size[0]) // 2
        canvas.paste(row_img, (x, y))
        y += row_img.size[1] + GAP_Y

    canvas.save(OUT_NAME)
    print("\n" + "=" * 100)
    print(f"[DONE] Saved figure to: {OUT_NAME}")


if __name__ == "__main__":
    main()