import json
import re
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

# =========================
# 1. 配置
# =========================
ROOT = Path(".")

TOPK_JSON = ROOT / "topk_case_summary_super.json"
GT_DIR = ROOT / "data/segmif/ann_dir/val"

INPUT_X2 = ROOT / "super/our_x2/bi"
INPUT_X4 = ROOT / "super/our_x4/bi"

RESULT_ROOT = ROOT / "test_data_super"

TASK_ORDER = ["x2", "x4"]   # x2 在上，x4 在下
METHOD_ORDER = ["Input", "GT", "Ours", "CAT", "CATA", "DAT", "HAT"]

NUM_PER_TASK = 2

CELL_W = 250
GAP_X = 10
GAP_Y = 12
OUTER_PAD = 20
BORDER = 2

OUT_NAME = ROOT / "paper_super_figure.png"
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
    img = resize_keep_ratio(img, CELL_W)
    return img


def main():
    with open(TOPK_JSON, "r", encoding="utf-8") as f:
        summary = json.load(f)

    gt_index = build_index(GT_DIR)
    input_x2_index = build_index(INPUT_X2)
    input_x4_index = build_index(INPUT_X4)

    result_index = {
        "x2": {
            "Ours": build_index(RESULT_ROOT / "Ours" / "x2" / "vis_data" / "vis_image"),
            "CAT": build_index(RESULT_ROOT / "CAT" / "x2" / "vis_data" / "vis_image"),
            "CATA": build_index(RESULT_ROOT / "CATA" / "x2" / "vis_data" / "vis_image"),
            "DAT": build_index(RESULT_ROOT / "DAT" / "x2" / "vis_data" / "vis_image"),
            "HAT": build_index(RESULT_ROOT / "HAT" / "x2" / "vis_data" / "vis_image"),
        },
        "x4": {
            "Ours": build_index(RESULT_ROOT / "Ours" / "x4" / "vis_data" / "vis_image"),
            "CAT": build_index(RESULT_ROOT / "CAT" / "x4" / "vis_data" / "vis_image"),
            "CATA": build_index(RESULT_ROOT / "CATA" / "x4" / "vis_data" / "vis_image"),
            "DAT": build_index(RESULT_ROOT / "DAT" / "x4" / "vis_data" / "vis_image"),
            "HAT": build_index(RESULT_ROOT / "HAT" / "x4" / "vis_data" / "vis_image"),
        },
    }

    print("=" * 100)
    print("【Super 拼接顺序：无文字版】")

    row_groups = []
    for task in TASK_ORDER:
        items = summary.get(task, [])
        if isinstance(items, dict):
            items = [items]
        items = items[:NUM_PER_TASK]

        group_rows = []
        for i, item in enumerate(items, 1):
            key = item["image_key"]
            input_path = input_x2_index.get(key) if task == "x2" else input_x4_index.get(key)
            gt_path = gt_index.get(key)

            paths = {
                "Input": input_path,
                "GT": gt_path,
                "Ours": result_index[task]["Ours"].get(key),
                "CAT": result_index[task]["CAT"].get(key),
                "CATA": result_index[task]["CATA"].get(key),
                "DAT": result_index[task]["DAT"].get(key),
                "HAT": result_index[task]["HAT"].get(key),
            }

            print(f"{task} [{i}] key={key}")
            for k, v in paths.items():
                print(f"  {k:5s}: {v}")

            if any(v is None for v in paths.values()):
                print("  [WARN] missing path, skip this row")
                continue

            group_rows.append({"task": task, "key": key, "paths": paths})

        if group_rows:
            row_groups.append((task, group_rows))

    if not row_groups:
        raise RuntimeError("No valid rows to compose.")

    rendered_groups = []
    max_row_w = 0

    for task, rows in row_groups:
        rendered_rows = []
        for row in rows:
            cells = []
            for name in METHOD_ORDER:
                if name == "GT":
                    img = gt_to_color(row["paths"][name])
                else:
                    img = open_rgb(row["paths"][name])
                cells.append(format_cell(img))

            row_h = max(c.size[1] for c in cells)
            row_w = sum(c.size[0] for c in cells) + GAP_X * (len(cells) - 1)

            row_canvas = Image.new("RGB", (row_w, row_h), (255, 255, 255))
            x = 0
            for cell in cells:
                y = (row_h - cell.size[1]) // 2
                row_canvas.paste(cell, (x, y))
                x += cell.size[0] + GAP_X

            rendered_rows.append(row_canvas)
            max_row_w = max(max_row_w, row_w)

        rendered_groups.append((task, rendered_rows))

    total_h = OUTER_PAD
    for task, rows in rendered_groups:
        total_h += sum(r.size[1] for r in rows)
        total_h += GAP_Y * (len(rows) - 1)
        total_h += GAP_Y * 2   # task 组之间的正常间距
    total_h += OUTER_PAD

    total_w = max_row_w + OUTER_PAD * 2
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))

    y = OUTER_PAD
    for task, rows in rendered_groups:
        for row_img in rows:
            x = (total_w - row_img.size[0]) // 2
            canvas.paste(row_img, (x, y))
            y += row_img.size[1] + GAP_Y
        y += GAP_Y  # x2 与 x4 之间保留正常缝隙

    canvas.save(OUT_NAME)
    print("\n" + "=" * 100)
    print(f"[DONE] Saved figure to: {OUT_NAME}")


if __name__ == "__main__":
    main()