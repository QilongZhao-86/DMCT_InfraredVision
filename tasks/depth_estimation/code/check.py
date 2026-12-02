import os
import glob
import numpy as np
from PIL import Image, ImageFilter
from matplotlib.colors import LinearSegmentedColormap



INPUT_DIR = "./data/ms2thermal/proj_depth/_2021-08-13-22-36-41_val/nir/depth_filtered_myrefine"
OUTPUT_DIR = "./gt_heatmap"

# 深度范围（米）
MIN_DEPTH = 1.0
MAX_DEPTH = 20.0


# =========================
# 颜色映射（接近论文风格）
# =========================
def build_colormap():
    colors = [
        (40/255, 20/255, 160/255),
        (60/255, 80/255, 220/255),
        (90/255, 180/255, 240/255),
        (180/255, 245/255, 245/255),
        (185/255, 190/255, 110/255),
        (210/255, 170/255, 80/255),
        (196/255, 130/255, 70/255),
    ]
    return LinearSegmentedColormap.from_list("depth_style", colors, N=256)


# =========================
# 空洞填补（关键）
# =========================
def fill_holes(depth, max_iter=10):
    depth = depth.copy()
    valid = depth > 0

    for _ in range(max_iter):
        if valid.all():
            break

        up = np.roll(depth, -1, axis=0)
        down = np.roll(depth, 1, axis=0)
        left = np.roll(depth, -1, axis=1)
        right = np.roll(depth, 1, axis=1)

        up_v = np.roll(valid, -1, axis=0)
        down_v = np.roll(valid, 1, axis=0)
        left_v = np.roll(valid, -1, axis=1)
        right_v = np.roll(valid, 1, axis=1)

        sum_nb = (
            up * up_v + down * down_v +
            left * left_v + right * right_v
        )

        cnt_nb = (
            up_v.astype(np.float32) +
            down_v.astype(np.float32) +
            left_v.astype(np.float32) +
            right_v.astype(np.float32)
        )

        mask = (~valid) & (cnt_nb > 0)

        depth[mask] = sum_nb[mask] / cnt_nb[mask]
        valid = depth > 0

    return depth


# =========================
# 主处理函数
# =========================
def process_depth(depth_mm):
    # mm -> m
    depth = depth_mm.astype(np.float32) / 1000.0

    # 补洞
    depth = fill_holes(depth, max_iter=12)

    # clip
    depth = np.clip(depth, MIN_DEPTH, MAX_DEPTH)

    # 归一化
    norm = (depth - MIN_DEPTH) / (MAX_DEPTH - MIN_DEPTH + 1e-8)
    norm = np.clip(norm, 0, 1)

    # 转成灰度图做平滑（关键）
    img = Image.fromarray((norm * 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(radius=1.5))
    norm = np.array(img).astype(np.float32) / 255.0

    # 上色
    cmap = build_colormap()
    color = cmap(norm)[..., :3]
    color = (color * 255).astype(np.uint8)

    return color


# =========================
# 主程序
# =========================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(INPUT_DIR, "*.png")))
    print(f"[Total] {len(paths)} images")

    for i, path in enumerate(paths):
        img = Image.open(path)
        arr = np.array(img)

        if arr.ndim == 3:
            arr = arr[..., 0]

        heat = process_depth(arr)

        save_path = os.path.join(OUTPUT_DIR, os.path.basename(path))
        Image.fromarray(heat).save(save_path)

        if (i + 1) % 50 == 0 or i == len(paths) - 1:
            print(f"[{i+1}/{len(paths)}] {save_path}")

    print("\n✅ Done! 平滑热力图已生成")


if __name__ == "__main__":
    main()
