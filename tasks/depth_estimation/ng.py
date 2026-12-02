#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import numpy as np
from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# 参数说明：
# stripe_frac      : 被污染的行/列比例
# cluster_prob     : 条纹有一定概率成簇出现，而不是完全独立散点
# bias_std_ratio   : 普通条纹偏移强度（相对动态范围）
# heavy_frac       : 强坏行/坏列比例
# heavy_std_ratio  : 强坏行/坏列强度
LEVEL_CONFIGS = {
    "mild": {
        "stripe_frac": 0.06,
        "cluster_prob": 0.25,
        "bias_std_ratio": 0.015,
        "heavy_frac": 0.002,
        "heavy_std_ratio": 0.040,
    },
    "moderate": {
        "stripe_frac": 0.12,
        "cluster_prob": 0.35,
        "bias_std_ratio": 0.030,
        "heavy_frac": 0.006,
        "heavy_std_ratio": 0.080,
    },
    "severe": {
        "stripe_frac": 0.22,
        "cluster_prob": 0.45,
        "bias_std_ratio": 0.060,
        "heavy_frac": 0.015,
        "heavy_std_ratio": 0.150,
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str,default="./img_left", help="原始图像文件夹")
    parser.add_argument("--output_dir", type=str,default="./stripe", help="输出总文件夹")
    parser.add_argument(
        "--direction",
        type=str,
        default="both",
        choices=["vertical", "horizontal", "both"],
        help="vertical=竖条纹, horizontal=横条纹, both=每张图随机选横向或纵向",
    )
    parser.add_argument("--recursive", action="store_true", help="是否递归处理子文件夹")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args()


def list_images(input_dir: Path, recursive: bool):
    if recursive:
        for p in input_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                yield p
    else:
        for p in input_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                yield p


def get_range(arr: np.ndarray):
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        lo, hi = float(info.min), float(info.max)
    else:
        lo, hi = float(arr.min()), float(arr.max())
        if hi <= lo:
            hi = lo + 1.0
    dyn = max(hi - lo, 1.0)
    return lo, hi, dyn


def choose_direction(direction: str, rng: np.random.Generator):
    if direction == "both":
        return rng.choice(["vertical", "horizontal"])
    return direction


def generate_sparse_stripe_bias(length: int, dyn: float, cfg: dict, rng: np.random.Generator):
    """
    生成更像红外条纹的 1D 偏移向量：
    - 只有部分行/列受污染
    - 带一定成簇性
    - 不使用明显周期函数
    - 有少量更强的坏行/坏列
    """
    bias = np.zeros(length, dtype=np.float32)

    stripe_frac = cfg["stripe_frac"]
    cluster_prob = cfg["cluster_prob"]
    bias_std = cfg["bias_std_ratio"] * dyn
    heavy_frac = cfg["heavy_frac"]
    heavy_std = cfg["heavy_std_ratio"] * dyn

    n_stripes = max(1, int(length * stripe_frac))
    chosen = set()

    # 先随机采样一些基础条纹位置
    seeds = rng.choice(length, size=n_stripes, replace=False)

    for idx in seeds:
        chosen.add(int(idx))

        # 一定概率向邻域扩展，形成小簇，更像真实条纹
        if rng.random() < cluster_prob:
            span = int(rng.integers(1, 4))  # 向左右扩展 1~3
            for k in range(1, span + 1):
                if rng.random() < 0.7 and idx - k >= 0:
                    chosen.add(int(idx - k))
                if rng.random() < 0.7 and idx + k < length:
                    chosen.add(int(idx + k))

    chosen = np.array(sorted(chosen), dtype=np.int32)

    if len(chosen) > 0:
        # 普通条纹偏移：逐行/列随机，不规律
        # 用 Laplace 分布比 Gaussian 更容易出尖一点的异常
        bias[chosen] = rng.laplace(loc=0.0, scale=bias_std, size=len(chosen)).astype(np.float32)

        # 再叠加一点局部随机抖动，避免“过于平滑”
        bias[chosen] += rng.normal(0.0, bias_std * 0.25, size=len(chosen)).astype(np.float32)

    # 少量更强的坏行/坏列
    n_heavy = max(0, int(length * heavy_frac))
    if n_heavy > 0:
        heavy_idx = rng.choice(length, size=n_heavy, replace=False)
        heavy_val = rng.laplace(loc=0.0, scale=heavy_std, size=n_heavy).astype(np.float32)
        bias[heavy_idx] += heavy_val

    return bias


def add_ir_stripe_noise(arr: np.ndarray, level: str, direction: str, rng: np.random.Generator):
    cfg = LEVEL_CONFIGS[level]
    lo, hi, dyn = get_range(arr)

    arr_f = arr.astype(np.float32).copy()

    if arr_f.ndim == 2:
        h, w = arr_f.shape
        is_gray = True
    elif arr_f.ndim == 3:
        h, w, c = arr_f.shape
        is_gray = False
    else:
        raise ValueError(f"Unsupported image shape: {arr_f.shape}")

    real_direction = choose_direction(direction, rng)

    if real_direction == "vertical":
        # 竖条纹 = 某些列异常
        col_bias = generate_sparse_stripe_bias(w, dyn, cfg, rng)
        if is_gray:
            arr_f += col_bias[None, :]
        else:
            arr_f += col_bias[None, :, None]

    elif real_direction == "horizontal":
        # 横条纹 = 某些行异常
        row_bias = generate_sparse_stripe_bias(h, dyn, cfg, rng)
        if is_gray:
            arr_f += row_bias[:, None]
        else:
            arr_f += row_bias[:, None, None]

    arr_f = np.clip(arr_f, lo, hi)

    if np.issubdtype(arr.dtype, np.integer):
        arr_f = np.rint(arr_f).astype(arr.dtype)
    else:
        arr_f = arr_f.astype(arr.dtype)

    return arr_f


def save_image(arr: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(out_path)


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input dir not found: {input_dir}")

    rng = np.random.default_rng(args.seed)
    image_paths = list(list_images(input_dir, args.recursive))

    if not image_paths:
        print("No images found.")
        return

    # 原图不会被修改
    # 输出结构：
    # output_dir/
    #   mild/
    #   moderate/
    #   severe/
    for img_path in image_paths:
        rel_path = img_path.relative_to(input_dir)
        img = Image.open(img_path)
        arr = np.array(img)

        for level in ["mild", "moderate", "severe"]:
            degraded = add_ir_stripe_noise(arr, level, args.direction, rng)
            out_path = output_dir / level / rel_path
            save_image(degraded, out_path)

        print(f"Processed: {img_path}")

    print("Done.")
    print("Original images are unchanged.")
    print(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()