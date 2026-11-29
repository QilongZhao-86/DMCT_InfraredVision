import os
import glob
import argparse
from typing import Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

from albumentations import Lambda, GaussianBlur, RandomBrightnessContrast, Compose


# -------------------------
# Utility
# -------------------------
def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _odd_int(x: int, min_v: int = 3, max_v: int = 99) -> int:
    x = int(_clamp(x, min_v, max_v))
    if x % 2 == 0:
        x += 1
    return int(_clamp(x, min_v, max_v))


def list_images(root: str, recursive: bool = True):
    exts = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"]
    paths = []
    if recursive:
        for e in exts:
            paths.extend(glob.glob(os.path.join(root, f"**/*.{e}"), recursive=True))
            paths.extend(glob.glob(os.path.join(root, f"**/*.{e.upper()}"), recursive=True))
    else:
        for e in exts:
            paths.extend(glob.glob(os.path.join(root, f"*.{e}")))
            paths.extend(glob.glob(os.path.join(root, f"*.{e.upper()}")))
    return sorted(paths)


# -------------------------
# Degradations
# -------------------------
def stripe_noise(image: np.ndarray, strength: float = 1.0, **params) -> np.ndarray:
    """
    简单条纹噪声（支持 2D/3D）
    strength: 0~2（建议），越大条纹越明显
    """
    if strength <= 0:
        return image

    img = image.astype(np.float32)
    if img.ndim == 2:
        h, w = img.shape
        c = None
    elif img.ndim == 3:
        h, w, c = img.shape
    else:
        raise ValueError(f"stripe_noise expects 2D or 3D array, got {img.shape}")

    # 条纹参数：频率/方向/幅度
    amp = 8.0 * strength          # 幅度（像素值）
    freq = np.random.uniform(6.0, 24.0)  # 条纹周期
    direction = np.random.choice(["v", "h"])  # v: 垂直条纹; h: 水平条纹
    phase = np.random.uniform(0, 2 * np.pi)

    if direction == "v":
        x = np.arange(w, dtype=np.float32)[None, :]
        pattern = np.sin(2 * np.pi * x / freq + phase) * amp  # [1, W]
        pattern = np.repeat(pattern, h, axis=0)              # [H, W]
    else:
        y = np.arange(h, dtype=np.float32)[:, None]
        pattern = np.sin(2 * np.pi * y / freq + phase) * amp  # [H, 1]
        pattern = np.repeat(pattern, w, axis=1)              # [H, W]

    if img.ndim == 3:
        pattern = pattern[..., None]  # [H, W, 1]

    out = np.clip(img + pattern, 0, 255).astype(np.uint8)
    return out


def nonuniformity_optical(image: np.ndarray, strength: float = 1.0, **params) -> np.ndarray:
    """
    非均匀光学噪声（支持 2D/3D）
    strength 控制整体强度（0~2 建议）
    """
    if strength <= 0:
        return image

    # 1) 根据维度安全取 H, W
    if image.ndim == 2:
        h, w = image.shape
    elif image.ndim == 3:
        h, w, _ = image.shape
    else:
        raise ValueError(f"nonuniformity_optical expects 2D or 3D array, got shape {image.shape}")

    # 2) 生成 [H,W] mask
    noise = np.ones((h, w), dtype="float32")
    idx_h = np.expand_dims(np.arange(1, h + 1), 1)
    idx_w = np.expand_dims(np.arange(1, w + 1), 0)

    # 原始 delta ~ [15, 75]，现在按 strength 缩放
    delta_min = int(_clamp(15 * strength, 0, 255))
    delta_max = int(_clamp(75 * strength, 0, 255))
    if delta_max < delta_min:
        delta_max = delta_min

    delta = np.random.randint(delta_min, delta_max + 1) if delta_max > 0 else 0
    ch = np.random.randint(h)
    cw = np.random.randint(w)

    p = (np.abs(idx_h - ch) ** 2 + np.abs(idx_w - cw) ** 2) ** 0.5
    p /= (np.max(p) + 1e-6)
    noise *= p
    noise = np.cos(noise * np.pi / 2) ** 4  # [H, W]

    if image.ndim == 3:
        noise = noise[..., None]  # [H, W, 1]

    img_f = image.astype("float32")
    if np.random.rand() < 0.5:
        img_corrupt = np.clip(img_f + noise * delta, 0, 255)
    else:
        img_corrupt = np.clip(img_f + (1.0 - noise) * delta, 0, 255)

    return img_corrupt.astype("uint8")


def make_LC(strength: float = 1.0):
    """
    strength=0: 不做
    strength=1: 近似你原来的范围
    """
    strength = float(strength)
    if strength <= 0:
        return Compose([], p=1.0)

    # 原始：brightness (0.2,0.4), contrast (-0.8,-0.2)
    b0, b1 = 0.2 * strength, 0.4 * strength
    c0, c1 = -0.8 * strength, -0.2 * strength

    # albumentations 期望在 [-1,1] 内更合理
    b0, b1 = _clamp(b0, -1.0, 1.0), _clamp(b1, -1.0, 1.0)
    c0, c1 = _clamp(c0, -1.0, 1.0), _clamp(c1, -1.0, 1.0)

    return RandomBrightnessContrast(
        brightness_limit=(min(b0, b1), max(b0, b1)),
        contrast_limit=(min(c0, c1), max(c0, c1)),
        p=1.0
    )


def make_Blur(strength: float = 1.0):
    """
    strength=0: 不做
    strength=1: blur_limit(7,23), sigma(1,3)
    """
    strength = float(strength)
    if strength <= 0:
        return Compose([], p=1.0)

    # 按强度缩放 kernel/sigma（并保证 odd）
    k_min = _odd_int(round(7 * strength))
    k_max = _odd_int(round(23 * strength))
    if k_max < k_min:
        k_max = k_min

    s_min = max(0.1, 1.0 * strength)
    s_max = max(s_min, 3.0 * strength)

    return Compose([
        GaussianBlur(blur_limit=(k_min, k_max), sigma_limit=(s_min, s_max), p=1.0)
    ], p=1.0)


def make_Noise(strength: float = 1.0):
    """
    ✅ 已去掉 GaussNoise
    只保留：nonuniformity_optical + stripe_noise
    """
    strength = float(strength)
    if strength <= 0:
        return Compose([], p=1.0)

    return Compose([
        Lambda(image=lambda img, **p: nonuniformity_optical(img, strength=strength), p=1.0),
        Lambda(image=lambda img, **p: stripe_noise(img, strength=strength), p=1.0),
    ], p=1.0)


def degrade_one(img_np: np.ndarray, lc_s: float, blur_s: float, noise_s: float) -> np.ndarray:
    # 顺序：LC -> Blur -> Noise（与原 create_corrupt 一致）
    x = {"image": img_np}
    x = make_LC(lc_s)(**x)
    x = make_Blur(blur_s)(**x)
    x = make_Noise(noise_s)(**x)
    return x["image"]


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", type=str, default="data/HM-TIR/test", help="GT 图片目录")
    parser.add_argument("--out_dir", type=str, default="data/degraded", help="输出降质图片目录")
    parser.add_argument("--lc_strength", type=float, default=1.0, help="亮度/对比度降质强度（0=关闭）")
    parser.add_argument("--blur_strength", type=float, default=1.0, help="模糊降质强度（0=关闭）")
    parser.add_argument("--noise_strength", type=float, default=1.0, help="噪声降质强度（0=关闭；含非均匀光照+条纹）")
    parser.add_argument("--recursive", action="store_true", help="递归扫描子目录（保留相对目录结构）")
    args = parser.parse_args()

    gt_dir = os.path.abspath(args.gt_dir)
    out_dir = os.path.abspath(args.out_dir)

    paths = list_images(gt_dir, recursive=args.recursive)
    if len(paths) == 0:
        raise FileNotFoundError(f"No images found in gt_dir: {gt_dir}")

    for in_path in tqdm(paths, desc="Degrading"):
        # 保持相对路径（递归时）
        rel = os.path.relpath(in_path, gt_dir) if args.recursive else os.path.basename(in_path)
        out_path = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        # 你原始代码 convert('L')：这里也保持灰度处理
        img = Image.open(in_path).convert("L")
        img_np = np.array(img, dtype=np.uint8)

        out_np = degrade_one(
            img_np,
            lc_s=args.lc_strength,
            blur_s=args.blur_strength,
            noise_s=args.noise_strength
        )

        Image.fromarray(out_np).convert("L").save(out_path)

    print(f"Done. Saved degraded images to: {out_dir}")
    print(f"Strengths: LC={args.lc_strength}, Blur={args.blur_strength}, Noise={args.noise_strength}")


if __name__ == "__main__":
    main()
