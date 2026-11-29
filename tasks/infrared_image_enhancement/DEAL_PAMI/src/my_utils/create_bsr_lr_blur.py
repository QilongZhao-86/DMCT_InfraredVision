import os
import glob
import argparse

import numpy as np
from PIL import Image
from tqdm import tqdm

from albumentations import GaussianBlur, Compose


EXTS = ("png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp")


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _odd_int(x: int, min_v: int = 3, max_v: int = 99) -> int:
    x = int(_clamp(x, min_v, max_v))
    if x % 2 == 0:
        x += 1
    return int(_clamp(x, min_v, max_v))


def list_images(root: str, recursive: bool = True):
    pats = [f"**/*.{e}" for e in EXTS] if recursive else [f"*.{e}" for e in EXTS]
    out = []
    for p in pats:
        out.extend(glob.glob(os.path.join(root, p), recursive=recursive))
        out.extend(glob.glob(os.path.join(root, p.upper()), recursive=recursive))
    return sorted(out)


def make_Blur(strength: float = 1.0):
    strength = float(strength)
    if strength <= 0:
        return Compose([], p=1.0)

    k_min = _odd_int(round(7 * strength))
    k_max = _odd_int(round(23 * strength))
    if k_max < k_min:
        k_max = k_min

    s_min = max(0.1, 1.0 * strength)
    s_max = max(s_min, 3.0 * strength)

    return Compose([GaussianBlur(blur_limit=(k_min, k_max), sigma_limit=(s_min, s_max), p=1.0)], p=1.0)


def downsample_bilinear(img: np.ndarray, scale: int) -> np.ndarray:
    if scale not in (2, 4):
        raise ValueError("sr_scale must be 2 or 4")

    pil = Image.fromarray(img, mode="L") if img.ndim == 2 else Image.fromarray(img)
    w, h = pil.size
    dw, dh = max(1, w // scale), max(1, h // scale)

    resample = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
    lr = pil.resize((dw, dh), resample=resample)
    out = np.array(lr)
    return out.astype(np.uint8, copy=False)


def degrade_one(img: np.ndarray, blur_strength: float, sr_scale: int) -> np.ndarray:
    x = {"image": img}
    x = make_Blur(blur_strength)(**x)
    blurred = x["image"]
    return downsample_bilinear(blurred, sr_scale)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt_dir", type=str, default="data/HM-TIR/test")
    p.add_argument("--out_dir", type=str, default="data/degraded/lr_x2")
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--sr_scale", type=int, default=2, choices=[2, 4])
    p.add_argument("--blur_strength", type=float, default=1.0)
    args = p.parse_args()

    gt_dir = os.path.abspath(args.gt_dir)
    out_dir = os.path.abspath(args.out_dir)

    paths = list_images(gt_dir, recursive=args.recursive)
    if not paths:
        raise FileNotFoundError(f"No images found in: {gt_dir}")

    for in_path in tqdm(paths, desc="BSR+Blur"):
        rel = os.path.relpath(in_path, gt_dir) if args.recursive else os.path.basename(in_path)
        out_path = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        img = Image.open(in_path).convert("L")
        img_np = np.array(img, dtype=np.uint8)

        out_np = degrade_one(img_np, blur_strength=args.blur_strength, sr_scale=args.sr_scale)
        Image.fromarray(out_np, mode="L").save(out_path)

    print(out_dir)


if __name__ == "__main__":
    main()
