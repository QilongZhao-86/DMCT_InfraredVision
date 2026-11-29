import os
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from functools import partial
from albumentations import Compose, Lambda
from albumentations.augmentations.blur.transforms import GaussianBlur


# -----------------------------
# Noise level presets
# -----------------------------
NOISE_PRESETS = {
    "mild": {
        "stripe_g": (0.01, 0.04),   # multiplicative noise std range
        "stripe_b": (1.0, 3.0),     # additive noise std range
        "nonuni_delta": (10, 30),   # illumination delta range
        "blur_limit": (3, 9),
        "sigma_limit": (0.5, 1.2),
    },
    "moderate": {
        "stripe_g": (0.03, 0.10),
        "stripe_b": (3.0, 8.0),
        "nonuni_delta": (20, 60),
        "blur_limit": (7, 23),
        "sigma_limit": (1.0, 3.0),
    },
    "severe": {
        "stripe_g": (0.08, 0.20),
        "stripe_b": (8.0, 18.0),
        "nonuni_delta": (50, 110),
        "blur_limit": (15, 45),
        "sigma_limit": (2.0, 6.0),
    },
}


# -----------------------------
# Corruption functions (now param-controlled)
# -----------------------------
def stripe_noise(image, stripe_g=(0.03, 0.10), stripe_b=(3.0, 8.0), **params):
    """
    stripe_g: (min_std, max_std) for multiplicative noise
    stripe_b: (min_std, max_std) for additive noise
    """
    g_min, g_max = stripe_g
    b_min, b_max = stripe_b

    if random.random() < 0.5:
        # vertical stripes
        g = np.random.randn(1, image.shape[1]) * (np.random.rand() * (g_max - g_min) + g_min)
        b = np.random.randn(1, image.shape[1]) * (np.random.rand() * (b_max - b_min) + b_min)
    else:
        # horizontal stripes
        g = np.random.randn(image.shape[0], 1) * (np.random.rand() * (g_max - g_min) + g_min)
        b = np.random.randn(image.shape[0], 1) * (np.random.rand() * (b_max - b_min) + b_min)

    if image.ndim == 3:
        g = np.expand_dims(g, -1)
        b = np.expand_dims(b, -1)

    noise = image * g + b
    image = np.clip(image.astype("float32") + noise.astype("float32"), 0, 255).astype("uint8")
    return image


def nonuniformity_optical(image, nonuni_delta=(20, 60), **params):
    """
    nonuni_delta: (min_delta, max_delta)
    """
    if image.ndim == 2:
        h, w = image.shape
    elif image.ndim == 3:
        h, w, _ = image.shape
    else:
        raise ValueError(f"nonuniformity_optical expects 2D or 3D array, got shape {image.shape}")

    d_min, d_max = nonuni_delta
    delta = np.random.randint(d_min, d_max + 1)

    noise = np.ones((h, w), dtype="float32")
    idx_h = np.expand_dims(np.arange(1, h + 1), 1)
    idx_w = np.expand_dims(np.arange(1, w + 1), 0)

    ch = np.random.randint(h)
    cw = np.random.randint(w)

    p = (np.abs(idx_h - ch) ** 2 + np.abs(idx_w - cw) ** 2) ** 0.5
    p /= np.max(p)
    noise *= p
    noise = np.cos(noise * np.pi / 2) ** 4

    if image.ndim == 3:
        noise = np.expand_dims(noise, axis=-1)

    img_f = image.astype("float32")
    if np.random.rand() < 0.5:
        img_corrupt = np.clip(img_f + noise * delta, 0, 255)
    else:
        img_corrupt = np.clip(img_f + (1.0 - noise) * delta, 0, 255)

    return img_corrupt.astype("uint8")


# -----------------------------
# Albumentations build
# -----------------------------
def build_corrupt_transform(noise_level: str):
    lvl = noise_level.lower()
    if lvl not in NOISE_PRESETS:
        raise ValueError(f"Unknown noise_level={noise_level}, choose from {list(NOISE_PRESETS.keys())}")

    cfg = NOISE_PRESETS[lvl]

    nonuni_fn = partial(nonuniformity_optical, nonuni_delta=cfg["nonuni_delta"])
    stripe_fn = partial(stripe_noise, stripe_g=cfg["stripe_g"], stripe_b=cfg["stripe_b"])

    return Compose([
        GaussianBlur(
            blur_limit=cfg["blur_limit"],
            sigma_limit=cfg["sigma_limit"],
            p=1.0
        ),
        Lambda(image=nonuni_fn, p=1.0),
        Lambda(image=stripe_fn, p=1.0),
    ], p=1.0)


# -----------------------------
# File utilities
# -----------------------------
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def iter_images(root_dir: Path):
    for p in root_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            yield p


def ensure_parent_dir(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Create corrupted images from gt_dir and save to output_dir "
                    "(no LC, no GaussNoise; noise levels: mild/moderate/severe)."
    )
    parser.add_argument("--gt_dir", type=str, required=True, help="Ground-truth image directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--mode", type=str, default="L",
                        choices=["L", "RGB"],
                        help="Convert images to grayscale (L) or RGB before corruption. Default: L")
    parser.add_argument("--noise_level", type=str, default="moderate",
                        choices=["mild", "moderate", "severe"],
                        help="Noise severity preset. Default: moderate")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    args = parser.parse_args()

    gt_dir = Path(args.gt_dir)
    out_dir = Path(args.output_dir)

    if not gt_dir.exists():
        raise FileNotFoundError(f"gt_dir not found: {gt_dir}")

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    transform = build_corrupt_transform(args.noise_level)

    img_paths = list(iter_images(gt_dir))
    if len(img_paths) == 0:
        print(f"[WARN] No images found in {gt_dir}")
        return

    print(f"[INFO] Found {len(img_paths)} images")
    print(f"[INFO] Noise level: {args.noise_level}")
    print(f"[INFO] Saving to: {out_dir}")

    for src_path in tqdm(img_paths, desc="Corrupting"):
        rel_path = src_path.relative_to(gt_dir)
        dst_path = out_dir / rel_path

        ensure_parent_dir(dst_path)

        img = Image.open(src_path).convert(args.mode)
        img_np = np.array(img, dtype=np.uint8)

        aug = transform(image=img_np)["image"]

        out_img = Image.fromarray(aug).convert(args.mode)
        out_img.save(dst_path)

    print("[INFO] Done.")


if __name__ == "__main__":
    main()
