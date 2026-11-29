import os
import glob
import argparse

import numpy as np
from PIL import Image
from tqdm import tqdm


EXTS = ("png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp")
STRIPE_STRENGTH = {
    "mild": 0.6,
    "moderate": 1.0,
    "severe": 1.6,
    "extreme": 2.3,
}


def list_images(root: str, recursive: bool) -> list[str]:
    pats = [f"**/*.{e}" for e in EXTS] if recursive else [f"*.{e}" for e in EXTS]
    out = []
    for p in pats:
        out.extend(glob.glob(os.path.join(root, p), recursive=recursive))
        out.extend(glob.glob(os.path.join(root, p.upper()), recursive=recursive))
    return sorted(out)


def stripe_noise(img: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0:
        return img

    x = img.astype(np.float32)
    if x.ndim == 2:
        h, w = x.shape
        ch = False
    elif x.ndim == 3:
        h, w, _ = x.shape
        ch = True
    else:
        raise ValueError(f"Expected 2D/3D image, got {x.shape}")

    amp = 8.0 * strength
    freq = np.random.uniform(6.0, 24.0)
    phase = np.random.uniform(0.0, 2.0 * np.pi)

    if np.random.rand() < 0.5:
        t = np.arange(w, dtype=np.float32)[None, :]
        pat = np.sin(2 * np.pi * t / freq + phase) * amp
        pat = np.repeat(pat, h, axis=0)
    else:
        t = np.arange(h, dtype=np.float32)[:, None]
        pat = np.sin(2 * np.pi * t / freq + phase) * amp
        pat = np.repeat(pat, w, axis=1)

    if ch:
        pat = pat[..., None]

    return np.clip(x + pat, 0, 255).astype(np.uint8)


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


def resolve_out_dir(out_dir: str, scale: int, stripe_level: str, auto_suffix: bool) -> str:
    if not auto_suffix:
        return out_dir
    lvl = stripe_level.lower()
    return out_dir.rstrip("/\\") + f"_LRx{scale}_stripe-{lvl}"


def degrade_one(img: np.ndarray, stripe_level: str, scale: int) -> np.ndarray:
    # 下采样 + 条纹
    lr = downsample_bilinear(img, scale)
    s = STRIPE_STRENGTH[stripe_level.lower()]
    return stripe_noise(lr, s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", type=str, default="data/HM-TIR/test_512")
    parser.add_argument("--out_dir", type=str, default="data/degraded")
    parser.add_argument("--recursive", action="store_true")

    parser.add_argument(
        "--stripe_level",
        type=str,
        default="Moderate",
        choices=["mild", "moderate", "severe", "extreme"],
    )
    parser.add_argument("--sr_scale", type=int, default=2, choices=[2, 4])
    parser.add_argument("--auto_suffix", action="store_true")

    args = parser.parse_args()

    gt_dir = os.path.abspath(args.gt_dir)
    out_dir = resolve_out_dir(os.path.abspath(args.out_dir), args.sr_scale, args.stripe_level, args.auto_suffix)

    paths = list_images(gt_dir, args.recursive)
    if not paths:
        raise FileNotFoundError(f"No images found in: {gt_dir}")

    for in_path in tqdm(paths, desc="Degrading"):
        rel = os.path.relpath(in_path, gt_dir) if args.recursive else os.path.basename(in_path)
        out_path = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        img = Image.open(in_path).convert("L")
        out = degrade_one(np.array(img, dtype=np.uint8), args.stripe_level, args.sr_scale)
        Image.fromarray(out, mode="L").save(out_path)

    print(out_dir)


if __name__ == "__main__":
    main()
