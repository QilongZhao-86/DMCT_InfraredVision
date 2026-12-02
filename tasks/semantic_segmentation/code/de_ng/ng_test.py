#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import math
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torchvision.utils import save_image
from PIL import Image


# -----------------------------
# IO helpers
# -----------------------------
def is_image_file(p: Path) -> bool:
    return p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]


def pil_to_np(pil_img: Image.Image) -> np.ndarray:
    if pil_img.mode in ("RGBA", "LA"):
        pil_img = pil_img.convert("RGB")
    elif pil_img.mode not in ("RGB", "L"):
        pil_img = pil_img.convert("RGB")
    return np.array(pil_img)


def to_torch_chw_float01(img_np: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(img_np)
    if x.ndim == 2:
        x = x.unsqueeze(-1)
    x = x.permute(2, 0, 1).contiguous()  # CHW
    if x.dtype == torch.uint8:
        x = x.float() / 255.0
    else:
        x = x.float()
        if x.max() > 1.5:
            x = x / 255.0
    return x


# -----------------------------
# Degradations
# -----------------------------
def lr_degrade(x: torch.Tensor,
               scale: int = 2,
               mode=TF.InterpolationMode.BICUBIC) -> torch.Tensor:
    c, h, w = x.shape
    nh = max(1, h // scale)
    nw = max(1, w // scale)

    y = TF.resize(
        x,
        [nh, nw],
        interpolation=mode,
        antialias=True
    )

    return torch.clamp(y, 0.0, 1.0)

def striped_noise_directional(x: torch.Tensor, strength: float = 0.5, angle_deg: float = 0.0) -> torch.Tensor:
    """
    方向可控条纹噪声：
      angle_deg=0   -> 竖条纹
      angle_deg=90  -> 横条纹
      angle_deg=45  -> 斜条纹（45度）
    strength: 0~1
    """
    g = float(max(0.0, min(1.0, strength)))

    # 强度映射（severe会更明显）
    base_std = 0.005
    max_std = 0.05
    std = base_std + g * (max_std - base_std)

    c, h, w = x.shape
    device = x.device

    yy, xx = torch.meshgrid(
        torch.arange(h, device=device),
        torch.arange(w, device=device),
        indexing="ij"
    )

    ang = math.radians(angle_deg)
    vx, vy = math.cos(ang), math.sin(ang)
    proj = xx * vx + yy * vy  # [H,W]

    proj = proj - proj.min()
    proj = proj / (proj.max() + 1e-6)

    K = int(max(h, w))
    idx = torch.clamp((proj * (K - 1)).long(), 0, K - 1)

    noise_1d = torch.normal(mean=0.0, std=std, size=(K,), device=device)
    noise_2d = noise_1d[idx]  # [H,W]

    y = x + noise_2d.unsqueeze(0)
    return torch.clamp(y, 0.0, 1.0)


def blend_out(x0: torch.Tensor, x_deg: torch.Tensor, a: float, b: float, clamp: bool = True) -> torch.Tensor:
    out = a * x0 + b * x_deg
    return torch.clamp(out, 0.0, 1.0) if clamp else out


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Generate degradation folder tree: lr_x2, lr_x4, stripe/{mild,moderate,severe} (ALL by default)"
    )
    parser.add_argument("--in-dir", required=True, type=str, help="Input image folder")
    parser.add_argument("--out-dir", required=True, type=str, help="Output root folder (create lr_x2/lr_x4/stripe/...)")
    parser.add_argument("--recursive", action="store_true", help="Recursively process subfolders")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")

    # blend
    parser.add_argument("--blend", type=float, nargs=2, default=(0.3, 0.7), metavar=("A", "B"),
                        help="Blend weights: out = A*orig + B*degraded")
    parser.add_argument("--no-clamp", action="store_true", help="Disable clamp to [0,1] after blend")

    # stripe strengths (mild/moderate/severe)
    parser.add_argument("--stripe-mild", type=float, default=0.25, help="Stripe strength for mild (0~1)")
    parser.add_argument("--stripe-moderate", type=float, default=0.55, help="Stripe strength for moderate (0~1)")
    parser.add_argument("--stripe-severe", type=float, default=0.90, help="Stripe strength for severe (0~1)")

    # stripe angles
    parser.add_argument("--stripe-angle-mild", type=float, default=0.0,
                        help="Stripe angle for mild. Default 0 (vertical).")
    parser.add_argument("--stripe-angle-moderate", type=float, default=90.0,
                        help="Stripe angle for moderate. Default 90 (horizontal).")

    # severe: random vertical/horizontal per image
    parser.add_argument("--severe-rand-hv", action="store_true",
                        help="If set, severe randomly chooses 0 or 90 degrees per image (recommended). Default ON.")
    parser.set_defaults(severe_rand_hv=True)  # 默认开启

    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    in_dir = Path(args.in_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if not in_dir.exists():
        print(f"[ERROR] in-dir not found: {in_dir}", file=sys.stderr)
        sys.exit(1)

    # collect images
    if args.recursive:
        files = [p for p in in_dir.rglob("*") if p.is_file() and is_image_file(p)]
    else:
        files = [p for p in in_dir.glob("*") if p.is_file() and is_image_file(p)]

    if not files:
        print("[WARN] No image files found.")
        return

    A, B = args.blend
    clamp = (not args.no_clamp)

    stripe_strength_map = {
        "mild": float(args.stripe_mild),
        "moderate": float(args.stripe_moderate),
        "severe": float(args.stripe_severe),
    }

    print("[INFO] Input :", str(in_dir))
    print("[INFO] Output:", str(out_root))
    print("[INFO] Generate: lr_x2, lr_x4, stripe/mild|moderate|severe (ALL)")
    print(f"[INFO] blend=({A},{B}) clamp={clamp} recursive={args.recursive}")
    print(f"[INFO] stripe strengths: {stripe_strength_map}")
    print(f"[INFO] mild angle={args.stripe_angle_mild}, moderate angle={args.stripe_angle_moderate}")
    print(f"[INFO] severe random HV (0/90) per image: {args.severe_rand_hv}\n")

    for src in files:
        rel = src.relative_to(in_dir)

        try:
            pil = Image.open(src)
            img_np = pil_to_np(pil)
            x0 = to_torch_chw_float01(img_np)

            # -------- lr_x2 --------
            dst = out_root / "lr_x2" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            x_lr = lr_degrade(x0, scale=2)
            save_image(x_lr.cpu(), str(dst))
            print(f"[OK] lr_x2           {src} -> {dst}")

            # -------- lr_x4 --------
            dst = out_root / "lr_x4" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            x_lr = lr_degrade(x0, scale=4)
            save_image(x_lr.cpu(), str(dst))
            print(f"[OK] lr_x4           {src} -> {dst}")

            # -------- stripe/mild --------
            dst = out_root / "stripe" / "mild" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            x_st = striped_noise_directional(
                x0, strength=stripe_strength_map["mild"], angle_deg=args.stripe_angle_mild
            )
            out = blend_out(x0, x_st, A, B, clamp=clamp)
            save_image(out.cpu(), str(dst))
            print(f"[OK] stripe/mild     {src} -> {dst}")

            # -------- stripe/moderate --------
            dst = out_root / "stripe" / "moderate" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            x_st = striped_noise_directional(
                x0, strength=stripe_strength_map["moderate"], angle_deg=args.stripe_angle_moderate
            )
            out = blend_out(x0, x_st, A, B, clamp=clamp)
            save_image(out.cpu(), str(dst))
            print(f"[OK] stripe/moderate {src} -> {dst}")

            # -------- stripe/severe (random HV) --------
            dst = out_root / "stripe" / "severe" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)

            if args.severe_rand_hv:
                angle = 0.0 if random.random() < 0.5 else 90.0
            else:
                angle = 0.0

            x_st = striped_noise_directional(
                x0, strength=stripe_strength_map["severe"], angle_deg=angle
            )
            out = blend_out(x0, x_st, A, B, clamp=clamp)
            save_image(out.cpu(), str(dst))
            hv = "V(0)" if angle == 0.0 else "H(90)"
            print(f"[OK] stripe/severe[{hv}] {src} -> {dst}")

        except Exception as e:
            print(f"[FAIL] {src}  error={repr(e)}", file=sys.stderr)

    print("\n[DONE] Tree saved to:", str(out_root))


if __name__ == "__main__":
    main()