import os
import argparse
from PIL import Image
from tqdm import tqdm

RESAMPLE_MAP = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def upscale_image(img, scale, method):
    w, h = img.size
    new_size = (int(w * scale), int(h * scale))
    return img.resize(new_size, RESAMPLE_MAP[method])


def process_folder(input_dir, output_dir, scale, method):
    os.makedirs(output_dir, exist_ok=True)

    files = [
        f for f in os.listdir(input_dir)
        if os.path.isfile(os.path.join(input_dir, f))
        and os.path.splitext(f)[1].lower() in VALID_EXTS
    ]

    if not files:
        print("输入文件夹里没有找到支持的图片。")
        return

    for fname in tqdm(files, desc="Upscaling"):
        in_path = os.path.join(input_dir, fname)
        out_path = os.path.join(output_dir, fname)

        try:
            with Image.open(in_path) as img:
                img = img.convert("RGB")
                upscaled = upscale_image(img, scale, method)
                upscaled.save(out_path)
        except Exception as e:
            print(f"处理失败: {fname}, error: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="普通插值批量上采样脚本")
    parser.add_argument("--input", type=str,default="./degrade_test/lr_x4", help="输入文件夹")
    parser.add_argument("--output", type=str,default="./super/our_x4/bi",help="输出文件夹")
    parser.add_argument("--scale", type=float, default=4.0, help="放大倍数，例如 2 或 4")
    parser.add_argument(
        "--method",
        type=str,
        default="bicubic",
        choices=["nearest", "bilinear", "bicubic", "lanczos"],
        help="插值方法"
    )

    args = parser.parse_args()

    process_folder(
        input_dir=args.input,
        output_dir=args.output,
        scale=args.scale,
        method=args.method
    )