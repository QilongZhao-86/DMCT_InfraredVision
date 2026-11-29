import os
from PIL import Image
from torchvision import transforms as T

def resize_images(
    input_dir,
    output_dir,
    crop_size
):
    os.makedirs(output_dir, exist_ok=True)

    resize = T.Resize(
        (crop_size, crop_size),
        interpolation=T.InterpolationMode.BICUBIC
    )

    valid_ext = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    for filename in os.listdir(input_dir):
        if not filename.lower().endswith(valid_ext):
            continue

        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)

        try:
            img = Image.open(input_path).convert("RGB")
            img = resize(img)
            img.save(output_path)
            print(f"Resized: {filename}")
        except Exception as e:
            print(f"Failed: {filename}, error: {e}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Resize an image folder to a square resolution.")
    parser.add_argument("--input_dir", default="data/HM-TIR/test", help="Source image directory")
    parser.add_argument("--output_dir", default="data/HM-TIR/test_512", help="Destination directory")
    parser.add_argument("--crop_size", type=int, default=512)
    args = parser.parse_args()

    resize_images(args.input_dir, args.output_dir, args.crop_size)
