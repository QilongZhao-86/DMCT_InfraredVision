#!/usr/bin/env python3
import argparse
import shutil
from pathlib import Path

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def iter_images(img_root: Path):
    for p in img_root.iterdir():
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            yield p

def main():
    parser = argparse.ArgumentParser(
        description="Build a test GT mask folder by copying masks for images from train/val mask pools."
    )
    parser.add_argument("--img-root", required=True, type=str,
                        help="Test image folder, e.g. .../1_de/degrade/lr_x2 (images directly under this folder)")
    parser.add_argument("--src-val", required=True, type=str,
                        help="Val masks folder, e.g. .../data/segmif/ann_dir/val")
    parser.add_argument("--src-train", required=True, type=str,
                        help="Train masks folder, e.g. .../data/segmif/ann_dir/train")
    parser.add_argument("--dst-root", required=True, type=str,
                        help="Destination root, e.g. .../data/segmif/ann_dir")
    parser.add_argument("--dst-name", default=None, type=str,
                        help="Destination folder name. Default: test_<basename(img-root)>")
    parser.add_argument("--prefer", default="val", choices=["val", "train"],
                        help="If both val/train contain the mask, which one to prefer.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only print what would be copied, do not actually copy.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing files in destination.")
    args = parser.parse_args()

    img_root = Path(args.img_root)
    src_val = Path(args.src_val)
    src_train = Path(args.src_train)
    dst_root = Path(args.dst_root)

    if not img_root.exists():
        raise FileNotFoundError(f"img-root not found: {img_root}")
    if not src_val.exists():
        raise FileNotFoundError(f"src-val not found: {src_val}")
    if not src_train.exists():
        raise FileNotFoundError(f"src-train not found: {src_train}")
    dst_root.mkdir(parents=True, exist_ok=True)

    dst_dir = dst_root
    dst_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    copied = 0
    missing = 0
    conflicts = 0

    prefer_val = (args.prefer == "val")

    for img_path in iter_images(img_root):
        total += 1
        fname = img_path.name  # assume mask has the same filename

        cand_val = src_val / fname
        cand_train = src_train / fname

        exists_val = cand_val.is_file()
        exists_train = cand_train.is_file()

        if not exists_val and not exists_train:
            missing += 1
            print(f"[MISS] {fname}")
            continue

        # choose source
        if exists_val and exists_train:
            conflicts += 1
            src = cand_val if prefer_val else cand_train
            picked_from = "val" if prefer_val else "train"
            print(f"[BOTH] {fname} (picked {picked_from})")
        else:
            src = cand_val if exists_val else cand_train
            picked_from = "val" if exists_val else "train"

        dst = dst_dir / fname

        if dst.exists() and not args.overwrite:
            print(f"[SKIP] {fname} (already exists in dst; use --overwrite to replace)")
            continue

        if args.dry_run:
            print(f"[COPY] {picked_from}: {src} -> {dst}")
        else:
            shutil.copy2(src, dst)
        copied += 1

    print("\n===== Summary =====")
    print(f"IMG_ROOT : {img_root}")
    print(f"SRC_VAL  : {src_val}")
    print(f"SRC_TRAIN: {src_train}")
    print(f"DST_DIR  : {dst_dir}")
    print(f"total images : {total}")
    print(f"copied masks : {copied}")
    print(f"missing      : {missing}")
    print(f"both-exist   : {conflicts}")
    if total > 0:
        print(f"missing ratio: {missing*100.0/total:.2f}%")

if __name__ == "__main__":
    main()