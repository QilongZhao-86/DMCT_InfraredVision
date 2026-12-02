import os
import shutil
from pathlib import Path

SRC_SYNC = Path("./sync_data")
SRC_PROJ = Path("./proj_depth")
DST_ROOT = Path("./ms2thermal_formatted")

SEQS = [
    "_2021-08-13-22-36-41",
]

# 只整理左目
INTENSITY_MAP = {
    "rgb": "img_left",
    "nir": "img_left",
    "thr": "img_left",
}

DEPTH_CANDIDATES = {
    "rgb": {
        "depth": ["depth"],
        "depth_multi": ["depth_multi"],
        "depth_filtered": ["depth_filtered_myrefine", "depth_filtered"],
    },
    "nir": {
        "depth": ["depth"],
        "depth_multi": ["depth_multi"],
        "depth_filtered": ["depth_filtered_myrefine", "depth_filtered"],
    },
    "thr": {
        "depth": ["depth"],
        "depth_multi": ["depth_multi"],
        "depth_filtered": ["depth_filtered_myrefine", "depth_filtered"],
    },
}

def safe_symlink(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    os.symlink(src, dst)

def safe_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)

def first_existing(base: Path, names):
    for n in names:
        p = base / n
        if p.exists():
            return p
    return None

def build_seq(seq: str):
    sync_seq = SRC_SYNC / seq
    proj_seq = SRC_PROJ / seq
    dst_seq = DST_ROOT / seq

    if not sync_seq.exists():
        print(f"[skip] sync seq missing: {sync_seq}")
        return
    if not proj_seq.exists():
        print(f"[skip] proj seq missing: {proj_seq}")
        return

    print(f"[build] {seq}")

    # 顶层文件
    for name in ["calib.npy", "readme.txt"]:
        src = sync_seq / name
        if src.exists():
            safe_symlink(src, dst_seq / name)

    for name in ["gps_imu"]:
        src = sync_seq / name
        if src.exists():
            safe_symlink(src, dst_seq / name)

    for modal in ["rgb", "nir", "thr"]:
        dst_modal = dst_seq / modal
        dst_modal.mkdir(parents=True, exist_ok=True)

        # intensity / intensity_multi 来自 sync_data
        img_left_dir = sync_seq / modal / INTENSITY_MAP[modal]
        if img_left_dir.exists():
            safe_symlink(img_left_dir, dst_modal / "intensity")
            safe_symlink(img_left_dir, dst_modal / "intensity_multi")
        else:
            print(f"  [warn] missing intensity source: {img_left_dir}")

        # depth / depth_multi / depth_filtered 来自 proj_depth
        proj_modal = proj_seq / modal
        if not proj_modal.exists():
            print(f"  [warn] missing proj modal: {proj_modal}")
            continue

        for target_name, candidates in DEPTH_CANDIDATES[modal].items():
            src_depth = first_existing(proj_modal, candidates)
            if src_depth is not None:
                safe_symlink(src_depth, dst_modal / target_name)
            else:
                print(f"  [warn] missing {modal}/{target_name}, candidates={candidates}")

def main():
    DST_ROOT.mkdir(parents=True, exist_ok=True)
    for seq in SEQS:
        build_seq(seq)
    print(f"[done] output at: {DST_ROOT}")

if __name__ == "__main__":
    main()