import os
import shutil
import glob
import random

# ========= 配置 =========
data_root = "./data/ms2thermal"
seq = "_2021-08-13-22-36-41"
split_ratio = 0.8
seed = 42
use_refine = True  # train用 depth_filtered_myrefine
# =======================

random.seed(seed)

# 路径
sync_src = os.path.join(data_root, "sync_data", seq)
depth_src = os.path.join(data_root, "proj_depth", seq)

sync_train = sync_src + "_train"
sync_val = sync_src + "_val"

depth_train = depth_src + "_train"
depth_val = depth_src + "_val"

# 创建目录
def make_dirs(base):
    os.makedirs(os.path.join(base, "nir", "img_left"), exist_ok=True)

def make_depth_dirs(base):
    sub = "depth_filtered_myrefine" if use_refine else "depth_filtered"
    os.makedirs(os.path.join(base, "nir", sub), exist_ok=True)

make_dirs(sync_train)
make_dirs(sync_val)
make_depth_dirs(depth_train)
make_depth_dirs(depth_val)

# 获取所有帧
img_dir = os.path.join(sync_src, "nir", "img_left")
imgs = sorted(glob.glob(os.path.join(img_dir, "*.png")))

print(f"Total frames: {len(imgs)}")

# 打乱 + 划分
random.shuffle(imgs)
split_idx = int(len(imgs) * split_ratio)

train_imgs = imgs[:split_idx]
val_imgs = imgs[split_idx:]

print(f"Train: {len(train_imgs)}, Val: {len(val_imgs)}")

# depth目录
depth_sub = "depth_filtered_myrefine" if use_refine else "depth_filtered"
depth_dir = os.path.join(depth_src, "nir", depth_sub)

# ====== 复制函数 ======
def copy_set(img_list, sync_dst, depth_dst):
    for img_path in img_list:
        filename = os.path.basename(img_path)

        # image
        dst_img = os.path.join(sync_dst, "nir", "img_left", filename)
        shutil.copy(img_path, dst_img)

        # depth
        depth_path = os.path.join(depth_dir, filename)
        dst_depth = os.path.join(depth_dst, "nir", depth_sub, filename)
        shutil.copy(depth_path, dst_depth)

# 执行复制
print("Copying train...")
copy_set(train_imgs, sync_train, depth_train)

print("Copying val...")
copy_set(val_imgs, sync_val, depth_val)

# ====== 写 split 文件 ======
train_list = os.path.join(data_root, "train_list.txt")
val_list = os.path.join(data_root, "val_list.txt")

with open(train_list, "w") as f:
    f.write(seq + "_train\n")

with open(val_list, "w") as f:
    f.write(seq + "_val\n")

print("Done! ✅")