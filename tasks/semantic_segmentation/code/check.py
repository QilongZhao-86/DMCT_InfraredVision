# import os
# import numpy as np
# from PIL import Image
# from tqdm import tqdm

# def scan_labels_folder(mask_root, suffix='.png'):
#     if not os.path.exists(mask_root):
#         print(f"错误: 找不到标签目录 {mask_root}")
#         return

#     # 获取目录下所有符合后缀的文件
#     mask_files = [f for f in os.listdir(mask_root) if f.endswith(suffix)]
#     print(f"在目录中发现 {len(mask_files)} 个标注文件。开始扫描像素分布...")

#     global_counts = {}
#     invalid_images = []
    
#     # 进度条展示
#     for name in tqdm(mask_files):
#         mask_path = os.path.join(mask_root, name)
        
#         try:
#             # 使用 PIL 加载并转为 numpy 矩阵
#             mask = np.array(Image.open(mask_path))
#             unique, counts = np.unique(mask, return_counts=True)
            
#             # 累加到全局统计
#             for val, count in zip(unique, counts):
#                 global_counts[val] = global_counts.get(val, 0) + count
            
#             # 检测是否存在非法值 (假设有效类为 0-8，忽略类为 255)
#             # 如果出现 9-254 之间的值，记录下来
#             if any((unique >= 9) & (unique < 255)):
#                 invalid_images.append((name, unique.tolist()))
                
#         except Exception as e:
#             print(f"\n读取文件 {name} 失败: {e}")

#     # --- 打印统计表格 ---
#     print("\n" + "="*45)
#     print(f"{'像素值 (ID)':<12} | {'总像素数':<15} | {'占比 (%)'}")
#     print("-" * 45)
    
#     total_pixels = sum(global_counts.values())
#     for val in sorted(global_counts.keys()):
#         count = global_counts[val]
#         percentage = (count / total_pixels) * 100
        
#         note = ""
#         if 9 <= val < 255:
#             note = " <--- !! [非法类]"
#         elif val == 255:
#             note = " [忽略类]"
#         elif val <= 8:
#             note = " [有效类]"
            
#         print(f"{int(val):<12} | {count:<15} | {percentage:.4f}% {note}")
#     print("="*45)

#     # --- 打印非法文件详情 ---
#     if invalid_images:
#         print(f"\n警告: 发现 {len(invalid_images)} 张图片包含 9-254 之间的非法标签：")
#         for i, (name, labels) in enumerate(invalid_images[:10]):
#             print(f" - {name}: 包含 ID {labels}")
#         if len(invalid_images) > 10:
#             print(f"   ... 以及其余 {len(invalid_images) - 10} 个文件。")
#     else:
#         print("\n恭喜：所有图片的标签都在 0-8 或 255 范围内。")

# if __name__ == '__main__':
#     # ================= 配置区域 =================
#     # 请填入你真正的标签文件夹路径
#     TARGET_MASK_ROOT = 'data/segmif/ann_dir/train' 
#     FILE_SUFFIX = '.png'
#     # ===========================================
    
#     scan_labels_folder(TARGET_MASK_ROOT, FILE_SUFFIX)
import numpy as np
from PIL import Image
import os

# 随便找一张你的 train 标签图
mask = np.array(Image.open('data/segmif/ann_dir/train/00008.png'))
print(f"这张图里实际存在的像素值有: {np.unique(mask)}")