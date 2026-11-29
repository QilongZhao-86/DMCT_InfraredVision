


# if __name__ == "__main__":
#     args = parse_args_paired_testing()
#     main(args)

import numpy as np

import os
import glob
import argparse
from PIL import Image
from tqdm import tqdm
from torchvision.transforms import ToPILImage, ToTensor
import torch
import torchvision.transforms as T
from torch.cuda.amp import autocast
import matplotlib.pyplot as plt
from de_net import DEResNet
from s3diff_HL import S3Diff
from freq_decompose import HighLowPyramid
import cv2

def tensor_to_img(x):
    x = x.detach().float().cpu()
    if x.dim() == 4:
        x = x[0]
    x = x.permute(1, 2, 0).numpy()
    x = (x - x.min()) / (x.max() - x.min() + 1e-8)
    return (x * 255).astype(np.uint8)

def feature_to_heatmap(feat):
    feat = feat.detach().cpu()[0]      # [C,H,W]
    feat = feat.mean(dim=0).numpy()    # → [H,W]

    feat = (feat - feat.min()) / (feat.max() - feat.min() + 1e-8)
    feat = (feat * 255).astype(np.uint8)

    feat = cv2.applyColorMap(feat, cv2.COLORMAP_JET)
    feat = cv2.cvtColor(feat, cv2.COLOR_BGR2RGB)

    return feat
def draw_hilo_figure(lq, low, high, hq, save_path):

    lq = tensor_to_img(lq)
    hq = tensor_to_img(hq)

    low = feature_to_heatmap(low)
    high = feature_to_heatmap(high)

    imgs = [lq, low, high, hq]
    titles = ["Input", "Low Frequency", "High Frequency", "Refined"]

    fig, axes = plt.subplots(1, 4, figsize=(12, 3), facecolor='black')

    for i, ax in enumerate(axes):
        ax.imshow(imgs[i])
        ax.set_title(titles[i], color='yellow', fontsize=12)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.1, facecolor='black')
    plt.close()
def parse_hilo_sizes(hilo_sizes_str: str):
    """
    '64,64;32,32;16,16;8,8' -> ((64,64),(32,32),(16,16),(8,8))
    """
    sizes = []
    for pair in hilo_sizes_str.split(";"):
        h, w = pair.split(",")
        sizes.append((int(h), int(w)))
    return tuple(sizes)


def default_hilo_sizes_from_crop(crop_size: int, levels: int = 4, vae_down: int = 8):
    """
    crop_size=512 -> latent=64 -> [(64,64),(32,32),(16,16),(8,8)]
    """
    base = crop_size // vae_down
    sizes = []
    for i in range(levels):
        s = base // (2 ** i)
        sizes.append((s, s))
    return tuple(sizes)


def pil_load_rgb(path: str) -> Image.Image:
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _register_dtype_align_hook_for_vae_decode(net_sr: torch.nn.Module):
    """
    关键修复：VAE decode 的第一层 conv2d 要求 input/bias dtype 一致。
    你的报错发生在 post_quant_conv，所以我们在这里把输入 latent 自动 cast 到权重 dtype。
    不改模型文件，仅在推理脚本里 patch。
    """
    if not hasattr(net_sr, "vae"):
        return

    vae = net_sr.vae
    if not hasattr(vae, "post_quant_conv"):
        return

    def _pre_hook(module, inputs):
        # inputs 可能是 (x,) 或更多
        x = inputs[0]
        target_dtype = module.weight.dtype
        if x.dtype != target_dtype:
            x = x.to(dtype=target_dtype)
            return (x,) + inputs[1:]
        return inputs

    vae.post_quant_conv.register_forward_pre_hook(_pre_hook)


import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset


def visualize_features_single(lq_tensor, adapter_module, save_path):
    """
    lq_tensor: [1, 3, H, W] 的张量
    adapter_module: 对应的 MultiScaleAdapter 实例
    """
    # 检查模块中是否有暂存的特征
    if not hasattr(adapter_module, 'last_fd_mod'):
        print("警告：Adapter 尚未运行或未暂存特征")
        return

    with torch.no_grad():
        # 提取当前样本的特征 (由于 batch_size 可能 > 1，这里需要小心)
        # 假设当前处理的是 batch 中的第 i 个，但在循环里我们通常传进来的 lq 已经是 [1,3,H,W]
        # 所以直接取索引 0
        fl = adapter_module.last_fl_p[0].mean(dim=0).float().cpu().numpy()
        fh = adapter_module.last_fh_p[0].mean(dim=0).float().cpu().numpy()
        rf = adapter_module.last_fd_mod[0].mean(dim=0).float().cpu().numpy()

        # 原始图
        img_raw = lq_tensor[0].permute(1, 2, 0).float().cpu().numpy()

    # --- 绘图逻辑 (参考之前的 Matplotlib 代码) ---
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), facecolor='black')

    # 定义可视化参数：(数据, 标题, 颜色映射)
    items = [
        (img_raw, 'Input', None),
        (fl, 'Low Freq', cv2.COLORMAP_JET),
        (fh, 'High Freq', cv2.COLORMAP_BONE),
        (rf, 'Refined', cv2.COLORMAP_JET)
    ]

    for ax, (data, title, cmap) in zip(axes, items):
        if cmap is not None:
            # 归一化并应用伪彩色
            data_norm = ((data - data.min()) / (data.max() - data.min() + 1e-8) * 255).astype(np.uint8)
            display_img = cv2.applyColorMap(data_norm, cmap)
            display_img = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
        else:
            display_img = np.clip(data, 0, 1)

        ax.imshow(display_img)
        ax.set_title(title, color='yellow', fontsize=14, fontweight='bold')
        ax.axis('off')

        # 添加红框放大效果 (ROI 坐标需要根据你的图像内容手动微调)
        # roi = [y_start, x_start, h, w]
        # ... (参考前一个回答中的 zoomed_inset_axes 代码) ...

    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1, facecolor='black')
    plt.close(fig)  # 记得关闭窗口，防止内存溢出


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="data/degraded/stripe/moderate",
                        help="降质图片目录 (LQ)")
    parser.add_argument("--output_dir", type=str, default="outputs/enhanced/moderate", help="输出增强图片目录")
    parser.add_argument("--sd_path", type=str,
                        default="data/sd-turbo",
                        help="Stable Diffusion 权重目录/路径")
    parser.add_argument("--s3diff_ckpt", type=str,
                        default="models/s3diff.pth",
                        help="训练保存的 s3diff_xxx.pth")
    parser.add_argument("--hilo_ckpt", type=str,
                        default='models/hilo.pth',
                        help="训练保存的 hilo_xxx.pth（如果你单独保存了HiLo）")
    parser.add_argument("--de_net_path", type=str, default="data/de_net.pth", help="DEResNet 权重路径")
    parser.add_argument("--lora_rank_unet", default=32, type=int)
    parser.add_argument("--lora_rank_vae", default=16, type=int)
    parser.add_argument("--crop_size", type=int, default=512, help="训练用的 crop_size（推理时强制 resize 到这个尺寸）")
    parser.add_argument("--pos_prompt", type=str, default="a high quality photo", help="正向 prompt")

    parser.add_argument("--hilo_sizes", type=str, default=None, help="例如 '64,64;32,32;16,16;8,8'，不填则由 crop_size 自动生成")
    parser.add_argument("--radius", type=int, default=2, help="HiLo guided filter radius")
    parser.add_argument("--batch_size", type=int, default=1, help="推理 batch size（建议1-4）")
    parser.add_argument("--fp16", action="store_true", help="使用 fp16 推理")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("S3Diff 代码里有 .cuda() 硬编码；当前环境没有 CUDA。请在 GPU 环境运行。")

    device = torch.device("cuda")
    os.makedirs(args.output_dir, exist_ok=True)
    net_sr = S3Diff(
        lora_rank_unet=args.lora_rank_unet,
        lora_rank_vae=args.lora_rank_vae,
        sd_path=args.sd_path,
        pretrained_path=args.s3diff_ckpt,
    )
    net_sr.set_eval()
    net_sr.eval().to(device)

    # ✅ 关键：注册 dtype 对齐 hook，修复 VAE decode dtype mismatch
    _register_dtype_align_hook_for_vae_decode(net_sr)

    # 3) HiLo sizes
    if args.hilo_sizes is None:
        hilo_sizes = default_hilo_sizes_from_crop(args.crop_size, levels=4, vae_down=8)
    else:
        hilo_sizes = parse_hilo_sizes(args.hilo_sizes)

    # 4) HiLo 模块
    hilo_pyr = HighLowPyramid(radius=args.radius, sizes=None)
    hilo_pyr.eval().to(device)

    # 载入 HiLo 权重（如果你保存过）
    if args.hilo_ckpt is not None and os.path.isfile(args.hilo_ckpt):
        ckpt = torch.load(args.hilo_ckpt, map_location="cpu")
        if "hilo_state_dict" in ckpt:
            hilo_pyr.load_state_dict(ckpt["hilo_state_dict"], strict=True)
        else:
            hilo_pyr.load_state_dict(ckpt, strict=True)
    # dtype
    use_fp16 = bool(args.fp16)

    to_tensor = T.ToTensor()
    # pil_list = [pil_load_rgb(p) for p in batch_paths]
    # 收集图片
    exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp", "*.tif", "*.tiff"]
    img_paths = []
    for e in exts:
        img_paths += glob.glob(os.path.join(args.input_dir, e))
    img_paths = sorted(img_paths)
    print(args.input_dir)
    if len(img_paths) == 0:
        raise FileNotFoundError(f"No images found in: {args.input_dir}")

    def chunks(lst, n):
        for i in range(0, len(lst), n):
            yield lst[i:i + n]

    for batch_paths in tqdm(list(chunks(img_paths, args.batch_size)), desc="Inference"):
        # ---- load + resize batch ----
        pil_list = [(pil_load_rgb(p)) for p in batch_paths]
        lq = torch.stack([to_tensor(im) for im in pil_list], dim=0).to(device)  # [B,3,H,W] in [0,1]

        prompts = [args.pos_prompt] * lq.size(0)

        # ✅ 建议：把 DE/HiLo/SR 统一放进 autocast，避免中间张量不一致
        with autocast(enabled=use_fp16, dtype=torch.float16):
            # deg_score = net_de(lq)                    # lq 可以是 float32
            low_freq_list, high_freq_list = hilo_pyr(lq)
            print(len(low_freq_list))
            hq = net_sr(lq, prompts, high_freq_list=high_freq_list, low_freq_list=low_freq_list)

            # vis_dir = os.path.join(args.output_dir, "vis")
            # os.makedirs(vis_dir, exist_ok=True)

            # for i in range(lq.size(0)):
            #     base = os.path.splitext(os.path.basename(batch_paths[i]))[0]
            #
            #     save_path = os.path.join(vis_dir, base + "_hilo.png")
            #     # print(low_freq_list[-1][i:i + 1].shape,'ssss')
            #     draw_hilo_figure(
            #         lq[i:i + 1],
            #         low_freq_list[-1][i:i + 1],  # 最高分辨率
            #         high_freq_list[-1][i:i + 1],
            #         hq[i:i + 1],
            #         save_path
            #     )

        # collected_labels.extend([current_label] * lq.size(0))
        # ---- 输出范围处理 & 保存 ----

        # target_adapter = net_sr.unet.up_adapters[3]  # 举例路径

        hq = hq.detach().float()

        hq = hq.detach().float()
        hq = hq.clamp(0.0, 1.0).cpu()

        for i, in_path in enumerate(batch_paths):
            base = os.path.splitext(os.path.basename(in_path))[0]
            out_path = os.path.join(args.output_dir, base + ".png")
            out_img = (hq[i] * 255.0).byte().permute(1, 2, 0).numpy()
            Image.fromarray(out_img).save(out_path)
            # Optional visualization output can be configured by the caller.
            # visualize_features_single(lq[i:i + 1], target_adapter, vis_save_path)

    print(f"Done. Saved to: {args.output_dir}")
    print(f"Used crop_size={args.crop_size}, hilo_sizes={hilo_sizes}, fp16={use_fp16}")


if __name__ == "__main__":
    main()
