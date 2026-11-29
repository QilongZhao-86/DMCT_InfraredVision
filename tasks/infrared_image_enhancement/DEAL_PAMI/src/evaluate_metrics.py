import os
import glob
from PIL import Image
import torch
import pyiqa
import numpy as np
from skimage import io
import torchvision.transforms as transforms

# ---- YCbCr 转换 ----
def rgb2ycbcr_pt(img, y_only=True):
    if y_only:
        weight = torch.tensor([[65.481], [128.553], [24.966]], dtype=img.dtype, device=img.device)
        out_img = torch.matmul(img.permute(0,2,3,1), weight).permute(0,3,1,2) + 16.0
    else:
        raise NotImplementedError
    return out_img / 255.

def img2tensor(img):
    img = (img / 255.).astype('float32')
    img = np.transpose(img, (2,0,1))
    img = torch.from_numpy(img).unsqueeze(0)
    return img

def metrics(gt_folder, pred_folder):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ----- pyiqa 指标 -----
    psnr_metric   = pyiqa.create_metric('psnr', device=device)
    ssim_metric   = pyiqa.create_metric('ssim', device=device)
    lpips_metric  = pyiqa.create_metric('lpips', device=device)
    vif_metric    = pyiqa.create_metric('vif', device=device)
    fsim_metric   = pyiqa.create_metric('fsim', device=device)
    musiq_metric  = pyiqa.create_metric('musiq', device=device)
    clipiqa_metric= pyiqa.create_metric('clipiqa', device=device)
    maniqa_metric = pyiqa.create_metric('maniqa', device=device)
    fid_metric    = pyiqa.create_metric('fid', device=device)

    # ---- 读取文件 ----
    gt_paths = sorted(glob.glob(os.path.join(gt_folder, "*.png")) +
                      glob.glob(os.path.join(gt_folder, "*.jpg")))
    pred_paths = sorted(glob.glob(os.path.join(pred_folder, "*.png")) +
                        glob.glob(os.path.join(pred_folder, "*.jpg")))
    print(len(gt_paths),len(pred_paths),11111,"===============")
    assert len(gt_paths) == len(pred_paths), "GT 和 PRED 数量不一致"
    print( len(gt_paths))
    psnr_list, ssim_list = [], []
    lpips_list, vif_list, fsim_list = [], [], []
    musiq_list, clipiqa_list, maniqa_list = [], [], []

    for gt_fp, pred_fp in zip(gt_paths, pred_paths):

        gt = io.imread(gt_fp)
        pr = io.imread(pred_fp)


        # ---- 调整尺寸 ----    # ---- 确保是 3 通道 ----
        if gt.ndim == 2:                                 # 灰度图
            gt = np.stack([gt, gt, gt], axis=-1)
        elif gt.shape[2] == 4:                            # RGBA → RGB
            gt = gt[:, :, :3]

        if pr.ndim == 2:
            pr = np.stack([pr, pr, pr], axis=-1)
        elif pr.shape[2] == 4:
            pr = pr[:, :, :3]


        if gt.shape != pr.shape:
            pr = np.array(Image.fromarray(pr).resize((gt.shape[1], gt.shape[0])))

        # ---- 转 tensor (RGB, [0,1]) ----
        gt_t = img2tensor(gt).to(device)
        pr_t = img2tensor(pr).to(device)

        # ---- PSNR / SSIM: 转 Y 通道 ----
        gt_y = rgb2ycbcr_pt(gt_t, True)
        pr_y = rgb2ycbcr_pt(pr_t, True)

        psnr_list.append(psnr_metric(gt_y, pr_y).item())
        ssim_list.append(ssim_metric(gt_y, pr_y).item())

        # ---- LPIPS, VIF, FSIM 直接用 rgb ----
        lpips_list.append(lpips_metric(pr_t, gt_t).item())
        vif_list.append(vif_metric(pr_t, gt_t).item())
        fsim_list.append(fsim_metric(pr_t, gt_t).item())

        # ---- NR-IQA 指标 ----
        musiq_list.append(musiq_metric(pr_t).item())
        clipiqa_list.append(clipiqa_metric(pr_t).item())
        maniqa_list.append(maniqa_metric(pr_t).item())

    # ---- FID ----
    fid_value = fid_metric(gt_folder, pred_folder)

    print("\n================== RESULTS ==================\n")
    print(f"PSNR  : {np.mean(psnr_list):.4f} ± {np.std(psnr_list):.4f}")
    print(f"SSIM  : {np.mean(ssim_list):.4f} ± {np.std(ssim_list):.4f}")
    print(f"LPIPS : {np.mean(lpips_list):.4f} ± {np.std(lpips_list):.4f}")
    print(f"VIF   : {np.mean(vif_list):.4f} ± {np.std(vif_list):.4f}")
    print(f"FSIM  : {np.mean(fsim_list):.4f} ± {np.std(fsim_list):.4f}")
    print(f"MUSIQ : {np.mean(musiq_list):.4f} ± {np.std(musiq_list):.4f}")
    print(f"CLIP  : {np.mean(clipiqa_list):.4f} ± {np.std(clipiqa_list):.4f}")
    print(f"MANIQA: {np.mean(maniqa_list):.4f} ± {np.std(maniqa_list):.4f}")
    print(f"FID   : {float(fid_value):.4f}")   
    print("\n=============================================\n")

    return True


if __name__ == "__main__":
    # 直接在这里改文件夹路径
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('-i',"--in_path", type=str, default='outputs/enhanced/moderate')
    parser.add_argument("-r", "--ref_path", type=str, default='data/reference')
    parser.add_argument("--ntest", type=int, default=None)
    args = parser.parse_args()

    metrics(args.ref_path, args.in_path)
