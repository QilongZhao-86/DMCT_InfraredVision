# import os
# import glob
# import json
# import random
# import argparse
# import numpy as np
# import torch
# import torchvision.transforms as transforms

# from PIL import Image
# from torch.utils.data import Dataset, DataLoader
# from tqdm import tqdm

# from zoedepth.utils.config import get_config
# from zoedepth.models.zoedepth_rgbt.zoedepth_extra_ir import ZoeDepthExtraIR
# from zoedepth.utils.misc import colorize, compute_metrics, compute_metrics_weighted, RunningAverageDict


# def fix_random_seed(seed: int):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)

#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = True


# def build_config(args):
#     config = get_config("zoedepth_rgbt", "train", "ms2thermal")

#     config["distributed"] = False
#     config["batch_size"] = args.batch_size
#     config["workers"] = args.workers
#     config["modality"] = "td"
#     config["seed"] = args.seed

#     config["input_height"] = args.input_height
#     config["input_width"] = args.input_width

#     config["ckpt_path"] = args.ckpt_path
#     config["image_dir"] = args.image_dir
#     config["gt_dir"] = args.gt_dir
#     config["save_dir"] = args.save_dir

#     config["min_depth_eval"] = args.min_depth_eval
#     config["max_depth_eval"] = args.max_depth_eval

#     # GT 如果是 png 且数值需要缩放，比如毫米转米，可设 1000.0
#     config["gt_scale"] = args.gt_scale

#     # 测试不需要 degrade
#     config["train_enable_degrade"] = False

#     os.makedirs(config["save_dir"], exist_ok=True)
#     return config


# def build_model(config):
#     model = ZoeDepthExtraIR.build(
#         train_midas=False,
#         freeze_midas_bn=True,
#         img_size=[config["input_height"], config["input_width"]],
#         pretrained_resource=config["ckpt_path"],
#     )
#     return model


# def get_image_list(image_dir):
#     exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]
#     image_list = []
#     for ext in exts:
#         image_list.extend(glob.glob(os.path.join(image_dir, ext)))
#     return sorted(image_list)


# def find_gt_path(gt_dir, stem):
#     if gt_dir is None or gt_dir == "":
#         return None

#     candidates = [
#         os.path.join(gt_dir, stem + ".npy"),
#         os.path.join(gt_dir, stem + ".png"),
#         os.path.join(gt_dir, stem + ".jpg"),
#         os.path.join(gt_dir, stem + ".jpeg"),
#         os.path.join(gt_dir, stem + ".bmp"),
#         os.path.join(gt_dir, stem + ".tif"),
#         os.path.join(gt_dir, stem + ".tiff"),
#     ]

#     for p in candidates:
#         if os.path.exists(p):
#             return p
#     return None


# class FolderEvalDataset(Dataset):
#     """
#     直接读取 image_dir 中的图像
#     在 gt_dir 中按同名文件查找 GT depth
#     """

#     def __init__(self, image_dir, gt_dir, input_height=384, input_width=384, gt_scale=1.0):
#         super().__init__()
#         self.image_dir = image_dir
#         self.gt_dir = gt_dir
#         self.gt_scale = gt_scale
#         self.input_height = input_height
#         self.input_width = input_width

#         self.image_paths = get_image_list(image_dir)
#         if len(self.image_paths) == 0:
#             raise RuntimeError(f"No images found in: {image_dir}")

#         self.image_transform = transforms.Compose([
#             transforms.Resize((input_height, input_width)),
#             transforms.ToTensor(),
#         ])

#     def __len__(self):
#         return len(self.image_paths)

#     def load_gt_depth(self, gt_path):
#         if gt_path.endswith(".npy"):
#             depth = np.load(gt_path).astype(np.float32)
#         else:
#             depth = np.array(Image.open(gt_path)).astype(np.float32)

#         if depth.ndim == 3:
#             depth = depth[..., 0]

#         depth = depth / self.gt_scale

#         # resize 到网络输入尺寸
#         depth_img = Image.fromarray(depth)
#         depth_img = depth_img.resize((self.input_width, self.input_height), resample=Image.NEAREST)
#         depth = np.array(depth_img).astype(np.float32)

#         depth = torch.from_numpy(depth).unsqueeze(0)  # [1, H, W]
#         return depth

#     def __getitem__(self, idx):
#         image_path = self.image_paths[idx]
#         stem = os.path.splitext(os.path.basename(image_path))[0]

#         image = Image.open(image_path).convert("RGB")
#         image = self.image_transform(image)

#         gt_path = find_gt_path(self.gt_dir, stem)
#         if gt_path is None:
#             raise FileNotFoundError(f"GT depth not found for image: {image_path}")

#         depth = self.load_gt_depth(gt_path)

#         sample = {
#             "image": image,
#             "depth": depth,
#             "image_path": image_path,
#             "depth_path": gt_path,
#             "has_valid_depth": True,
#         }
#         return sample


# @torch.no_grad()
# def infer(model, images):
#     output = model(images)

#     if isinstance(output, dict):
#         if "metric_depth" in output:
#             pred = output["metric_depth"]
#         elif "out" in output:
#             pred = output["out"]
#         else:
#             raise KeyError(f"Unknown dict keys in model output: {output.keys()}")
#     elif isinstance(output, torch.Tensor):
#         pred = output
#     elif isinstance(output, (list, tuple)):
#         pred = output[-1]
#     else:
#         raise TypeError(f"Unsupported output type: {type(output)}")

#     return pred


# def save_prediction_vis(pred, image_path, save_dir, min_depth_eval, max_depth_eval):
#     stem = os.path.splitext(os.path.basename(image_path))[0]
#     pred_np = pred.squeeze().detach().cpu().numpy()

#     pred_color = colorize(
#         pred_np,
#         vmin=min_depth_eval,
#         vmax=max_depth_eval,
#         cmap="jet"
#     )
#     Image.fromarray(pred_color).save(os.path.join(save_dir, f"{stem}_pred.png"))


# @torch.no_grad()
# def evaluate(model, loader, device, config):
#     model.eval()

#     metrics = RunningAverageDict()
#     weighted_metrics = RunningAverageDict()

#     valid_count = 0
#     nan_count = 0

#     print("[Testing]")
#     print("image_dir:", config["image_dir"])
#     print("gt_dir:", config["gt_dir"])
#     print("save_dir:", config["save_dir"])
#     print("ckpt_path:", config["ckpt_path"])

#     for batch in tqdm(loader):
#         images = batch["image"].to(device, non_blocking=True)
#         depths = batch["depth"].to(device, non_blocking=True)
#         image_paths = batch["image_path"]

#         preds = infer(model, images)

#         batch_size = preds.shape[0]
#         for i in range(batch_size):
#             pred_i = preds[i:i+1]
#             depth_i = depths[i:i+1]

#             save_prediction_vis(
#                 pred=pred_i,
#                 image_path=image_paths[i],
#                 save_dir=config["save_dir"],
#                 min_depth_eval=config["min_depth_eval"],
#                 max_depth_eval=config["max_depth_eval"],
#             )

#             metrics_result = compute_metrics(depth_i, pred_i, config=config)
#             weighted_metrics_result = compute_metrics_weighted(depth_i, pred_i, config=config)

#             metrics_ok = (
#                 not np.isnan(metrics_result["abs_rel"])
#                 and not np.isnan(metrics_result["a1"])
#             )
#             weighted_ok = (
#                 not np.isnan(weighted_metrics_result["abs_rel"])
#                 and not np.isnan(weighted_metrics_result["a1"])
#             )

#             if metrics_ok:
#                 metrics.update(metrics_result)
#                 valid_count += 1
#             else:
#                 nan_count += 1
#                 print("[Warning] metrics has NaN:", image_paths[i], metrics_result)

#             if weighted_ok:
#                 weighted_metrics.update(weighted_metrics_result)
#             else:
#                 print("[Warning] weighted metrics has NaN:", image_paths[i], weighted_metrics_result)

#     print(f"[Summary] valid metric samples: {valid_count}")
#     print(f"[Summary] NaN metric samples: {nan_count}")

#     metrics_value = metrics.get_value()
#     weighted_metrics_value = weighted_metrics.get_value()

#     if metrics_value is None:
#         metrics_value = {}
#     else:
#         metrics_value = {k: round(v, 3) for k, v in metrics_value.items()}

#     if weighted_metrics_value is None:
#         weighted_metrics_value = {}
#     else:
#         weighted_metrics_value = {k: round(v, 3) for k, v in weighted_metrics_value.items()}

#     return metrics_value, weighted_metrics_value

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--ckpt_path", type=str, required=True, help="模型权重路径")
#     parser.add_argument("--image_dir", type=str, required=True, help="待测试图像文件夹")
#     parser.add_argument("--save_dir", type=str, required=True, help="预测伪彩色结果保存路径")
#     parser.add_argument("--gt_dir", type=str, required=True, help="GT depth 文件夹路径")
#     parser.add_argument("--batch_size", type=int, default=2)
#     parser.add_argument("--workers", type=int, default=12)
#     parser.add_argument("--seed", type=int, default=43)
#     parser.add_argument("--input_height", type=int, default=384)
#     parser.add_argument("--input_width", type=int, default=384)
#     parser.add_argument("--min_depth_eval", type=float, default=1e-3)
#     parser.add_argument("--max_depth_eval", type=float, default=80.0)
#     parser.add_argument("--gt_scale", type=float, default=1000.0)
#     args = parser.parse_args()
#     config = build_config(args)
#     fix_random_seed(config["seed"])
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"[Device] {device}")
#     dataset = FolderEvalDataset(
#         image_dir=config["image_dir"],
#         gt_dir=config["gt_dir"],
#         input_height=config["input_height"],
#         input_width=config["input_width"],
#         gt_scale=config["gt_scale"],
#     )
#     loader = DataLoader(
#         dataset,
#         batch_size=config["batch_size"],
#         shuffle=False,
#         num_workers=config["workers"],
#         pin_memory=True,
#         drop_last=False,
#     )

#     first_sample = dataset[0]
#     print("[Sanity Check]")
#     print("image_path:", first_sample["image_path"])
#     print("depth_path:", first_sample["depth_path"])
#     print("image shape:", first_sample["image"].shape)
#     print("depth shape:", first_sample["depth"].shape)

#     model = build_model(config)
#     model = model.to(device)

#     metrics, weighted_metrics = evaluate(model, loader, device, config)

#     print("\n[Metrics]")
#     print("metrics:", metrics)
#     print("weighted_metrics:", weighted_metrics)

#     with open(os.path.join(config["save_dir"], "evaluation_results.txt"), "w") as f:
#         f.write("metrics:\n")
#         f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
#         f.write("weighted_metrics:\n")
#         f.write(json.dumps(weighted_metrics, ensure_ascii=False) + "\n")

#     print("[Done] Results saved to:", config["save_dir"])


# if __name__ == "__main__":
#     main()
import os
import glob
import json
import random
import argparse
from collections import defaultdict

import cv2
import imageio
import numpy as np
import torch
import torch.nn.functional as F
import skimage.exposure

from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

from zoedepth.utils.config import get_config
from zoedepth.models.zoedepth_rgbt.zoedepth_extra_ir import ZoeDepthExtraIR
from zoedepth.utils.misc import colorize, compute_metrics, compute_metrics_weighted, RunningAverageDict


def fix_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_config(args):
    config = get_config("zoedepth_rgbt", "train", "ms2thermal")

    config["distributed"] = False
    config["batch_size"] = args.batch_size
    config["workers"] = args.workers
    config["modality"] = "td"
    config["seed"] = args.seed

    config["input_height"] = args.input_height
    config["input_width"] = args.input_width

    config["ckpt_path"] = args.ckpt_path
    config["image_dir"] = args.image_dir
    config["gt_dir"] = args.gt_dir
    config["save_dir"] = args.save_dir

    config["min_depth"] = args.min_depth
    config["max_depth"] = args.max_depth
    config["min_depth_eval"] = args.min_depth_eval
    config["max_depth_eval"] = args.max_depth_eval

    config["gt_scale"] = args.gt_scale

    # 与 train/val dataloader 行为尽量一致
    config["auto_scale_nir"] = args.auto_scale_nir
    config["rearr_nir"] = args.rearr_nir

    os.makedirs(config["save_dir"], exist_ok=True)
    return config


def build_model(config):
    model = ZoeDepthExtraIR.build(
        train_midas=False,
        freeze_midas_bn=True,
        img_size=[config["input_height"], config["input_width"]],
        pretrained_resource=config["ckpt_path"],
    )
    return model


def get_image_list(image_dir):
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]
    image_list = []
    for ext in exts:
        image_list.extend(glob.glob(os.path.join(image_dir, ext)))
    return sorted(image_list)


def build_gt_map(gt_dir):
    exts = ["*.npy", "*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]
    gt_paths = []
    for ext in exts:
        gt_paths.extend(glob.glob(os.path.join(gt_dir, ext)))

    gt_map = {}
    duplicates = defaultdict(list)

    for p in sorted(gt_paths):
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem in gt_map:
            duplicates[stem].append(p)
        else:
            gt_map[stem] = p

    if len(duplicates) > 0:
        print("[Warning] Duplicate GT stems found. Using the first one for each stem.")
        for k, v in list(duplicates.items())[:10]:
            print(f"  stem={k}")
            print(f"  keep={gt_map[k]}")
            for x in v:
                print(f"  skip={x}")

    return gt_map


class FolderEvalDataset(Dataset):
    """
    直接读取 image_dir 中的图像；
    在 gt_dir 中按同名 stem 查找 GT depth。

    预处理尽量与训练/val 保持一致：
    - imageio 读取
    - rawnir_autoScale
    - 单通道复制成 3 通道
    - GT png 按 gt_scale 缩放（训练里通常是 256.0）
    - 生成 mask
    """

    def __init__(
        self,
        image_dir,
        gt_dir,
        min_depth=1e-3,
        max_depth=80.0,
        gt_scale=256.0,
        auto_scale_nir=True,
        rearr_nir=False,
        resize_to_input=False,
        input_height=352,
        input_width=1280,
    ):
        super().__init__()
        self.image_dir = image_dir
        self.gt_dir = gt_dir
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.gt_scale = gt_scale
        self.auto_scale_nir = auto_scale_nir
        self.rearr_nir = rearr_nir
        self.resize_to_input = resize_to_input
        self.input_height = input_height
        self.input_width = input_width

        self.image_paths = get_image_list(image_dir)
        if len(self.image_paths) == 0:
            raise RuntimeError(f"No images found in: {image_dir}")

        self.gt_map = build_gt_map(gt_dir)

        print(f"[Dataset] Found {len(self.image_paths)} images in {image_dir}")
        print(f"[Dataset] Found {len(self.gt_map)} GT files in {gt_dir}")
        print(f"[Dataset] resize_to_input = {self.resize_to_input}")
        print(f"[Dataset] gt_scale = {self.gt_scale}")
        print(f"[Dataset] auto_scale_nir = {self.auto_scale_nir}")
        print(f"[Dataset] rearr_nir = {self.rearr_nir}")

    def __len__(self):
        return len(self.image_paths)

    def rawnir_autoScale(self, img, minmax_norm=False, clahe=False):
        img = img.astype(np.float32)

        max_val = img.max()
        if max_val > 255:
            img = img / 65535.0
        else:
            img = img / 255.0

        if minmax_norm:
            threshold_lo = np.percentile(img, 2)
            threshold_hi = np.percentile(img, 98)
            img = np.clip(
                (img - threshold_lo) / (threshold_hi - threshold_lo + 1e-8),
                0.0,
                1.0
            )

        if clahe:
            img = skimage.exposure.equalize_adapthist(img, clip_limit=0.015)

        return img.astype(np.float32)

    def load_nir_as_float(self, path):
        return imageio.v2.imread(path).astype(np.float32)

    def load_gt_depth(self, gt_path):
        if gt_path.endswith(".npy"):
            depth = np.load(gt_path).astype(np.float32)
        else:
            depth = cv2.imread(gt_path, -1).astype(np.float32)

        if depth.ndim == 3:
            depth = depth[..., 0]

        depth = depth / float(self.gt_scale)
        return depth.astype(np.float32)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        stem = os.path.splitext(os.path.basename(image_path))[0]

        if stem not in self.gt_map:
            raise FileNotFoundError(f"GT depth not found for image: {image_path}")

        gt_path = self.gt_map[stem]

        nir_img_raw = self.load_nir_as_float(image_path)
        if nir_img_raw.ndim == 3:
            nir_img_raw = nir_img_raw[..., 0]

        nir_img = self.rawnir_autoScale(
            nir_img_raw,
            minmax_norm=self.auto_scale_nir,
            clahe=self.rearr_nir
        )

        gt_depth = self.load_gt_depth(gt_path)

        if self.resize_to_input:
            nir_img = cv2.resize(
                nir_img,
                (self.input_width, self.input_height),
                interpolation=cv2.INTER_LINEAR,
            )
            gt_depth = cv2.resize(
                gt_depth,
                (self.input_width, self.input_height),
                interpolation=cv2.INTER_NEAREST,
            )

        mask = np.logical_and(
            gt_depth > self.min_depth,
            gt_depth < self.max_depth
        )

        nir_img = torch.from_numpy(nir_img).float().unsqueeze(0)
        gt_depth = torch.from_numpy(gt_depth).float().unsqueeze(0)
        mask = torch.from_numpy(mask).bool().unsqueeze(0)

        nir_img = torch.cat([nir_img] * 3, dim=0)

        sample = {
            "dataset": "folder_ms2nir",
            "image": nir_img,
            "depth": gt_depth,
            "mask": mask,
            "has_valid_depth": True,
            "image_path": image_path,
            "depth_path": gt_path,
        }
        return sample


@torch.no_grad()
def infer(model, images):
    output = model(images)

    if isinstance(output, dict):
        if "metric_depth" in output:
            pred = output["metric_depth"]
        elif "out" in output:
            pred = output["out"]
        else:
            raise KeyError(f"Unknown dict keys in model output: {list(output.keys())}")
    elif isinstance(output, torch.Tensor):
        pred = output
    elif isinstance(output, (list, tuple)):
        pred = output[-1]
    else:
        raise TypeError(f"Unsupported output type: {type(output)}")

    return pred


def save_prediction(pred, image_path, save_dir, min_depth_eval, max_depth_eval):
    stem = os.path.splitext(os.path.basename(image_path))[0]
    pred_np = pred.squeeze().detach().cpu().numpy().astype(np.float32)

    np.save(os.path.join(save_dir, f"{stem}_pred.npy"), pred_np)

    pred_color = colorize(
        pred_np,
        vmin=min_depth_eval,
        vmax=max_depth_eval,
        cmap="jet"
    )
    Image.fromarray(pred_color).save(os.path.join(save_dir, f"{stem}_pred.png"))


@torch.no_grad()
def evaluate(model, loader, device, config):
    model.eval()

    metrics = RunningAverageDict()
    weighted_metrics = RunningAverageDict()

    valid_count = 0
    nan_count = 0

    print("[Testing]")
    print("image_dir:", config["image_dir"])
    print("gt_dir:", config["gt_dir"])
    print("save_dir:", config["save_dir"])
    print("ckpt_path:", config["ckpt_path"])

    for batch in tqdm(loader):
        if "has_valid_depth" in batch and not batch["has_valid_depth"][0]:
            continue

        images = batch["image"].to(device, non_blocking=True)
        depths_gt = batch["depth"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True).bool()
        image_paths = batch["image_path"]

        preds = infer(model, images)

        if preds.shape[-2:] != depths_gt.shape[-2:]:
            preds = F.interpolate(
                preds,
                size=depths_gt.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        batch_size = preds.shape[0]
        for i in range(batch_size):
            pred_i = preds[i:i + 1]
            gt_i = depths_gt[i:i + 1]
            mask_i = mask[i:i + 1]

            save_prediction(
                pred=pred_i,
                image_path=image_paths[i],
                save_dir=config["save_dir"],
                min_depth_eval=config["min_depth_eval"],
                max_depth_eval=config["max_depth_eval"],
            )

            pred_eval = pred_i.clone()
            gt_eval = gt_i.clone()

            try:
                metrics_result = compute_metrics(gt_eval, pred_eval, **config)
            except TypeError:
                metrics_result = compute_metrics(gt_eval, pred_eval, config=config)

            weighted_metrics_result = None
            try:
                try:
                    weighted_metrics_result = compute_metrics_weighted(gt_eval, pred_eval, **config)
                except TypeError:
                    weighted_metrics_result = compute_metrics_weighted(gt_eval, pred_eval, config=config)
            except Exception as e:
                weighted_metrics_result = None
                print(f"[Warning] compute_metrics_weighted failed on {image_paths[i]}: {e}")

            metrics_ok = (
                "abs_rel" in metrics_result
                and "a1" in metrics_result
                and not np.isnan(metrics_result["abs_rel"])
                and not np.isnan(metrics_result["a1"])
            )

            if metrics_ok:
                metrics.update(metrics_result)
                valid_count += 1
            else:
                nan_count += 1
                print("[Warning] metrics has NaN:", image_paths[i], metrics_result)

            if weighted_metrics_result is not None:
                weighted_ok = (
                    "abs_rel" in weighted_metrics_result
                    and "a1" in weighted_metrics_result
                    and not np.isnan(weighted_metrics_result["abs_rel"])
                    and not np.isnan(weighted_metrics_result["a1"])
                )
                if weighted_ok:
                    weighted_metrics.update(weighted_metrics_result)
                else:
                    print("[Warning] weighted metrics has NaN:", image_paths[i], weighted_metrics_result)

            if valid_count <= 3:
                pred_np = pred_i.squeeze().detach().cpu().numpy()
                gt_np = gt_i.squeeze().detach().cpu().numpy()
                mask_np = mask_i.squeeze().detach().cpu().numpy().astype(bool)

                if mask_np.any():
                    print(f"[Debug] {os.path.basename(image_paths[i])}")
                    print(f"  pred valid min/max: {pred_np[mask_np].min():.4f} / {pred_np[mask_np].max():.4f}")
                    print(f"  gt   valid min/max: {gt_np[mask_np].min():.4f} / {gt_np[mask_np].max():.4f}")
                else:
                    print(f"[Debug] {os.path.basename(image_paths[i])}: no valid mask")

    print(f"[Summary] valid metric samples: {valid_count}")
    print(f"[Summary] NaN metric samples: {nan_count}")

    metrics_value = metrics.get_value()
    weighted_metrics_value = weighted_metrics.get_value()

    if metrics_value is None:
        metrics_value = {}
    else:
        metrics_value = {k: round(v, 4) for k, v in metrics_value.items()}

    if weighted_metrics_value is None:
        weighted_metrics_value = {}
    else:
        weighted_metrics_value = {k: round(v, 4) for k, v in weighted_metrics_value.items()}

    return metrics_value, weighted_metrics_value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True, help="模型权重路径")
    parser.add_argument("--image_dir", type=str, required=True, help="输入图像文件夹")
    parser.add_argument("--gt_dir", type=str, required=True, help="GT depth 文件夹")
    parser.add_argument("--save_dir", type=str, required=True, help="结果保存路径")

    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=43)

    parser.add_argument("--input_height", type=int, default=352)
    parser.add_argument("--input_width", type=int, default=1280)

    parser.add_argument("--min_depth", type=float, default=1e-3)
    parser.add_argument("--max_depth", type=float, default=80.0)
    parser.add_argument("--min_depth_eval", type=float, default=1e-3)
    parser.add_argument("--max_depth_eval", type=float, default=80.0)

    # 与训练 GT 读取对齐：png / 256.0
    parser.add_argument("--gt_scale", type=float, default=256.0)

    parser.add_argument("--auto_scale_nir", action="store_true", default=True)
    parser.add_argument("--rearr_nir", action="store_true", default=False)

    parser.add_argument("--resize_to_input", action="store_true", default=False)

    args = parser.parse_args()
    config = build_config(args)

    fix_random_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    dataset = FolderEvalDataset(
        image_dir=config["image_dir"],
        gt_dir=config["gt_dir"],
        min_depth=config["min_depth"],
        max_depth=config["max_depth"],
        gt_scale=config["gt_scale"],
        auto_scale_nir=config["auto_scale_nir"],
        rearr_nir=config["rearr_nir"],
        resize_to_input=args.resize_to_input,
        input_height=config["input_height"],
        input_width=config["input_width"],
    )

    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["workers"],
        pin_memory=True,
        drop_last=False,
    )

    first_sample = dataset[0]
    print("[Sanity Check]")
    print("image_path:", first_sample["image_path"])
    print("depth_path:", first_sample["depth_path"])
    print("image shape:", tuple(first_sample["image"].shape))
    print("depth shape:", tuple(first_sample["depth"].shape))
    print("mask shape:", tuple(first_sample["mask"].shape))
    print("image range:", float(first_sample["image"].min()), float(first_sample["image"].max()))
    print("depth valid count:", int(first_sample["mask"].sum()))

    model = build_model(config)
    model = model.to(device)

    metrics, weighted_metrics = evaluate(model, loader, device, config)

    print("\n[Metrics]")
    print("metrics:", metrics)
    print("weighted_metrics:", weighted_metrics)

    with open(os.path.join(config["save_dir"], "evaluation_results.txt"), "w") as f:
        f.write("metrics:\n")
        f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        f.write("weighted_metrics:\n")
        f.write(json.dumps(weighted_metrics, ensure_ascii=False) + "\n")

    print("[Done] Results saved to:", config["save_dir"])


if __name__ == "__main__":
    main()