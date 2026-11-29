# import random
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import numpy as np
# from PIL import Image
# from tqdm import tqdm
# from albumentations import GaussNoise, Lambda, GaussianBlur, RandomBrightnessContrast, Compose

# # ------------------------------
# # 这里假设你已经有 FeatureExtractor & conv_downsample 定义
# # 直接复用你第二段代码里的 FeatureExtractor 和 conv_downsample
# # ------------------------------

# class FeatureExtractor(nn.Module):
#     """
#     把整张图片压缩为一个向量, 长度为 type_num * 5
#     """
#     def __init__(self, type_num):
#         super().__init__()

#         self.encoder_type = nn.Sequential(
#             nn.Upsample(size=(256, 256), mode='bilinear'),  # [3, H, W] -> [3, 256, 256]
#             nn.Conv2d(3, 16, 3, stride=2, padding=1),       # [3, 256, 256] -> [16, 128, 128]
#             nn.LeakyReLU(0.2), nn.InstanceNorm2d(16, affine=True),
#             *conv_downsample(16, 32, normalization=True),   # [16, 128, 128] -> [32, 64, 64]
#             *conv_downsample(32, 64, normalization=True)    # [32, 64, 64] -> [64, 32, 32]
#         )

#         self.decoder_type = nn.Sequential(
#             *conv_downsample(64, 128, normalization=True),  # [64, 32, 32] -> [128, 16, 16]
#             *conv_downsample(128, 128), nn.Dropout(p=0.5),  # [128, 16, 16] -> [128, 8, 8]
#             nn.Conv2d(128, type_num * 5, 8, padding=0),     # [128, 8, 8] -> [type_num*5, 1, 1]
#         )

#     def forward(self, img_input):
#         fea = self.encoder_type(img_input)
#         weights_type = self.decoder_type(fea)  # [B, type_num*5, 1, 1]
#         return weights_type


# def conv_downsample(in_filters, out_filters, normalization=False):
#     layers = [nn.Conv2d(in_filters, out_filters, 3, stride=2, padding=1),
#               nn.LeakyReLU(0.2)]
#     if normalization:
#         layers.append(nn.InstanceNorm2d(out_filters, affine=True))
#     return layers


# # ----------------------------------------
# # 辅助函数：Torch Tensor <-> Numpy uint8
# # ----------------------------------------

# def _tensor_to_uint8(image_tensor: torch.Tensor):
#     """
#     image_tensor: [C,H,W], float or uint8
#     return: np.uint8 [H,W,C], 以及一些元信息用于还原
#     """
#     assert image_tensor.dim() == 3, f"expect [C,H,W], got {image_tensor.shape}"

#     device = image_tensor.device
#     dtype = image_tensor.dtype

#     x = image_tensor.detach().cpu().clone()  # [C,H,W]
#     # 判断是否在 [0,1] 区间
#     x_min, x_max = float(x.min()), float(x.max())
#     was_01 = x_max <= 1.0 + 1e-6

#     if was_01:
#         x = x * 255.0

#     x = x.clamp(0, 255).to(torch.uint8)         # [C,H,W]
#     x = x.permute(1, 2, 0).numpy()              # [H,W,C], uint8
#     return x, device, dtype, was_01


# def _uint8_to_tensor(img_np: np.ndarray, device, dtype, was_01: bool):
#     """
#     img_np: [H,W,C], uint8
#     """
#     x = torch.from_numpy(img_np).permute(2, 0, 1).to(device)  # [C,H,W]
#     if was_01:
#         x = x.float() / 255.0
#         if dtype.is_floating_point:
#             x = x.to(dtype)
#     else:
#         x = x.to(dtype)
#     return x


# def _apply_albu_transform(image_tensor: torch.Tensor, albu_transform, seed=None) -> torch.Tensor:
#     """
#     通用封装：把 [C,H,W] 的 torch tensor 丢给 albumentations 的 transform 处理
#     保持 dtype / device 不变
#     """
#     img_np, device, dtype, was_01 = _tensor_to_uint8(image_tensor)
#     # albumentations 接口：transform(image=...) -> dict
#     aug = albu_transform(image=img_np)["image"]
#     out_tensor = _uint8_to_tensor(aug, device, dtype, was_01)
#     return out_tensor


# # ----------------------------------------
# # 使用第一段代码中的退化函数，封装成 NG 用的接口
# # ----------------------------------------

# # 假设你已经有：
# # def stripe_noise(image, **params): ...
# # def nonuniformity_optical(image, **params): ...
# # def Noise(p=1): ...
# # def LC(p=1): ...
# # def Blur(p=1): ...

# def stripe_noise(image, **params):
#     if random.random() < 0.5:
#         g = np.random.randn(1, image.shape[1]) * (np.random.rand() * 0.07 + 0.03)
#         b = np.random.randn(1, image.shape[1]) * (np.random.rand() * 5)
#     else:
#         g = np.random.randn(image.shape[0], 1) * (np.random.rand() * 0.07 + 0.03)
#         b = np.random.randn(image.shape[0], 1) * (np.random.rand() * 5)
#     if len(image.shape) == 3:
#         g = np.expand_dims(g, -1)
#         b = np.expand_dims(b, -1)
#     noise = image * g + b
#     image = np.clip(image.astype("float32") + noise.astype("float32"), 0, 255).astype("uint8")
#     return image

# # def nonuniformity_optical(image, **params):
# #     h, w = image.shape
# #     noise = np.ones((h, w)).astype("float32")
# #     idx_h = np.expand_dims(np.arange(1, h + 1), 1)
# #     idx_w = np.expand_dims(np.arange(1, w + 1), 0)
# #     delta = np.random.randint(15, 75 + 1)
# #     ch = np.random.randint(h)
# #     cw = np.random.randint(w)

# #     p = (np.abs(idx_h - ch) ** 2 + np.abs(idx_w - cw) ** 2) ** 0.5
# #     p /= np.max(p)
# #     noise *= p
# #     noise = np.cos(noise * np.pi / 2) ** 4
# #     if len(image.shape) == 3:
# #         noise = np.expand_dims(noise, -1)
# #     if random.random() < 0.5:
# #         image = np.clip(image.astype("float32") + noise.astype("float32") * delta, 0, 255).astype("uint8")
# #     else:
# #         image = np.clip(image.astype("float32") + (1 - noise.astype("float32")) * delta, 0, 255).astype("uint8")
# #     return image

# def Noise(p=1):
#     return Compose([
#         Lambda(image=nonuniformity_optical, p=1),
#         Lambda(image=stripe_noise, p=1),
#         GaussNoise(var_limit=(5.0 ** 2,  20.0 ** 2), p=1),
#     ], p=p)


# def LC(p=1):
#     return RandomBrightnessContrast(brightness_limit=(0.2, 0.4), contrast_limit=(-0.8, -0.2), p=p)


# def Blur(p=1):
#     return Compose([
#         GaussianBlur(blur_limit=(7, 23), sigma_limit=(1, 3), p=1)
#     ], p=p)


# def create_corrupt():
#     dataset_dir = opt.dataset_dir + '/' + opt.dataset_name
#     with open(dataset_dir + '/test.txt', 'r') as f:
#         list = f.read().splitlines()

#     tbar = tqdm(list)
#     for img_name in tbar:
#         img = Image.open((opt.dataset_dir + img_name).replace('//', '/')).convert('L')
#         img_list = {'image': np.array(img, dtype=np.uint8)}
#         img_list = LC()(**img_list)
#         img_list = Blur()(**img_list)
#         img_list = Noise()(**img_list)
#         cor_img = Image.fromarray(img_list['image']).convert('L')

#         if not os.path.exists(opt.save_dir + '/' + opt.dataset_name + '/'):
#             os.makedirs(opt.save_dir + '/' + opt.dataset_name + '/')
#         cor_img.save(opt.save_dir + '/' + opt.dataset_name + '/' + img_name)

# def nonuniformity_optical(image, **params):
#     """
#     支持 2D (H, W) 和 3D (H, W, C) 图像的非均匀光学噪声
#     - image: np.ndarray, uint8 or float32
#     """
#     # 1) 根据维度安全地取 H, W
#     if image.ndim == 2:
#         h, w = image.shape
#         num_channels = None
#     elif image.ndim == 3:
#         h, w, num_channels = image.shape
#     else:
#         raise ValueError(f"nonuniformity_optical expects 2D or 3D array, got shape {image.shape}")

#     # 2) 生成 [H, W] 的光照噪声 mask
#     noise = np.ones((h, w), dtype="float32")
#     idx_h = np.expand_dims(np.arange(1, h + 1), 1)
#     idx_w = np.expand_dims(np.arange(1, w + 1), 0)
#     delta = np.random.randint(15, 75 + 1)
#     ch = np.random.randint(h)
#     cw = np.random.randint(w)

#     p = (np.abs(idx_h - ch) ** 2 + np.abs(idx_w - cw) ** 2) ** 0.5
#     p /= np.max(p)
#     noise *= p
#     noise = np.cos(noise * np.pi / 2) ** 4  # [H, W]

#     # 3) 若是彩色图，把 noise 扩展到 channel 维度 [H, W, 1]
#     if image.ndim == 3:
#         noise = np.expand_dims(noise, axis=-1)  # [H, W, 1]

#     # 4) additive / inverse 模式
#     img_f = image.astype("float32")
#     if np.random.rand() < 0.5:
#         img_corrupt = np.clip(img_f + noise * delta, 0, 255)
#     else:
#         img_corrupt = np.clip(img_f + (1.0 - noise) * delta, 0, 255)

#     return img_corrupt.astype("uint8")

# from albumentations import Lambda, Compose

# def ng_lc(image_tensor: torch.Tensor, *args) -> torch.Tensor:
#     """
#     使用第一段代码中的 LC() 退化 (RandomBrightnessContrast)
#     """
#     albu_t = LC(p=1.0)
#     return _apply_albu_transform(image_tensor, albu_t)

# def ng_blur(image_tensor: torch.Tensor, *args) -> torch.Tensor:
#     """
#     使用第一段代码中的 Blur() 退化 (GaussianBlur)
#     """
#     albu_t = Blur(p=1.0)
#     return _apply_albu_transform(image_tensor, albu_t)

# def ng_noise(image_tensor: torch.Tensor, *args) -> torch.Tensor:
#     """
#     使用第一段代码中的 Noise() 退化
#     内部包含 nonuniformity_optical + stripe_noise + GaussNoise
#     """
#     albu_t = Noise(p=1.0)
#     return _apply_albu_transform(image_tensor, albu_t)

# def ng_stripe_only(image_tensor: torch.Tensor, *args) -> torch.Tensor:
#     """
#     单独使用 stripe_noise 作为退化
#     """
#     albu_t = Compose([
#         Lambda(image=stripe_noise, p=1.0)
#     ], p=1.0)
#     return _apply_albu_transform(image_tensor, albu_t)

# def ng_nonuniform_only(image_tensor: torch.Tensor, *args) -> torch.Tensor:
#     """
#     单独使用 nonuniformity_optical 作为退化
#     """
#     albu_t = Compose([
#         Lambda(image=nonuniformity_optical, p=1.0)
#     ], p=1.0)
#     return _apply_albu_transform(image_tensor, albu_t)

# def ng_lc_blur_noise(image_tensor: torch.Tensor, *args) -> torch.Tensor:
#     """
#     按照你 create_corrupt 里的顺序:
#     LC -> Blur -> Noise
#     整体封装成一个组合退化
#     """
#     albu_t = Compose([
#         Lambda(image=nonuniformity_optical, p=0),  # 占位，不用也行，只是示例
#     ], p=1.0)  # 这里可以直接串 LC / Blur / Noise，
#                # 但用 _apply_albu_transform 多次也可以，这里简单一点：

#     # 为了和 create_corrupt 行为更接近，这里直接三次调用：
#     x = ng_lc(image_tensor)
#     x = ng_blur(x)
#     x = ng_noise(x)
#     return x


# # 名字到退化函数的映射字典（供 NG 使用）
# _NAME_TO_NG_FUNC_CORRUPT = {
#     "LC": ng_lc,
#     "Blur": ng_blur,
#     "Noise": ng_noise,
#     "StripeNoise": ng_stripe_only,
#     "NonuniformOptical": ng_nonuniform_only,
#     "LC_Blur_Noise": ng_lc_blur_noise,
# }


# # ----------------------------------------
# # 新版 NG 网络：结构和原来的 NG 一样，只是退化函数换成第一段代码里的
# # ----------------------------------------

# class NG(nn.Module):
#     """
#     使用第一段 create_corrupt 代码中的退化函数的 NG 网络

#     - ng_types: 例如 ["LC", "Blur", "Noise", "StripeNoise", "NonuniformOptical"]
#       必须出现在 _NAME_TO_NG_FUNC_CORRUPT 字典里
#     """
#     def __init__(self, ng_types: list) -> None:
#         super().__init__()

#         self.type_num = len(ng_types)
#         self.feature_extractor = FeatureExtractor(self.type_num)
#         self.ng_types = ng_types

#         # 做一个检查，防止名字写错
#         for name in self.ng_types:
#             assert name in _NAME_TO_NG_FUNC_CORRUPT, f"Unknown ng_type: {name}"

#     def forward(self, img_input: torch.Tensor):
#         """
#         img_input: [B, 3, H, W]，建议为 float32，范围 [0,1] 或 [0,255] 都可以
#         """
#         batch_size = img_input.size(0)

#         # [B, type_num*5, 1, 1]
#         weights_type = self.feature_extractor(img_input)
#         # -> [B, 5, type_num]
#         weights_type = weights_type.view(batch_size, 5, self.type_num)

#         img_batch = []
#         for i, weight_type in enumerate(weights_type):
#             # weight_type: [5, type_num]
#             single_img = img_input[i]  # [3,H,W]

#             # 对每一行（每一轮）做 softmax，得到 type_num 维度上的概率分布
#             weight_type = torch.softmax(weight_type, dim=1)  # [5, type_num]

#             seed = random.random()  # 目前没有显式用到，只是保持接口一致

#             # 共 5 轮退化
#             for w_t in weight_type:  # w_t: [type_num]
#                 # 对每种退化函数做一次，然后加权求和
#                 degraded = 0
#                 for ind, ng_type in enumerate(self.ng_types):
#                     func = _NAME_TO_NG_FUNC_CORRUPT[ng_type]
#                     degraded_img = func(single_img, seed)  # [3,H,W]
#                     degraded = degraded + w_t[ind] * degraded_img

#                 single_img = degraded  # 作为下一轮的输入

#             img_batch.append(single_img.unsqueeze(0))

#         img_out = torch.cat(img_batch, dim=0)  # [B, 3, H, W]
#         return img_out



import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import math
from torchvision.transforms import functional as TF

# ------------------------------
# FeatureExtractor & conv_downsample (Same as original)
# ------------------------------
class FeatureExtractor(nn.Module):
    def __init__(self, type_num):
        super().__init__()

        self.encoder_type = nn.Sequential(
            nn.Upsample(size=(256, 256), mode='bilinear', align_corners=False),
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2), nn.InstanceNorm2d(16, affine=True),
            *conv_downsample(16, 32, normalization=True),
            *conv_downsample(32, 64, normalization=True)
        )

        self.decoder_type = nn.Sequential(
            *conv_downsample(64, 128, normalization=True),
            *conv_downsample(128, 128), nn.Dropout(p=0.5),
            nn.Conv2d(128, type_num * 5, 8, padding=0),
        )

    def forward(self, img_input):
        fea = self.encoder_type(img_input)
        weights_type = self.decoder_type(fea)
        return weights_type


def conv_downsample(in_filters, out_filters, normalization=False):
    layers = [nn.Conv2d(in_filters, out_filters, 3, stride=2, padding=1),
              nn.LeakyReLU(0.2)]
    if normalization:
        layers.append(nn.InstanceNorm2d(out_filters, affine=True))
    return layers


# ----------------------------------------
# Pure PyTorch Degradation Functions (GPU Accelerated)
# ----------------------------------------

def get_random_kernel_size(min_k=7, max_k=23):
    # Kernel size must be odd
    k = random.randint(min_k, max_k)
    if k % 2 == 0:
        k += 1
    return k

def ng_blur_torch(img_tensor):
    """
    Apply Gaussian Blur using PyTorch.
    img_tensor: [B, C, H, W]
    """
    # Randomly sample parameters for the batch
    # To keep it fast, we use the same kernel/sigma for the entire batch
    # or we could loop if B is small. Given B=1 or 2, batch-wise is fine.
    
    k_size = get_random_kernel_size(7, 23)
    sigma = random.uniform(0.1, 3.0)
    
    # TF.gaussian_blur accepts [..., C, H, W]
    out = TF.gaussian_blur(img_tensor, kernel_size=k_size, sigma=[sigma, sigma])
    return out

def ng_downsample_upsample_torch(img_tensor):
    """
    Downsample then Upsample.
    """
    B, C, H, W = img_tensor.shape
    scale = random.choice([2, 4])
    
    # Downsample
    # mode='bilinear' requires 4D tensor
    lq = F.interpolate(img_tensor, scale_factor=1/scale, mode='bilinear', align_corners=False, recompute_scale_factor=False)
    
    # Upsample back to original resolution
    out = F.interpolate(lq, size=(H, W), mode='bilinear', align_corners=False)
    
    return out

def ng_stripe_noise_torch(img_tensor):
    """
    Add horizontal stripe noise.
    """
    B, C, H, W = img_tensor.shape
    device = img_tensor.device
    
    # g: multiplicative factor (1 + noise)
    # b: additive bias
    
    # Generate random params
    # g ~ N(0, 1) * (rand*0.07 + 0.03)
    # b ~ N(0, 1) * (rand*5)
    
    # Vectorized generation for Batch
    # We want different noise per row, so shape [B, 1, 1, W] is not correct for horizontal stripes?
    # Original code: 
    # g = np.random.randn(1, W) ...
    # noise = image * g + b
    # If shape is (1, W), it broadcasts to (H, W). This means vertical stripes (constant along columns)?
    # Wait, numpy broadcasting: (H, W, C) * (1, W). 
    # If image is (H, W), (1, W) broadcasts to (H, W). So each row gets SAME noise vector?
    # No, (1, W) means row 0 has W values. It repeats for all H rows? 
    # Yes, if numpy array is (H, W), multiplying by (1, W) broadcasts along H.
    # So every row is multiplied by the SAME vector `g`. This creates VERTICAL lines pattern.
    # BUT the function name is "stripe_noise". 
    # Let's assume the intention is stripes. 
    # Let's check original code again: 
    # g = np.random.randn(1, image.shape[1]) ...
    # image shape[1] is Width.
    # So g is (1, W).
    # If image is (H, W), g broadcasts to (H, W).
    # This means g[0, x] is applied to all y. The noise varies along x, but is constant along y.
    # This creates VERTICAL stripes.
    
    # Let's implement this logic with Torch.
    
    # Random strength factors
    # We use independent strength for each image in batch? Or same?
    # Let's use same strength scalar for batch, but independent noise maps.
    
    rand_g_scale = random.random() * 0.07 + 0.03
    rand_b_scale = random.random() * 5.0 / 255.0 # Normalize to 0-1 range roughly, assuming img is 0-1
    
    # Generate g and b vectors: [B, 1, 1, W] -> Broadcasts to [B, C, H, W]
    # g noise
    g_noise = torch.randn(B, 1, 1, W, device=device) * rand_g_scale
    
    # b noise
    b_noise = torch.randn(B, 1, 1, W, device=device) * rand_b_scale
    
    # Apply: out = img * (1 + g) + b
    # We clamp to 0-1
    out = img_tensor * (1.0 + g_noise) + b_noise
    out = torch.clamp(out, 0.0, 1.0)
    
    return out

def ng_nonuniform_optical_torch(img_tensor):
    """
    Non-uniform optical noise (Vignetting-like effect + noise).
    """
    B, C, H, W = img_tensor.shape
    device = img_tensor.device
    
    # Pre-compute grid if sizes are fixed? Or compute on fly.
    # It's fast enough on GPU.
    
    # Center of the noise pattern (random per batch or same?)
    # Let's randomize per batch to avoid sync. 
    # Actually, generating grids for each image in a batch with different centers is tricky without a loop.
    # Given B is small, we can loop or just use same center for the whole batch.
    # Let's use same center for the batch for efficiency.
    
    ch = random.randint(0, H-1)
    cw = random.randint(0, W-1)
    
    # Coordinate grids
    # y: [H, 1], x: [1, W]
    y = torch.arange(1, H + 1, dtype=torch.float32, device=device).unsqueeze(1)
    x = torch.arange(1, W + 1, dtype=torch.float32, device=device).unsqueeze(0)
    
    # Distance squared
    # p = sqrt((y-ch)^2 + (x-cw)^2)
    dist_sq = (y - (ch + 1)) ** 2 + (x - (cw + 1)) ** 2
    p = torch.sqrt(dist_sq)
    
    # Normalize p
    max_p = p.max()
    if max_p > 1e-6:
        p = p / max_p
        
    # Noise pattern: cos(p * pi/2)^4
    noise_pattern = torch.cos(p * math.pi / 2.0).pow(4) # [H, W]
    
    # Expand to [1, 1, H, W] for broadcasting
    noise_pattern = noise_pattern.unsqueeze(0).unsqueeze(0)
    
    # Delta: intensity of corruption
    # Original: randint(15, 75) for 0-255 image.
    # For 0-1 float image: (15~75)/255.0
    delta = random.randint(15, 75) / 255.0
    
    # Randomly choose additive or subtractive/inverse type
    # Original: if rand < 0.5: img + noise*delta else: img + (1-noise)*delta
    # We apply same choice for batch
    
    if random.random() < 0.5:
        # img + noise * delta
        out = img_tensor + noise_pattern * delta
    else:
        # img + (1 - noise) * delta
        out = img_tensor + (1.0 - noise_pattern) * delta
        
    return torch.clamp(out, 0.0, 1.0)


_NAME_TO_NG_FUNC_TORCH = {
    "Blur": ng_blur_torch,
    "DownsampleUpsample": ng_downsample_upsample_torch,
    "StripeNoise": ng_stripe_noise_torch,
    "NonuniformOptical": ng_nonuniform_optical_torch,
}


# ----------------------------------------
# NG Network class (Refactored)
# ----------------------------------------
class NG(nn.Module):
    def __init__(self, ng_types: list) -> None:
        super().__init__()

        self.type_num = len(ng_types)
        self.feature_extractor = FeatureExtractor(self.type_num)
        self.ng_types = ng_types
        
        # Verify types
        for name in self.ng_types:
            assert name in _NAME_TO_NG_FUNC_TORCH, f"Unknown ng_type: {name}"

    def forward(self, img_input: torch.Tensor):
        """
        img_input: [B, C, H, W], value range [0, 1]
        """
        batch_size = img_input.size(0)

        # 1. Predict weights
        # weights_type: [B, type_num * 5, 1, 1] (output of Conv2d 1x1 or similar)
        weights_pred = self.feature_extractor(img_input)
        
        # Reshape to [B, 5, type_num]
        # Note: The output of decoder is [B, type_num*5, 1, 1] if input is 256x256 and last conv is 8x8?
        # Let's check decoder architecture.
        # decoder_type: 
        #   downsample 64->128
        #   downsample 128->128
        #   Conv2d(128, type_num*5, 8, padding=0)
        # Input to decoder is 64x64 (from encoder).
        # Wait, encoder:
        #   Upsample to 256
        #   Conv 3->16 (stride 2) -> 128
        #   downsample 16->32 -> 64
        #   downsample 32->64 -> 32
        # Input image is usually cropped to 256 or 512.
        # If input is 256x256:
        #   Encoder:
        #     Upsample -> 256x256 (if input was smaller?) 
        #     If input is 256x256, Upsample -> 256x256.
        #     Conv 3->16, stride 2 -> 128x128
        #     down 16->32 -> 64x64
        #     down 32->64 -> 32x32
        #   Decoder:
        #     down 64->128 -> 16x16
        #     down 128->128 -> 8x8
        #     Conv2d 8x8 kernel -> 1x1 output.
        # So yes, output is [B, type_num*5, 1, 1].
        
        weights_pred = weights_pred.view(batch_size, 5, self.type_num)

        # 2. Iterative Degradation
        # We process the whole batch at once to maximize GPU usage
        
        current_img = img_input.clone()
        
        # Loop through 5 stages
        for stage in range(5):
            # Get weights for this stage: [B, type_num]
            w_stage = weights_pred[:, stage, :]
            w_stage = torch.softmax(w_stage, dim=1) # [B, type_num]
            
            # Prepare a tensor to accumulate weighted degradations
            # accumulated_deg: [B, C, H, W]
            accumulated_deg = torch.zeros_like(current_img)
            
            # For each degradation type, apply it to the whole batch and add weighted result
            for type_idx, ng_name in enumerate(self.ng_types):
                func = _NAME_TO_NG_FUNC_TORCH[ng_name]
                
                # Apply degradation function to the whole batch
                # The function handles randomness internally (batch-wise or broadcasted)
                deg_out = func(current_img)
                
                # Get weight for this type: [B]
                w = w_stage[:, type_idx].view(batch_size, 1, 1, 1)
                
                # Accumulate
                accumulated_deg += w * deg_out
            
            # Update current image for next stage
            current_img = accumulated_deg
            
        return current_img
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm
from albumentations import GaussNoise, Lambda, GaussianBlur, Compose
from functools import partial


# -----------------------------
# Helper functions from create_bsr_lr_blur.py
# -----------------------------
def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _odd_int(x: int, min_v: int = 3, max_v: int = 99) -> int:
    x = int(_clamp(x, min_v, max_v))
    if x % 2 == 0:
        x += 1
    return int(_clamp(x, min_v, max_v))


# -----------------------------
# Corruption functions from create_stripe_only.py
# -----------------------------
def stripe_noise(image, **params):
    g = np.random.randn(1, image.shape[1]) * (np.random.rand() * 0.07 + 0.03)
    b = np.random.randn(1, image.shape[1]) * (np.random.rand() * 5)
    if len(image.shape) == 3:
        g = np.expand_dims(g, -1)
        b = np.expand_dims(b, -1)
    noise = image * g + b
    image = np.clip(image.astype("float32") + noise.astype("float32"), 0, 255).astype("uint8")
    return image


def nonuniformity_optical(image, **params):
    if image.ndim == 2:
        h, w = image.shape
    elif image.ndim == 3:
        h, w, _ = image.shape
    else:
        raise ValueError(f"nonuniformity_optical expects 2D or 3D array, got shape {image.shape}")

    noise = np.ones((h, w), dtype="float32")
    idx_h = np.expand_dims(np.arange(1, h + 1), 1)
    idx_w = np.expand_dims(np.arange(1, w + 1), 0)
    delta = np.random.randint(15, 75 + 1)
    ch = np.random.randint(h)
    cw = np.random.randint(w)

    p = (np.abs(idx_h - ch) ** 2 + np.abs(idx_w - cw) ** 2) ** 0.5
    p /= np.max(p)
    noise *= p
    noise = np.cos(noise * np.pi / 2) ** 4

    if image.ndim == 3:
        noise = np.expand_dims(noise, axis=-1)

    img_f = image.astype("float32")
    if np.random.rand() < 0.5:
        img_corrupt = np.clip(img_f + noise * delta, 0, 255)
    else:
        img_corrupt = np.clip(img_f + (1.0 - noise) * delta, 0, 255)

    return img_corrupt.astype("uint8")


# -----------------------------
# Blur functions from create_bsr_lr_blur.py
# -----------------------------
def make_Blur(strength: float = 1.0):
    strength = float(strength)
    if strength <= 0:
        return Compose([], p=1.0)

    k_min = _odd_int(round(7 * strength))
    k_max = _odd_int(round(23 * strength))
    if k_max < k_min:
        k_max = k_min

    s_min = max(0.1, 1.0 * strength)
    s_max = max(s_min, 3.0 * strength)

    return Compose([GaussianBlur(blur_limit=(k_min, k_max), sigma_limit=(s_min, s_max), p=1.0)], p=1.0)


def downsample_bilinear(img: np.ndarray, scale: int) -> np.ndarray:
    if scale not in (2, 4):
        raise ValueError("sr_scale must be 2 or 4")

    pil = Image.fromarray(img, mode="L") if img.ndim == 2 else Image.fromarray(img)
    w, h = pil.size
    dw, dh = max(1, w // scale), max(1, h // scale)

    resample = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
    lr = pil.resize((dw, dh), resample=resample)
    out = np.array(lr)
    return out.astype(np.uint8, copy=False)


def degrade_one(img: np.ndarray, blur_strength: float, sr_scale: int) -> np.ndarray:
    x = {"image": img}
    x = make_Blur(blur_strength)(**x)
    blurred = x["image"]
    return downsample_bilinear(blurred, sr_scale)


def upsample_bilinear(img: np.ndarray, original_size: tuple) -> np.ndarray:
    pil = Image.fromarray(img, mode="L") if img.ndim == 2 else Image.fromarray(img)
    resample = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
    hr = pil.resize(original_size, resample=resample)
    return np.array(hr).astype(np.uint8, copy=False)


# ------------------------------
# FeatureExtractor & conv_downsample (from model_NG.py)
# ------------------------------
class FeatureExtractor(nn.Module):
    def __init__(self, type_num):
        super().__init__()

        self.encoder_type = nn.Sequential(
            nn.Upsample(size=(256, 256), mode='bilinear'),
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2), nn.InstanceNorm2d(16, affine=True),
            *conv_downsample(16, 32, normalization=True),
            *conv_downsample(32, 64, normalization=True)
        )

        self.decoder_type = nn.Sequential(
            *conv_downsample(64, 128, normalization=True),
            *conv_downsample(128, 128), nn.Dropout(p=0.5),
            nn.Conv2d(128, type_num * 5, 8, padding=0),
        )

    def forward(self, img_input):
        fea = self.encoder_type(img_input)
        weights_type = self.decoder_type(fea)
        return weights_type


def conv_downsample(in_filters, out_filters, normalization=False):
    layers = [nn.Conv2d(in_filters, out_filters, 3, stride=2, padding=1),
              nn.LeakyReLU(0.2)]
    if normalization:
        layers.append(nn.InstanceNorm2d(out_filters, affine=True))
    return layers


# ----------------------------------------
# Helper functions for Torch Tensor <-> Numpy uint8
# ----------------------------------------
def _tensor_to_uint8(image_tensor: torch.Tensor):
    assert image_tensor.dim() == 3, f"expect [C,H,W], got {image_tensor.shape}"

    device = image_tensor.device
    dtype = image_tensor.dtype

    x = image_tensor.detach().cpu().clone()
    x_min, x_max = float(x.min()), float(x.max())
    was_01 = x_max <= 1.0 + 1e-6

    if was_01:
        x = x * 255.0

    x = x.clamp(0, 255).to(torch.uint8)
    x = x.permute(1, 2, 0).numpy()
    return x, device, dtype, was_01


def _uint8_to_tensor(img_np: np.ndarray, device, dtype, was_01: bool):
    x = torch.from_numpy(img_np).permute(2, 0, 1).to(device)
    if was_01:
        x = x.float() / 255.0
        if dtype.is_floating_point:
            x = x.to(dtype)
    else:
        x = x.to(dtype)
    return x


def _apply_albu_transform(image_tensor: torch.Tensor, albu_transform, seed=None) -> torch.Tensor:
    img_np, device, dtype, was_01 = _tensor_to_uint8(image_tensor)
    aug = albu_transform(image=img_np)["image"]
    out_tensor = _uint8_to_tensor(aug, device, dtype, was_01)
    return out_tensor


# ----------------------------------------
# NG corruption functions
# ----------------------------------------
def ng_blur(image_tensor: torch.Tensor, *args) -> torch.Tensor:
    albu_t = make_Blur(strength=1.0)
    return _apply_albu_transform(image_tensor, albu_t)


def ng_stripe_only(image_tensor: torch.Tensor, *args) -> torch.Tensor:
    albu_t = Compose([
        Lambda(image=stripe_noise, p=1.0)
    ], p=1.0)
    return _apply_albu_transform(image_tensor, albu_t)


def ng_nonuniform_only(image_tensor: torch.Tensor, *args) -> torch.Tensor:
    albu_t = Compose([
        Lambda(image=nonuniformity_optical, p=1.0)
    ], p=1.0)
    return _apply_albu_transform(image_tensor, albu_t)


def ng_downsample_upsample(image_tensor: torch.Tensor, *args) -> torch.Tensor:
    img_np, device, dtype, was_01 = _tensor_to_uint8(image_tensor)
    original_size = (img_np.shape[1], img_np.shape[0])
    
    sr_scale = random.choice([2, 4])
    degraded_np = degrade_one(img_np, blur_strength=1.0, sr_scale=sr_scale)
    upsampled_np = upsample_bilinear(degraded_np, original_size)
    
    return _uint8_to_tensor(upsampled_np, device, dtype, was_01)


# ----------------------------------------
# Name to function mapping (4 corruption types only)
# ----------------------------------------
_NAME_TO_NG_FUNC_CORRUPT = {
    "Blur": ng_blur,
    "DownsampleUpsample": ng_downsample_upsample,
    "StripeNoise": ng_stripe_only,
    "NonuniformOptical": ng_nonuniform_only,
}


# ----------------------------------------
# NG Network class
# ----------------------------------------
class NG(nn.Module):
    def __init__(self, ng_types: list) -> None:
        super().__init__()

        self.type_num = len(ng_types)
        self.feature_extractor = FeatureExtractor(self.type_num)
        self.ng_types = ng_types

        for name in self.ng_types:
            assert name in _NAME_TO_NG_FUNC_CORRUPT, f"Unknown ng_type: {name}"

    def forward(self, img_input: torch.Tensor):
        batch_size = img_input.size(0)

        weights_type = self.feature_extractor(img_input)
        weights_type = weights_type.view(batch_size, 5, self.type_num)

        img_batch = []
        for i, weight_type in enumerate(weights_type):
            single_img = img_input[i]
            weight_type = torch.softmax(weight_type, dim=1)

            seed = random.random()

            for w_t in weight_type:
                degraded = torch.zeros_like(single_img)
                for ind, ng_type in enumerate(self.ng_types):
                    func = _NAME_TO_NG_FUNC_CORRUPT[ng_type]
                    degraded_img = func(single_img, seed)
                    degraded = degraded + w_t[ind] * degraded_img

                single_img = degraded

            img_batch.append(single_img.unsqueeze(0))

        img_out = torch.cat(img_batch, dim=0)
        return img_out
