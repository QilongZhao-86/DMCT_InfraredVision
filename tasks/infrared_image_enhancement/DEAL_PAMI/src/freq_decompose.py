import torch
import torch.nn as nn
import torch.nn.functional as F
from guided_filter_pytorch.guided_filter import ConvGuidedFilter


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        # 输入 2 个通道（avg 和 max），输出 1 个通道的空间注意力图
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x):
        # x: [B, C, H, W]
        avg_out = torch.mean(x, dim=1, keepdim=True)  # [B, 1, H, W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # [B, 1, H, W]
        x_cat = torch.cat([avg_out, max_out], dim=1)  # [B, 2, H, W]
        attn = self.conv(x_cat)  # [B, 1, H, W]
        attn = torch.sigmoid(attn)  # (0,1)
        return attn


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False)
        )

    def forward(self, x):
        """
        x: [B, C, H, W]
        return: w: [B, C, 1, 1]
        """
        B, C, H, W = x.shape

        # 全局平均池化：每个通道一个数
        gap = F.adaptive_avg_pool2d(x, 1).view(B, C)  # [B, C]

        # MLP 生成通道权重
        w = self.mlp(gap)  # [B, C]
        w = torch.sigmoid(w).view(B, C, 1, 1)  # [B, C, 1, 1]

        return w


class HighLowPyramid(nn.Module):
    """
    基于 ConvGuidedFilter 的高低频分解 + 可学习 alpha 融合：
        low  = ConvGuidedFilter(x, x, x)
        high = x - low
        S    = alpha * high + (1 - alpha) * low

    支持动态尺寸计算：当 sizes=None 时，根据输入图像尺寸自动计算UNet各层对应的高低频特征尺寸
    """

    def __init__(self, channels=3, out_channels=32, radius=2, sizes=None):
        super().__init__()
        self.guided_filter = ConvGuidedFilter(radius=radius, norm=nn.BatchNorm2d)
        self.spatial_attn = SpatialAttention()
        self.channel_attn = ChannelAttention(channels=out_channels, reduction=8)
        self.sizes = sizes

        self.pre_conv = nn.Conv2d(
            in_channels=channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            bias=True
        )
        self.pre_act = nn.ReLU(inplace=True)

        self.proj = nn.Conv2d(
            in_channels=channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            bias=True
        )

    def _compute_hilo_sizes(self, input_h, input_w, vae_down=8):
        """
        根据输入图像尺寸自动计算UNet各层对应的高低频特征尺寸
        返回9层金字塔: [down_adapter0, down_adapter1, down_adapter2, down_adapter3, mid_adapter, up_adapter0, up_adapter1, up_adapter2, up_adapter3]
        注意：
        - down_adapters是在down_block执行downsample之后才调用的，所以对应的是下采样后的尺寸
        - up_adapters是在upsample_block之后调用的，所以对应的是上采样后的尺寸
        """
        latent_h, latent_w = input_h // vae_down, input_w // vae_down

        sizes = [
            (latent_h // 2, latent_w // 2),  # idx 0: down_adapter[0] (32x40 for 512x640 input)
            (latent_h // 4, latent_w // 4),  # idx 1: down_adapter[1] (16x20)
            (latent_h // 8, latent_w // 8),  # idx 2: down_adapter[2] (8x10)
            (latent_h // 8, latent_w // 8),  # idx 3: down_adapter[3] (8x10)
            (latent_h // 8, latent_w // 8),  # idx 4: mid_adapter (8x10)
            (latent_h // 4, latent_w // 4),  # idx 5: up_adapter[0] (16x20)
            (latent_h // 2, latent_w // 2),  # idx 6: up_adapter[1] (32x40)
            (latent_h, latent_w),  # idx 7: up_adapter[2] (64x80)
            (latent_h, latent_w),  # idx 8: up_adapter[3] (64x80)
        ]

        return sizes

    def forward(self, x):

        low = self.guided_filter(x, x, x)  # (B,3,H,W)
        high = x - low

        x = self.pre_act(self.pre_conv(x))

        # 高频
        e = self.spatial_attn(x)

        w = self.channel_attn(x)

        low = self.proj(low)  # (B,32,H,W)
        high = self.proj(high)

        high = e * high
        low = (1.0 - e) * low * w

        # 动态计算或使用预设sizes
        if self.sizes is None:
            B, C, H, W = x.shape
            sizes = self._compute_hilo_sizes(H, W, vae_down=8)
        else:
            sizes = self.sizes
        print(sizes)
        low_list = []
        high_list = []
        for size in sizes:
            low_list.append(F.interpolate(low, size=size, mode='bilinear', align_corners=False))
            high_list.append(F.interpolate(high, size=size, mode='bilinear', align_corners=False))

        return low_list, high_list