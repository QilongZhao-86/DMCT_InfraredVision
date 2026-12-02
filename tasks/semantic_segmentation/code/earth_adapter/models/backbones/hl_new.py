import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import math
import torch
import torch.nn as nn
from torch import Tensor
from typing import Tuple
from guided_filter_pytorch.guided_filter import ConvGuidedFilter
from guided_filter_pytorch.guided_filter import GuidedFilter


class TokenLowPass(nn.Module):
    """
    Learnable token-domain low-pass (NO FFT):
    acts like ConvGuidedFilter but on token grid.
    """
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size

        # depthwise conv on token grid (local smoothing)
        self.dw_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
            bias=False,
        )

    @staticmethod
    def _infer_hw(L: int) -> Tuple[int, int]:
        H = int(math.sqrt(L))
        while H > 1 and (L % H != 0):
            H -= 1
        W = L // H
        return H, W


    def forward(self, patch_tokens: Tensor) -> Tensor:
        """
        patch_tokens: (B, Lp, C)
        return fl:     (B, Lp, C)
        """
        B, Lp, C = patch_tokens.shape
        H, W = self._infer_hw(Lp)

        x = patch_tokens.transpose(1, 2).contiguous().view(B, C, H, W)
        x = self.dw_conv(x)   # learnable smoothing
        fl = x.flatten(2).transpose(1, 2).contiguous()
        return fl


class TokenHighLowAligner(nn.Module):
    """
    Token-domain High/Low decomposition (NO FFT, NO pyramid)

    Aligned with Conv HighLowPyramid:
      fl = Smooth(x)
      fh = x - fl
      fl/fh -> Linear -> LN
    """

    def __init__(
        self,
        channels: int,
        hl_channels: int = 64,
        kernel_size: int = 3,
        has_cls: bool = True,
        **kwarg,
    ):
        super().__init__()
        self.channels = channels
        self.hl_channels = hl_channels
        self.has_cls = has_cls

        self.lowpass = TokenLowPass(channels, kernel_size=kernel_size)


        self.low_proj = nn.Linear(channels, hl_channels)
        self.high_proj = nn.Linear(channels, hl_channels)
        self.low_norm = nn.LayerNorm(hl_channels)
        self.high_norm = nn.LayerNorm(hl_channels)

    def forward(self, feats: Tensor, has_cls: bool = True, batch_first: bool = True):
        """
        feats:
          [B, L, C] or [L, B, C]

        return:
          f_low, f_high: [B, L_patch, hl_channels]
        """
        if not batch_first:
            feats = feats.permute(1, 0, 2).contiguous()

        if has_cls:
            patch = feats[:, 1:, :]   # remove cls
        else:
            patch = feats
 
      
        fl_raw = self.lowpass(patch)

  
        fh_raw = patch - fl_raw

  
        f_low = self.low_norm(self.low_proj(fl_raw))
        f_high = self.high_norm(self.high_proj(fh_raw))

        return f_low, f_high


def _infer_hw(n_patches: int) -> Tuple[int, int]:
    """Infer (H,W) from number of patch tokens (no cls), robust to non-square."""
    H = int(math.sqrt(n_patches))
    while H > 1 and (n_patches % H != 0):
        H -= 1
    W = n_patches // H
    return H, W



# class FFTBlock(nn.Module):
#     """
#     Your FFT logic: fft2 -> shift -> low-pass mask -> ifft2 (real)
#     """
#     def __init__(self, cutoff_ratio: float = 0.25):
#         super().__init__()
#         self.cutoff_ratio = cutoff_ratio

#     def forward(self, x: Tensor) -> Tensor:
#         """
#         x: (B,C,H,W)
#         """
#         B, C, H, W = x.shape
#         fft = torch.fft.fft2(x, norm="ortho")
#         fft_shifted = torch.fft.fftshift(fft, dim=(-2, -1))

#         cutoff = int(min(H, W) * self.cutoff_ratio / 2.0)
#         mask_low = torch.zeros_like(fft_shifted)
#         cx, cy = H // 2, W // 2
#         if cutoff > 0:
#             mask_low[:, :, cx - cutoff:cx + cutoff, cy - cutoff:cy + cutoff] = 1.0

#         fft_low = fft_shifted * mask_low
#         x_low = torch.fft.ifft2(torch.fft.ifftshift(fft_low, dim=(-2, -1)), norm="ortho").real
#         return x_low


# class hl_fft_token_adapter(nn.Module):
#     """
#     Token-level adapter for DinoV2 segmentation:

#     Input:
#       x:      (B,N,C) or (N,B,C) depending on batch_first
#       x_low:  same token shape as x (or patch-only)  -> provided by your HL module
#       x_high: same token shape as x (or patch-only)

#     Process (patch tokens only):
#       low  -> (B,C,H,W) -> 1x1 conv -> FFTBlock -> ReLU -> low'
#       high -> (B,C,H,W) -> 1x1 conv -> FFTBlock -> ReLU -> high'
#       fused = beta_l * low' + beta_h * high'
#       delta = fuse( fused )  # (B,C,H,W) -> (B,in_channels,H,W)
#       out_patch = x_patch + delta (flatten back to tokens)
#       cls token: kept as residual or unchanged (default unchanged)
#     """
#     def __init__(
#         self,
#         in_channels: int,
#         hl_channels: int = 32,
#         hidden_dim: Optional[int] = None,
#         cutoff_ratio: float = 0.25,
#         beta_init: float = 0.1,
#         keep_cls: bool = True,
#         **kwarg,
#     ):
#         super().__init__()
#         self.in_channels = in_channels
#         self.hl_channels = hl_channels
#         self.hidden_dim = hidden_dim or in_channels
#         self.keep_cls = keep_cls
#         self.cutoff_ratio = cutoff_ratio

#         self.low_path = nn.Sequential(
#             nn.Conv2d(hl_channels, hl_channels, kernel_size=1, bias=True),
#             FFTBlock(cutoff_ratio=self.cutoff_ratio),
#             nn.ReLU(inplace=True),
#         )
#         self.high_path = nn.Sequential(
#             nn.Conv2d(hl_channels, hl_channels, kernel_size=1, bias=True),
#             FFTBlock(cutoff_ratio=self.cutoff_ratio),
#             nn.ReLU(inplace=True),
#         )

#         self.beta_l = nn.Parameter(torch.tensor(0.1))
#         self.beta_h = nn.Parameter(torch.tensor(0.1))

#         self.fuse = nn.Sequential(
#             nn.Conv2d(hl_channels, self.hidden_dim, kernel_size=1, bias=True),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(self.hidden_dim, in_channels, kernel_size=1, bias=True),
#         )

#     def forward(
#         self,
#         x: Tensor,
#         x_low: Tensor,
#         x_high: Tensor,
#         batch_first: bool = True,
#         has_cls_token: bool = True,
#         **kwargs,
#     ) -> Tensor:
#         # ---- unify to (B,N,C)
#         if not batch_first:
#             x = x.transpose(0, 1).contiguous()
#             x_low = x_low.transpose(0, 1).contiguous()
#             x_high = x_high.transpose(0, 1).contiguous()

#         B, N, C = x.shape
#         assert C == self.in_channels, \
#             f"in_channels mismatch: got {C}, expect {self.in_channels}"

#         # ---- split cls / patch tokens
#         if has_cls_token:
#             cls = x[:, :1, :]          # (B,1,C)
#             x_patch = x[:, 1:, :]      # (B,Lp,C)

#             # x_low / x_high 可能带 cls，也可能不带
#             low_patch = x_low[:, 1:, :] if x_low.shape[1] == N else x_low
#             high_patch = x_high[:, 1:, :] if x_high.shape[1] == N else x_high
#         else:
#             cls = None
#             x_patch = x
#             low_patch = x_low
#             high_patch = x_high

#         # ---- sanity check
#         assert x_patch.shape[1] == low_patch.shape[1] == high_patch.shape[1], \
#             "Patch token length mismatch among x / x_low / x_high"

#         # ---- infer spatial size
#         H, W = _infer_hw(x_patch.shape[1])

#         # ---- token -> feature map
#         fd = x_patch.transpose(1, 2).contiguous().view(
#             B, self.in_channels, H, W
#         )  # (B,C,H,W)

#         # ⚠️ 关键修复点：low / high 用 hl_channels
#         low_map = low_patch.transpose(1, 2).contiguous().view(
#             B, self.hl_channels, H, W
#         )  # (B,hl,H,W)

#         high_map = high_patch.transpose(1, 2).contiguous().view(
#             B, self.hl_channels, H, W
#         )  # (B,hl,H,W)

#         # ---- refine high / low once (no pyramid)
#         fl_p = self.low_path(low_map)      # (B,hl,H,W)
#         fh_p = self.high_path(high_map)    # (B,hl,H,W)

#         fused = self.beta_l * fl_p + self.beta_h * fh_p   # (B,hl,H,W)
#         delta = self.fuse(fused)                           # (B,C,H,W)

#         # ---- residual
#         out_map = fd + delta
#         out_patch = out_map.flatten(2).transpose(1, 2).contiguous()  # (B,Lp,C)

#         # ---- restore cls token
#         if has_cls_token:
#             out = torch.cat([cls, out_patch], dim=1)
#         else:
#             out = out_patch

#         # ---- restore layout
#         if not batch_first:
#             out = out.transpose(0, 1).contiguous()

#         return out



# # # -------- factory functions for your moe_adapter dict --------
# # def hl_adapter(**adapter_config):
# #     """
# #     Usage in config:
# #       moe_adapter_type="hl_adapter"
# #       adapter_config = dict(in_channels=..., hl_channels=32, hidden_dim=64, cutoff_ratio=0.25, beta_init=0.1)
# #     """
# #     return HLAdapterTokenFFT(**adapter_config)
class FFTBlock(nn.Module):
    """
    FFT filter with selectable mode: "low" or "high"
    """
    def __init__(self, cutoff_ratio: float = 0.25, mode: str = "low"):
        super().__init__()
        assert mode in ("low", "high")
        self.cutoff_ratio = cutoff_ratio
        self.mode = mode

    def forward(self, x: Tensor) -> Tensor:
        """
        x: (B,C,H,W)
        """
        B, C, H, W = x.shape
        fft = torch.fft.fft2(x, norm="ortho")
        fft_shifted = torch.fft.fftshift(fft, dim=(-2, -1))

        cutoff = int(min(H, W) * self.cutoff_ratio / 2.0)
        mask_low = torch.zeros_like(fft_shifted)
        cx, cy = H // 2, W // 2
        if cutoff > 0:
            mask_low[:, :, cx - cutoff:cx + cutoff, cy - cutoff:cy + cutoff] = 1.0

        if self.mode == "low":
            fft_f = fft_shifted * mask_low
        else:
            fft_f = fft_shifted * (1.0 - mask_low)

        out = torch.fft.ifft2(torch.fft.ifftshift(fft_f, dim=(-2, -1)), norm="ortho").real
        return out


class FiLMFromFHFL(nn.Module):
    """
    Same as your final version:
      cond = GAP(fh_p) || GAP(fl_p)
      (gamma, beta) = MLP(cond)
      fd_mod = fd_p * (1 + gamma) + beta
    """
    def __init__(self, hl_channels: int, hidden: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * hl_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 2 * hl_channels),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, fd_p: Tensor, fh_p: Tensor, fl_p: Tensor) -> Tensor:
        cond = torch.cat([fh_p.mean((2, 3)), fl_p.mean((2, 3))], dim=1)  # (B,2C)
        gb = self.mlp(cond)                                              # (B,2C)
        gamma, beta = gb.chunk(2, dim=1)                                 # each (B,C)
        gamma = gamma[:, :, None, None]
        beta  = beta[:, :, None, None]
        return fd_p * (1.0 + gamma) + beta
    
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x):
        # x: [B, C, H, W]
        avg_out = torch.mean(x, dim=1, keepdim=True)          # [B, 1, H, W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)        # [B, 1, H, W]
        x_cat = torch.cat([avg_out, max_out], dim=1)          # [B, 2, H, W]
        attn = self.conv(x_cat)                               # [B, 1, H, W]
        attn = torch.sigmoid(attn)                            # (0,1)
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

        gap = F.adaptive_avg_pool2d(x, 1).view(B, C)   # [B, C]

        w = self.mlp(gap)                              # [B, C]
        w = torch.sigmoid(w).view(B, C, 1, 1)          # [B, C, 1, 1]

        return w

# class hl_fft_token_adapter(nn.Module):
#     """
#     Token-level adapter with your final MultiScaleAdapter logic migrated in.

#     Inputs:
#       x:      (B,N,C) or (N,B,C)
#       x_low:  (B,Lp,hl) or (B,N,hl)  (patch-only or includes cls)
#       x_high: (B,Lp,hl) or (B,N,hl)

#     Outputs:
#       out: same shape as x
#     """
#     def __init__(
#         self,
#         in_channels: int,
#         hl_channels: int = 32,
#         hidden_dim: Optional[int] = None,
#         cutoff_ratio: float = 0.25,
#         beta_init: float = 0.1,
#         keep_cls: bool = True,
#         film_hidden: int = 128,
#         **kwarg,
#     ):
#         super().__init__()
#         self.in_channels = in_channels
#         self.hl_channels = hl_channels
#         self.hidden_dim = hidden_dim or in_channels
#         self.keep_cls = keep_cls
#         self.cutoff_ratio = cutoff_ratio

#         self.film = FiLMFromFHFL(hl_channels, hidden=film_hidden)

#         self.low_path = nn.Sequential(
#             nn.Conv2d(hl_channels, hl_channels, kernel_size=1, bias=True),
#             FFTBlock(cutoff_ratio=self.cutoff_ratio, mode="low"),
#             nn.ReLU(inplace=True),
#         )
#         self.high_path = nn.Sequential(
#             nn.Conv2d(hl_channels, hl_channels, kernel_size=1, bias=True),
#             FFTBlock(cutoff_ratio=self.cutoff_ratio, mode="high"),
#             nn.ReLU(inplace=True),
#         )


#         self.fd_proj = nn.Conv2d(in_channels, hl_channels, kernel_size=1, bias=True)


#         self.beta_l = nn.Parameter(torch.tensor(float(beta_init)))
#         self.beta_h = nn.Parameter(torch.tensor(float(beta_init)))

#         self.fuse = nn.Sequential(
#             nn.Conv2d(hl_channels, self.hidden_dim, kernel_size=1, bias=True),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(self.hidden_dim, in_channels, kernel_size=1, bias=True),
#         )
#         nn.init.zeros_(self.fuse[-1].weight)
#         nn.init.zeros_(self.fuse[-1].bias)

#     def forward(
#         self,
#         x: Tensor,
#         x_low: Tensor,
#         x_high: Tensor,
#         batch_first: bool = True,
#         has_cls_token: bool = True,
#         **kwargs,
#     ) -> Tensor:

#         if not batch_first:
#             x = x.transpose(0, 1).contiguous()
#             x_low = x_low.transpose(0, 1).contiguous()
#             x_high = x_high.transpose(0, 1).contiguous()

#         B, N, C = x.shape
#         assert C == self.in_channels, \
#             f"in_channels mismatch: got {C}, expect {self.in_channels}"

#         if has_cls_token:
#             cls = x[:, :1, :]          # (B,1,C)
#             x_patch = x[:, 1:, :]      # (B,Lp,C)

#             low_patch = x_low[:, 1:, :] if x_low.shape[1] == N else x_low
#             high_patch = x_high[:, 1:, :] if x_high.shape[1] == N else x_high
#         else:
#             cls = None
#             x_patch = x
#             low_patch = x_low
#             high_patch = x_high

#         assert x_patch.shape[1] == low_patch.shape[1] == high_patch.shape[1], \
#             "Patch token length mismatch among x / x_low / x_high"
#         assert low_patch.shape[2] == self.hl_channels and high_patch.shape[2] == self.hl_channels, \
#             f"x_low/x_high channel mismatch: expect hl_channels={self.hl_channels}"


#         H, W = _infer_hw(x_patch.shape[1])


#         fd = x_patch.transpose(1, 2).contiguous().view(B, self.in_channels, H, W)   # (B,C,H,W)
#         fl = low_patch.transpose(1, 2).contiguous().view(B, self.hl_channels, H, W) # (B,hl,H,W)
#         fh = high_patch.transpose(1, 2).contiguous().view(B, self.hl_channels, H, W)# (B,hl,H,W)


#         fl_p = self.low_path(fl)            # (B,hl,H,W)
#         fh_p = self.high_path(fh)           # (B,hl,H,W)
#         fd_p = self.fd_proj(fd)             # (B,hl,H,W)

#         fd_mod = self.film(fd_p, fh_p, fl_p)

#         fused = fd_mod + self.beta_l * fl_p + self.beta_h * fh_p
#         delta = self.fuse(fused)            # (B,C,H,W)

#         out_map = fd + delta
#         out_patch = out_map.flatten(2).transpose(1, 2).contiguous()  # (B,Lp,C)


#         if has_cls_token:
#             out = torch.cat([cls, out_patch], dim=1)
#         else:
#             out = out_patch

#         if not batch_first:
#             out = out.transpose(0, 1).contiguous()

#         return out



# new test

class hl_fft_token_adapter(nn.Module):
    """
    保持原接口：
      forward(x, x_low, x_high, batch_first=True, has_cls_token=True) -> out

    变化：
      - 在 token map 上对 x_low/x_high 做 residue-guided multi-(r,eps) GuidedFilter decomposition
      - 生成 fl_p/fh_p 仍然走 low_path/high_path + FFT
      - fd_p 仍然来自 x_patch 的 fd_proj
      - FiLM + fused + fuse + residual 不变
    """
    def __init__(
        self,
        in_channels: int,
        hl_channels: int = 32,
        hidden_dim: Optional[int] = None,
        cutoff_ratio: float = 0.25,
        beta_init: float = 0.1,
        keep_cls: bool = True,
        film_hidden: int = 128,
        radiux=(4,),
        eps_list=(1e-3, 1e-4),
        use_attention: bool = False,   
        **kwarg,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hl_channels = hl_channels
        self.hidden_dim = hidden_dim or in_channels
        self.keep_cls = keep_cls
        self.cutoff_ratio = cutoff_ratio

        self.radiux = list(radiux)
        self.eps_list = list(eps_list)
        self.num_branches = len(self.radiux) * len(self.eps_list)

        cat_ch = hl_channels * self.num_branches
        self.proj_l = nn.Conv2d(cat_ch, hl_channels, kernel_size=1, bias=True)
        self.proj_h = nn.Conv2d(cat_ch, hl_channels, kernel_size=1, bias=True)

        self.use_attention = use_attention
        if use_attention:
            self.spatial_attn = SpatialAttention()
            self.channel_attn = ChannelAttention(channels=hl_channels, reduction=8)

        # --- original adapter parts ---
        self.film = FiLMFromFHFL(hl_channels, hidden=film_hidden)

        self.low_path = nn.Sequential(
            nn.Conv2d(hl_channels, hl_channels, kernel_size=1, bias=True),
            FFTBlock(cutoff_ratio=self.cutoff_ratio, mode="low"),
            nn.ReLU(inplace=True),
        )
        self.high_path = nn.Sequential(
            nn.Conv2d(hl_channels, hl_channels, kernel_size=1, bias=True),
            FFTBlock(cutoff_ratio=self.cutoff_ratio, mode="high"),
            nn.ReLU(inplace=True),
        )

        self.fd_proj = nn.Conv2d(in_channels, hl_channels, kernel_size=1, bias=True)

        self.beta_l = nn.Parameter(torch.tensor(float(beta_init)))
        self.beta_h = nn.Parameter(torch.tensor(float(beta_init)))

        self.fuse = nn.Sequential(
            nn.Conv2d(hl_channels, self.hidden_dim, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.hidden_dim, in_channels, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    @staticmethod
    def _get_residue(x: Tensor) -> Tensor:
        """
        x: (B,C,H,W) -> (B,1,H,W)
        Cell_Decom style residue = max-min across channels
        """
        max_c = torch.max(x, dim=1, keepdim=True)[0]
        min_c = torch.min(x, dim=1, keepdim=True)[0]
        return max_c - min_c

    def _decomposition(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Cell_Decom style:
          res = max-min
          for (r,eps):
             LF = GuidedFilter(r,eps)(res, x)
             HF = x - LF
          cat along channel -> (B, C*num_branches, H, W)
        """
        res = self._get_residue(x)
        LF_list, HF_list = [], []
        for r in self.radiux:
            for eps in self.eps_list:
                gf = GuidedFilter(r, eps)   # 用位置参数，避免 radius= 兼容问题
                LF = gf(res, x)
                LF_list.append(LF)
                HF_list.append(x - LF)
        LF_cat = torch.cat(LF_list, dim=1)
        HF_cat = torch.cat(HF_list, dim=1)
        return LF_cat, HF_cat

    def forward(
        self,
        x: Tensor,
        x_low: Tensor,
        x_high: Tensor,
        batch_first: bool = True,
        has_cls_token: bool = True,
        **kwargs,
    ) -> Tensor:

        if not batch_first:
            x = x.transpose(0, 1).contiguous()
            x_low = x_low.transpose(0, 1).contiguous()
            x_high = x_high.transpose(0, 1).contiguous()

        B, N, C = x.shape
        assert C == self.in_channels, f"in_channels mismatch: got {C}, expect {self.in_channels}"

        if has_cls_token:
            cls = x[:, :1, :]
            x_patch = x[:, 1:, :]

            low_patch = x_low[:, 1:, :] if x_low.shape[1] == N else x_low
            high_patch = x_high[:, 1:, :] if x_high.shape[1] == N else x_high
        else:
            cls = None
            x_patch = x
            low_patch = x_low
            high_patch = x_high

        assert x_patch.shape[1] == low_patch.shape[1] == high_patch.shape[1], \
            "Patch token length mismatch among x / x_low / x_high"
        assert low_patch.shape[2] == self.hl_channels and high_patch.shape[2] == self.hl_channels, \
            f"x_low/x_high channel mismatch: expect hl_channels={self.hl_channels}"

        # ---- infer spatial size on token grid
        H, W = _infer_hw(x_patch.shape[1])

        # ---- token -> map
        fd = x_patch.transpose(1, 2).contiguous().view(B, self.in_channels, H, W)       # (B,C,H,W)
        fl_in = low_patch.transpose(1, 2).contiguous().view(B, self.hl_channels, H, W) # (B,hl,H,W)
        fh_in = high_patch.transpose(1, 2).contiguous().view(B, self.hl_channels, H, W)# (B,hl,H,W)

        # ==========================================================
        # 关键替换点：把 fl_in / fh_in 走 Cell_Decom 的 decomposition
        # ==========================================================
        LF_cat_l, HF_cat_l = self._decomposition(fl_in)  # 都是 (B, hl*num_branches, H, W)
        LF_cat_h, HF_cat_h = self._decomposition(fh_in)

        # 将 cat 后的 LF/HF 压回 hl_channels，形成最终 low/high 表示
        fl = self.proj_l(LF_cat_l)   # (B,hl,H,W)
        fh = self.proj_h(HF_cat_h)   # (B,hl,H,W)

        # 可选 attention（默认关，更稳）
        if self.use_attention:
            feat_att = fl + fh
            e = self.spatial_attn(feat_att)     # (B,1,H,W)
            w = self.channel_attn(feat_att)     # (B,hl,1,1)
            fh = e * fh
            fl = (1.0 - e) * fl * w

        # ---- original FFT refine
        fl_p = self.low_path(fl)     # (B,hl,H,W)
        fh_p = self.high_path(fh)    # (B,hl,H,W)
        fd_p = self.fd_proj(fd)      # (B,hl,H,W)

        # ---- FiLM + fuse
        fd_mod = self.film(fd_p, fh_p, fl_p)
        fused = fd_mod + self.beta_l * fl_p + self.beta_h * fh_p
        delta = self.fuse(fused)     # (B,C,H,W)

        out_map = fd + delta
        out_patch = out_map.flatten(2).transpose(1, 2).contiguous()  # (B,Lp,C)

        # ---- restore cls
        if has_cls_token:
            out = torch.cat([cls, out_patch], dim=1)
        else:
            out = out_patch

        if not batch_first:
            out = out.transpose(0, 1).contiguous()

        return out
