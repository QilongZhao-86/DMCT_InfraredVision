# import torch
# import torch.nn as nn
# import math
# class FFTHighLowAligner(nn.Module):
#     def __init__(self, channels, hl_channels=64, cutoff_ratio=0.2, **kwargs):
#         super().__init__()
#         self.cutoff_ratio = cutoff_ratio
#         # 把 C -> hl_channels
#         self.low_proj = nn.Linear(channels, hl_channels)
#         self.high_proj = nn.Linear(channels, hl_channels)

#     @staticmethod
#     def _get_hw(L):
#         H = int(math.sqrt(L))
#         while L % H != 0:
#             H -= 1
#         return H, L // H

#     def decompose_fft_patch(self, patch_feats_LBC):
#         # patch_feats_LBC: [L_patch, B, C]
#         L, B, C = patch_feats_LBC.shape
#         H, W = self._get_hw(L)

#         x = patch_feats_LBC.permute(1, 2, 0).reshape(B, C, H, W)  # [B,C,H,W]
#         fft = torch.fft.fft2(x, norm='ortho')
#         fft = torch.fft.fftshift(fft, dim=(-2, -1))

#         cutoff = int(min(H, W) * self.cutoff_ratio // 2)
#         cx, cy = H // 2, W // 2
#         mask = torch.zeros_like(fft)
#         hs, he = max(0, cx-cutoff), min(H, cx+cutoff)
#         ws, we = max(0, cy-cutoff), min(W, cy+cutoff)
#         mask[:, :, hs:he, ws:we] = 1

#         low  = torch.fft.ifft2(torch.fft.ifftshift(fft * mask, dim=(-2, -1)), norm='ortho').real
#         high = torch.fft.ifft2(torch.fft.ifftshift(fft * (1 - mask), dim=(-2, -1)), norm='ortho').real

#         # 回到 [B, L_patch, C]
#         low  = low.flatten(2).permute(0, 2, 1).contiguous()
#         high = high.flatten(2).permute(0, 2, 1).contiguous()
#         return low, high, H, W

#     def forward(self, feats, has_cls=True):
#         # feats: [B,3,H,W] or [B,C,H,W]
#         if feats.dim() == 4:
#             B, C, H, W = feats.shape
#             x = feats

#             fft = torch.fft.fft2(x, norm='ortho')
#             fft = torch.fft.fftshift(fft, dim=(-2, -1))

#             cutoff = int(min(H, W) * self.cutoff_ratio // 2)
#             cx, cy = H // 2, W // 2
#             mask = torch.zeros_like(fft)
#             hs, he = max(0, cx-cutoff), min(H, cx+cutoff)
#             ws, we = max(0, cy-cutoff), min(W, cy+cutoff)
#             mask[:, :, hs:he, ws:we] = 1

#             low  = torch.fft.ifft2(torch.fft.ifftshift(fft * mask, dim=(-2, -1)), norm='ortho').real
#             high = torch.fft.ifft2(torch.fft.ifftshift(fft * (1 - mask), dim=(-2, -1)), norm='ortho').real

#             # 如果你后续 low_proj/high_proj 是 Linear(C->hl)，那这里需要先转 token
#             # 把 [B,C,H,W] -> [B,HW,C]
#             low_BLC  = low.flatten(2).transpose(1, 2).contiguous()
#             high_BLC = high.flatten(2).transpose(1, 2).contiguous()

#             f_low  = self.low_proj(low_BLC)    # [B,HW,hl]
#             f_high = self.high_proj(high_BLC)  # [B,HW,hl]
#             return f_low, f_high

#         raise ValueError(f"Expected image tensor [B,C,H,W], got {feats.shape}")
import torch
import torch.nn as nn
import math

class FFTHighLowAligner(nn.Module):
    def __init__(self, channels, hl_channels=64, cutoff_ratio=0.2, **kwargs):
        super().__init__()
        self.cutoff_ratio = cutoff_ratio
        self.low_proj = nn.Linear(channels, hl_channels)
        self.high_proj = nn.Linear(channels, hl_channels)

    @staticmethod
    def _get_hw(L):
        H = int(math.sqrt(L))
        while L % H != 0:
            H -= 1
        return H, L // H

    def decompose_fft_patch(self, patch_feats_LBC):
        # patch_feats_LBC: [L_patch, B, C]
        L, B, C = patch_feats_LBC.shape
        H, W = self._get_hw(L)

        x = patch_feats_LBC.permute(1, 2, 0).reshape(B, C, H, W)  # [B,C,H,W]
        fft = torch.fft.fft2(x, norm='ortho')
        fft = torch.fft.fftshift(fft, dim=(-2, -1))

        cutoff = int(min(H, W) * self.cutoff_ratio // 2)
        cx, cy = H // 2, W // 2
        mask = torch.zeros_like(fft)
        hs, he = max(0, cx-cutoff), min(H, cx+cutoff)
        ws, we = max(0, cy-cutoff), min(W, cy+cutoff)
        mask[:, :, hs:he, ws:we] = 1

        low  = torch.fft.ifft2(torch.fft.ifftshift(fft * mask, dim=(-2, -1)), norm='ortho').real
        high = torch.fft.ifft2(torch.fft.ifftshift(fft * (1 - mask), dim=(-2, -1)), norm='ortho').real

        # [B, L_patch, C]
        low  = low.flatten(2).permute(0, 2, 1).contiguous()
        high = high.flatten(2).permute(0, 2, 1).contiguous()
        return low, high

    def forward(self, feats, has_cls=True, batch_first=True):
        """
        feats:
          - token: [B, L, C] or [L, B, C]
        return:
          f_low/f_high: [B, L_patch, hl_channels]
        """
        # 统一到 [B,L,C]
        if feats.dim() != 3:
            raise ValueError(f"Expected token tensor [B,L,C] or [L,B,C], got {feats.shape}")

        if not batch_first:
            feats = feats.permute(1, 0, 2).contiguous()  # [B,L,C]

        if has_cls:
            patch = feats[:, 1:, :]   # [B,Lp,C]
        else:
            patch = feats

        B, Lp, C = patch.shape
        patch_LBC = patch.permute(1, 0, 2).contiguous()  # [Lp,B,C]

        low_BLC, high_BLC = self.decompose_fft_patch(patch_LBC)  # [B,Lp,C]

        f_low  = self.low_proj(low_BLC)    # [B,Lp,hl]
        f_high = self.high_proj(high_BLC)  # [B,Lp,hl]
        return f_low, f_high
