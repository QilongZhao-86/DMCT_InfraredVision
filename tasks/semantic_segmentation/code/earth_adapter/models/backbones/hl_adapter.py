import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class EfficientCrossAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads=8, sr_ratio=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.sr_ratio = sr_ratio
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        if sr_ratio > 1:
            self.sr = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=sr_ratio, stride=sr_ratio),
                nn.GroupNorm(1, hidden_dim),
                nn.GELU()
            )
        else:
            self.sr = nn.Identity()

    def forward(self, query_feat, key_feat, value_feat):
        B, N, C = query_feat.shape
        H = W = int(N**0.5)

        q = self.q_proj(query_feat).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        k_img = key_feat.transpose(1, 2).reshape(B, C, H, W)
        v_img = value_feat.transpose(1, 2).reshape(B, C, H, W)

        if self.sr_ratio > 1:
            k_img = self.sr(k_img)
            v_img = self.sr(v_img)
        
        k = self.k_proj(k_img.flatten(2).transpose(1, 2)).reshape(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(v_img.flatten(2).transpose(1, 2)).reshape(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=True):
            x = F.scaled_dot_product_attention(q, k, v, scale=self.scale)

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.out_proj(x)
        
        return x, None
    
    
    
# class hl_adapter(nn.Module):
#     def __init__(self, in_channels, hl_channels=32, hidden_dim=None, num_heads_t=4, num_heads_s=4):
#         super().__init__()
#         self.in_channels = in_channels
#         self.hidden_dim = hidden_dim
#         self.out_norm = nn.LayerNorm(in_channels) 
        
#         self.wd = nn.Conv2d(in_channels, hidden_dim, 1)
#         self.proj_high = nn.Conv2d(hl_channels, hidden_dim, 1)
#         self.proj_low = nn.Conv2d(hl_channels, hidden_dim, 1)

#         self.temporal_attn = nn.MultiheadAttention(hidden_dim, num_heads_t, batch_first=True)
#         self.spatial_attn = nn.MultiheadAttention(hidden_dim, num_heads_s, batch_first=True)
#         # self.spatial_attn = EfficientCrossAttention(hidden_dim,num_heads=num_heads_s)
#         fused_channels = hidden_dim * 3
#         self.conv3 = nn.Conv2d(fused_channels, hidden_dim, 3, padding=1)
#         self.conv5 = nn.Conv2d(fused_channels, hidden_dim, 5, padding=2)
#         self.conv7 = nn.Conv2d(fused_channels, hidden_dim, 7, padding=3)
#         self.act = nn.GELU()
#         self.wp = nn.Conv2d(hidden_dim, in_channels, 1)
#         self.fuse_dh = nn.Sequential(
#             nn.Conv2d(2 * hidden_dim, hidden_dim, kernel_size=3, bias=True),
#             nn.GELU(),
#             nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, bias=True)
#         )
#         self.spatial_fuse = nn.Sequential(
#             nn.Conv2d(2 * hidden_dim, hidden_dim, 1),
#             nn.GELU(),
#             nn.Conv2d(hidden_dim, hidden_dim, 1)
#         )
#         # self.gate_offset = nn.Parameter(torch.tensor([-0.05])) #relu门控
#         # nn.init.constant_(self.wp.weight, 0)
#         # nn.init.constant_(self.wp.bias, 0.01)
        
#     def forward(self, feats, f_low, f_high, batch_first=True, has_cls_token=True):
#         if not batch_first:
#             feats = feats.permute(1, 0, 2)
        
#         B, L, C = feats.shape 
#         cls_token, spatial_feats = torch.tensor_split(feats, [1], dim=1) 
        
#         L_patch = spatial_feats.shape[1]
#         H = int(math.sqrt(L_patch))
#         while L_patch % H != 0:
#             H -= 1
#         W = L_patch // H

#         f = spatial_feats.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous() 

#         f_d = self.wd(f)
#         fh = self.proj_high(f_high)
#         fl = self.proj_low(f_low)
        
#         fd_seq = f_d.view(B, self.hidden_dim, -1).permute(0, 2, 1)
#         fh_seq = fh.view(B, self.hidden_dim, -1).permute(0, 2, 1)

#         pair_t = torch.stack([fd_seq, fh_seq], dim=2).view(B * L_patch, 2, self.hidden_dim)
        
#         out_t, _ = self.temporal_attn(pair_t, pair_t, pair_t)
        
#         out_t = out_t.mean(dim=1).view(B, L_patch, self.hidden_dim).permute(0, 2, 1).view(B, self.hidden_dim, H, W)
        
#         fd_sp = f_d.view(B, self.hidden_dim, -1).permute(0, 2, 1)
#         fl_sp = fl.view(B, self.hidden_dim, -1).permute(0, 2, 1)
#         out_s, _ = self.spatial_attn(fd_sp, fl_sp, fl_sp)

#         f_l_prime = out_s.permute(0, 2, 1).view(B, self.hidden_dim, H, W)

#         fused = torch.cat([f_d, out_t, f_l_prime], dim=1)
#         o3 = self.conv3(fused)
#         o5 = self.conv5(fused)
#         o7 = self.conv7(fused)
#         f_agg = self.act((o3 + o5 + o7 + f_d) / 4.0)
        
#         delta_f = self.wp(f_agg) 

#         delta_out = delta_f.flatten(2).permute(0, 2, 1).contiguous()
        
#         delta_out = self.out_norm(delta_out)
        
#         cls_delta = torch.zeros_like(cls_token)
#         out_delta = torch.cat([cls_delta, delta_out], dim=1)
        
#         if not batch_first:
#             out_delta = out_delta.permute(1, 0, 2)
            
#         return feats + out_delta
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import math

# class hl_adapter(nn.Module):
#     def __init__(self, in_channels, hl_channels=32, hidden_dim=None, num_heads_t=4, num_heads_s=4):
#         super().__init__()
#         self.in_channels = in_channels
#         self.hidden_dim = hidden_dim
#         self.out_norm = nn.LayerNorm(in_channels) 
        
#         self.wd = nn.Conv2d(in_channels, hidden_dim, 1)
#         self.proj_high = nn.Conv2d(hl_channels, hidden_dim, 1)
#         self.proj_low = nn.Conv2d(hl_channels, hidden_dim, 1)

#         self.temporal_attn = nn.MultiheadAttention(hidden_dim, num_heads_t, batch_first=True)
#         self.spatial_attn = nn.MultiheadAttention(hidden_dim, num_heads_s, batch_first=True)
#         # self.spatial_attn = EfficientCrossAttention(hidden_dim,num_heads=num_heads_s)
#         fused_channels = hidden_dim * 3
#         self.conv3 = nn.Conv2d(fused_channels, hidden_dim, 3, padding=1)
#         self.conv5 = nn.Conv2d(fused_channels, hidden_dim, 5, padding=2)
#         self.conv7 = nn.Conv2d(fused_channels, hidden_dim, 7, padding=3)
#         self.act = nn.GELU()
#         self.wp = nn.Conv2d(hidden_dim, in_channels, 1)
#         self.fuse_dh = nn.Sequential(
#             nn.Conv2d(2 * hidden_dim, hidden_dim, kernel_size=3, bias=True),
#             nn.GELU(),
#             nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, bias=True)
#         )
#         self.spatial_fuse = nn.Sequential(
#             nn.Conv2d(2 * hidden_dim, hidden_dim, 1),
#             nn.GELU(),
#             nn.Conv2d(hidden_dim, hidden_dim, 1)
#         )

#     def _get_spatial_size(self, L):
#         H = int(math.sqrt(L))
#         while L % H != 0:
#             H -= 1
#         return H, L // H

#     def _adapt_spatial(self, x, target_H, target_W):
#         """
#         将辅助特征 (f_low/f_high) 自动对齐到目标空间维度
#         支持 [B, C, H, W] 或 [B, L, C] 输入
#         """
#         if x.dim() == 3:  
#             B, L, C = x.shape
#             curr_H, curr_W = self._get_spatial_size(L)
#             x = x.permute(0, 2, 1).reshape(B, C, curr_H, curr_W)
        
#         if x.shape[2:] != (target_H, target_W):
#             x = F.interpolate(x, size=(target_H, target_W), mode='bilinear', align_corners=False)
#         return x

#     def forward(self, feats, f_low, f_high, batch_first=True, has_cls_token=True):
#         if not batch_first:
#             feats = feats.permute(1, 0, 2)
        
#         B, L, C = feats.shape 
#         cls_token, spatial_feats = torch.tensor_split(feats, [1], dim=1) 
        
#         H, W = self._get_spatial_size(spatial_feats.shape[1])
#         L_patch = H * W

#         f = spatial_feats.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
#         f_low = self._adapt_spatial(f_low, H, W)
#         f_high = self._adapt_spatial(f_high, H, W)

#         f_d = self.wd(f)
#         fh = self.proj_high(f_high)
#         fl = self.proj_low(f_low)
        

#         fd_seq = f_d.flatten(2).permute(0, 2, 1)
#         fh_seq = fh.flatten(2).permute(0, 2, 1)
#         fl_seq = fl.flatten(2).permute(0, 2, 1)

#         pair_t = torch.stack([fd_seq, fh_seq], dim=2).view(B * L_patch, 2, self.hidden_dim)
#         out_t, _ = self.temporal_attn(pair_t, pair_t, pair_t)
#         out_t = out_t.mean(dim=1).view(B, L_patch, self.hidden_dim).permute(0, 2, 1).view(B, self.hidden_dim, H, W)
        
#         out_s, _ = self.spatial_attn(fd_seq, fl_seq, fl_seq)
#         f_l_prime = out_s.permute(0, 2, 1).view(B, self.hidden_dim, H, W)

#         fused = torch.cat([f_d, out_t, f_l_prime], dim=1)
#         f_agg = (self.conv3(fused) + self.conv5(fused) + self.conv7(fused) + f_d) / 4.0
#         delta_f = self.wp(self.act(f_agg)) 

#         delta_out = delta_f.flatten(2).permute(0, 2, 1).contiguous()
#         delta_out = self.out_norm(delta_out)
        
#         out_delta = torch.cat([torch.zeros_like(cls_token), delta_out], dim=1)
        
#         if not batch_first:
#             out_delta = out_delta.permute(1, 0, 2)
            
#         return feats + out_delta
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class hl_adapter(nn.Module):
    """
    极简版：patch token -> reshape到[B,C,H,W] -> 1层Conv -> 再投影回in_channels -> 残差相加
    - 去掉 f_low/f_high、attention、多尺度卷积等
    - 保留 batch_first / has_cls_token 参数，兼容原接口
    """
    def __init__(self, in_channels, hidden_dim=64, scale_init=0.01,**kwarg):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim

        # patch -> hidden
        self.down = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=True)
        # 一层卷积（你要的“过一层卷积”）
        self.conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=True)
        self.act = nn.GELU()
        # hidden -> patch
        self.up = nn.Conv2d(hidden_dim, in_channels, kernel_size=1, bias=True)

        self.out_norm = nn.LayerNorm(in_channels)
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))

    def _get_spatial_size(self, L):
        H = int(math.sqrt(L))
        while L % H != 0:
            H -= 1
        return H, L // H

    def forward(self, feats, f_low=None, f_high=None, batch_first=True, has_cls_token=True):
        # feats: [B, L, C] if batch_first else [L, B, C]
        if not batch_first:
            feats = feats.permute(1, 0, 2).contiguous()

        B, L, C = feats.shape
        if has_cls_token:
            cls_token = feats[:, :1, :]
            patch = feats[:, 1:, :]
        else:
            cls_token = None
            patch = feats

        B, Lp, _ = patch.shape
        H, W = self._get_spatial_size(Lp)

        x = patch.transpose(1, 2).reshape(B, C, H, W).contiguous()  # [B,C,H,W]

        delta = self.down(x)
        delta = self.act(self.conv(delta))     # “过一层卷积”
        delta = self.up(delta)                 # [B,C,H,W]

        delta_tok = delta.flatten(2).transpose(1, 2).contiguous()  # [B,Lp,C]
        delta_tok = self.out_norm(delta_tok)

        out_patch = patch + self.scale * delta_tok

        if has_cls_token:
            out = torch.cat([cls_token, out_patch], dim=1)
        else:
            out = out_patch

        if not batch_first:
            out = out.permute(1, 0, 2).contiguous()
        return out

class hl_adapter_token(nn.Module):
    def __init__(self, in_channels, hl_channels=64, hidden_dim=64, num_heads_t=4, num_heads_s=4, scale_init=0.1):
        super().__init__()
        self.in_channels = in_channels
        self.hl_channels = hl_channels
        self.hidden_dim = hidden_dim

        self.wd = nn.Linear(in_channels, hidden_dim)
        self.proj_high = nn.Linear(hl_channels, hidden_dim)
        self.proj_low  = nn.Linear(hl_channels, hidden_dim)

        self.temporal_attn = nn.MultiheadAttention(hidden_dim, num_heads_t, batch_first=True)
        self.spatial_attn  = nn.MultiheadAttention(hidden_dim, num_heads_s, batch_first=True)

        fused_dim = hidden_dim * 3
        self.fuse = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_channels),
        )

        self.out_norm = nn.LayerNorm(in_channels)
        self.scale = nn.Parameter(torch.tensor(scale_init))

    def _get_spatial_size(self, L):
        H = int(math.sqrt(L))
        while L % H != 0:
            H -= 1
        return H, L // H

    def _to_token(self, x, L_patch, target_H=None, target_W=None):
        """
        把 low/high 统一转换成 [B, L_patch, C_hl]
        支持：
          - [B, L, C]
          - [B, C, H, W]
        """
        if x.dim() == 3:
            B, L, C = x.shape
            if L != L_patch:
                H, W = self._get_spatial_size(L)
                x = x.permute(0, 2, 1).reshape(B, C, H, W)
                if target_H is None or target_W is None:
                    target_H, target_W = self._get_spatial_size(L_patch)
                x = F.interpolate(x, size=(target_H, target_W), mode="bilinear", align_corners=False)
                x = x.flatten(2).transpose(1, 2).contiguous()
            return x

        if x.dim() == 4:
            B, C, H, W = x.shape
            if target_H is None or target_W is None:
                target_H, target_W = self._get_spatial_size(L_patch)
            if (H, W) != (target_H, target_W):
                x = F.interpolate(x, size=(target_H, target_W), mode="bilinear", align_corners=False)
            x = x.flatten(2).transpose(1, 2).contiguous()  # [B, L_patch, C]
            return x

        raise ValueError(f"Unsupported aux dim: {x.dim()}")

    def forward(self, feats, f_low, f_high, batch_first=True, has_cls_token=True):
        if not batch_first:
            feats = feats.permute(1, 0, 2).contiguous()

        B, L, C = feats.shape
        if has_cls_token:
            cls_token = feats[:, :1, :]         
            patch = feats[:, 1:, :]              
        else:
            cls_token = None
            patch = feats

        B, Lp, _ = patch.shape
        H, W = self._get_spatial_size(Lp)

       
        low_tok  = self._to_token(f_low,  Lp, H, W)
        high_tok = self._to_token(f_high, Lp, H, W)

        fd = self.wd(patch)              # [B,Lp,Hd]
        fl = self.proj_low(low_tok)      # [B,Lp,Hd]
        fh = self.proj_high(high_tok)    # [B,Lp,Hd]

        pair = torch.stack([fd, fh], dim=2).view(B * Lp, 2, self.hidden_dim)
        out_t, _ = self.temporal_attn(pair, pair, pair)
        out_t = out_t.mean(dim=1).view(B, Lp, self.hidden_dim)  # [B,Lp,Hd]

        # --- 2) spatial cross-attn：Q=fd, K/V=fl ---
        out_s, _ = self.spatial_attn(fd, fl, fl)                # [B,Lp,Hd]
        f_l_prime = out_s

        # --- 3) 三路融合 -> delta ---
        fused = torch.cat([fd, out_t, f_l_prime], dim=-1)       # [B,Lp,3Hd]
        delta = self.fuse(fused)                                # [B,Lp,C]
        delta = self.out_norm(delta)

        if has_cls_token:
            out = torch.cat([cls_token, patch + self.scale * delta], dim=1)
        else:
            out = patch + self.scale * delta

        if not batch_first:
            out = out.permute(1, 0, 2).contiguous()
        return out

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class hl_adapter_token_router(nn.Module):
    """
    Earth-like 3-expert router adapter (token-wise).
    - No cross-attn required (avoids semantic alignment failure).
    - Token-wise softmax router chooses among: semantic / low / high experts.
    """
    def __init__(
        self,
        in_channels,
        hl_channels=64,
        hidden_dim=64,
        scale_init=0.01,
        router_temp=1.0,
        expert_dropout=0.0,
        use_ln_on_hidden=True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hl_channels = hl_channels
        self.hidden_dim = hidden_dim
        self.router_temp = router_temp

        # projections into hidden space
        self.wd = nn.Linear(in_channels, hidden_dim)
        self.proj_low = nn.Linear(hl_channels, hidden_dim)
        self.proj_high = nn.Linear(hl_channels, hidden_dim)

        # (optional but often helps) normalize hidden tokens to align statistics
        self.hid_norm_fd = nn.LayerNorm(hidden_dim) if use_ln_on_hidden else nn.Identity()
        self.hid_norm_fl = nn.LayerNorm(hidden_dim) if use_ln_on_hidden else nn.Identity()
        self.hid_norm_fh = nn.LayerNorm(hidden_dim) if use_ln_on_hidden else nn.Identity()

        # 3 experts output hidden_dim
        def make_expert():
            return nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(expert_dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
        self.exp_sem = make_expert()  # E0(fd)
        self.exp_low = make_expert()  # E1(fl)
        self.exp_high = make_expert() # E2(fh)

        # router produces 3 weights per token
        self.router = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

        # map hidden delta back to in_channels
        self.to_in = nn.Linear(hidden_dim, in_channels)
        self.out_norm = nn.LayerNorm(in_channels)

        # residual scale (small init!)
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))

    def _get_spatial_size(self, L):
        H = int(math.sqrt(L))
        while L % H != 0:
            H -= 1
        return H, L // H

    def _to_token(self, x, L_patch, target_H=None, target_W=None):
        """
        Convert aux features to [B, L_patch, C_hl].
        Supports:
          - [B, L, C]
          - [B, C, H, W]
        """
        if x.dim() == 3:
            B, L, C = x.shape
            if L != L_patch:
                H, W = self._get_spatial_size(L)
                x = x.permute(0, 2, 1).reshape(B, C, H, W)
                if target_H is None or target_W is None:
                    target_H, target_W = self._get_spatial_size(L_patch)
                x = F.interpolate(x, size=(target_H, target_W), mode="bilinear", align_corners=False)
                x = x.flatten(2).transpose(1, 2).contiguous()
            return x

        if x.dim() == 4:
            B, C, H, W = x.shape
            if target_H is None or target_W is None:
                target_H, target_W = self._get_spatial_size(L_patch)
            if (H, W) != (target_H, target_W):
                x = F.interpolate(x, size=(target_H, target_W), mode="bilinear", align_corners=False)
            x = x.flatten(2).transpose(1, 2).contiguous()
            return x

        raise ValueError(f"Unsupported aux dim: {x.dim()}")

    def forward(self, feats, f_low, f_high, batch_first=True, has_cls_token=True):
        if not batch_first:
            feats = feats.permute(1, 0, 2).contiguous()

        B, L, C = feats.shape
        if has_cls_token:
            cls_token = feats[:, :1, :]
            patch = feats[:, 1:, :]
        else:
            cls_token = None
            patch = feats

        B, Lp, _ = patch.shape
        H, W = self._get_spatial_size(Lp)

        # aux -> tokens
        low_tok = self._to_token(f_low, Lp, H, W)    # [B,Lp,hlC]
        high_tok = self._to_token(f_high, Lp, H, W)  # [B,Lp,hlC]

        # project to hidden
        fd = self.hid_norm_fd(self.wd(patch))            # [B,Lp,Hd]
        fl = self.hid_norm_fl(self.proj_low(low_tok))    # [B,Lp,Hd]
        fh = self.hid_norm_fh(self.proj_high(high_tok))  # [B,Lp,Hd]

        # experts
        d0 = self.exp_sem(fd)
        d1 = self.exp_low(fl)
        d2 = self.exp_high(fh)

        # router weights from fd (semantic context)
        logits = self.router(fd) / max(self.router_temp, 1e-6)  # [B,Lp,3]
        w = torch.softmax(logits, dim=-1)

        # mixture in hidden space
        delta_h = w[..., 0:1] * d0 + w[..., 1:2] * d1 + w[..., 2:3] * d2  # [B,Lp,Hd]

        # to in_channels + norm
        delta = self.to_in(delta_h)                # [B,Lp,C]
        delta = self.out_norm(delta)

        out_patch = patch + self.scale * delta

        if has_cls_token:
            out = torch.cat([cls_token, out_patch], dim=1)
        else:
            out = out_patch

        if not batch_first:
            out = out.permute(1, 0, 2).contiguous()
        return out
