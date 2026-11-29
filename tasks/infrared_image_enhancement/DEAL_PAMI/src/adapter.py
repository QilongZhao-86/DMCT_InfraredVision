import torch
import torch.nn as nn
import torch.nn.functional as F

# --- adapter 定义 ---
class MonaOp(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.conv1 = nn.Conv2d(in_features, in_features, kernel_size=3, padding=1, groups=in_features)
        self.conv2 = nn.Conv2d(in_features, in_features, kernel_size=5, padding=2, groups=in_features)
        self.conv3 = nn.Conv2d(in_features, in_features, kernel_size=7, padding=3, groups=in_features)
        self.projector = nn.Conv2d(in_features, in_features, kernel_size=1)

    def forward(self, x):
        identity = x
        x = (self.conv1(x) + self.conv2(x) + self.conv3(x)) / 3.0 + identity
        x = self.projector(x)
        return x + identity


class Mona(nn.Module):
    def __init__(self, in_dim, mid_dim, adapter_conv=None, factor=4):
        super().__init__()
        self.project1 = nn.Linear(in_dim, mid_dim)
        self.nonlinear = F.gelu
        self.project2 = nn.Linear(mid_dim, in_dim)
        self.dropout = nn.Dropout(p=0.1)
        self.adapter_conv = adapter_conv
        self.norm = nn.LayerNorm(in_dim)
        self.gamma = nn.Parameter(torch.ones(in_dim) * 1e-6)
        self.gammax = nn.Parameter(torch.ones(in_dim))

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        x = x.permute(0, 2, 3, 1).reshape(B, N, C)
        identity = x

        x = self.norm(x) * self.gamma + x * self.gammax
        project1 = self.project1(x)
        project1 = project1.reshape(B, H, W, -1).permute(0, 3, 1, 2)

        if self.adapter_conv is not None:
            project1 = self.adapter_conv(project1)

        project1 = project1.permute(0, 2, 3, 1).reshape(B, N, -1)
        project1 = self.nonlinear(project1)
        project1 = self.dropout(project1)
        project2 = self.project2(project1)

        out = identity + project2
        out = out.reshape(B, H, W, C).permute(0, 3, 1, 2)
        return out




class Adapter(nn.Module):
    """
    多物理 adapter + α softmax 融合，
    使用全局 BetaController 管理层间 β softmax。
    当 β_l 很小时跳过本层 adapter。
    """
    def __init__(
        self,
        blk,
        # beta_ctrl,
        layer_idx: int,
        dim = 3,
        alpha_init=None,
        learnable_alpha=True,
        # beta_threshold=0.05,
        k_ratio=0.03,
    ):
        super().__init__()
        self.block = blk
        self.layer_idx = layer_idx
        # self.beta_ctrl = beta_ctrl
        # self.beta_threshold = beta_threshold
        # dim = blk.attn.qkv.in_features

        # 5 种物理 adapter
        mid_dim = [8, 16, 32, 64, 128]
        self.adapters = nn.ModuleList([
            Mona(in_dim=dim, mid_dim=mid_dim[0], adapter_conv=MonaOp(mid_dim[0])),
            Mona(in_dim=dim, mid_dim=mid_dim[1], adapter_conv=MonaOp(mid_dim[1])),
            Mona(in_dim=dim, mid_dim=mid_dim[2], adapter_conv=MonaOp(mid_dim[2])),
            Mona(in_dim=dim, mid_dim=mid_dim[3], adapter_conv=MonaOp(mid_dim[3])),
            Mona(in_dim=dim, mid_dim=mid_dim[4], adapter_conv=MonaOp(mid_dim[4])),
        ])
        n = len(self.adapters)
        
        # self.use_adapter_alpha = [True] * n
        # self.use_adapter_beta = True

        if alpha_init is None:
            alpha_init = [1.0 / n] * n
        self.alpha_weight = nn.Parameter(
            torch.tensor(alpha_init, dtype=torch.float32),
            requires_grad=learnable_alpha
        )

        # # ✅ 调用初始化函数
        self.reset_parameters()

    def freeze_all_adapters(self):
        """冻结当前层的所有 adapter"""
        self.use_adapter_beta = False
        for ad in self.adapters:
            for p in ad.parameters():
                p.requires_grad = False

    def reset_parameters(self):
        """初始化模块内部参数"""
        # 初始化 α 参数（略微扰动避免对称）
        nn.init.normal_(self.alpha_weight, mean=1/len(self.adapters), std=0.02)

        # 遍历每个子 adapter
        for ad in self.adapters:
            for m in ad.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

    def count_trainable_parameters(self):
        """
        返回该层可训练 adapter 参数量
        """
        if not hasattr(self, "adapters"):
            return 0
        return sum(
            p.numel()
            for ad in self.adapters
            for p in ad.parameters()
            if p.requires_grad
        )

    def apply_alpha_mask(self):
        """
        根据 alpha softmax 激活结果，
        自动冻结未选中的 adapter。
        """
        with torch.no_grad():
            w = F.softmax(self.alpha_weight, dim=0)
            max_idx = torch.argmax(w).item()
        # 更新 use_adapter_alpha
        for i, ad in enumerate(self.adapters):
            if i == max_idx:
                self.use_adapter_alpha[i] = True
                for p in ad.parameters():
                    p.requires_grad = True
            else:
                self.use_adapter_alpha[i] = False
                for p in ad.parameters():
                    p.requires_grad = False
        # α 参数本身也冻结
        self.alpha_weight.requires_grad = False
        return self.use_adapter_alpha



    def forward(self, x):
        """
        根据 use_adapter_alpha / use_adapter_beta 动态控制 adapter 的启用
        当 use_adapter_beta=False 时跳过该层 adapter
        """

        alpha_weights = F.softmax(self.alpha_weight, dim=0)
        y_phys = 0.0
        for w, ad in zip(alpha_weights, self.adapters):
            y_phys = y_phys + w * ad(x )

        # ----------  融合输出 ----------
        x_mix = x + y_phys
        return self.block(x_mix)
    


        # beta_val = self.beta_ctrl.get_beta(self.layer_idx)

        # # ----------  整层是否启用 ----------
        # if not self.use_adapter_beta:
        #     # 跳过该层 adapter
        #     return self.block(x)

        # # ----------  子 adapter 是否启用 ----------
        # alpha_weights = F.softmax(self.alpha_weight, dim=0)
        # y_phys = 0.0
        # for w, ad, use_flag in zip(alpha_weights, self.adapters, self.use_adapter_alpha):
        #     if not use_flag:
        #         continue  # 该 adapter 被禁用
        #     y_phys = y_phys + w * ad(x, i_obs=i_obs, )

        # # ----------  融合输出 ----------
        # x_mix = x + beta_val * y_phys
        # return self.block(x_mix)