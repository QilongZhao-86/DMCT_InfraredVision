from mmseg.models.builder import BACKBONES, MODELS
from .dino_v2 import DinoVisionTransformer
from .utils import set_requires_grad, set_train
from .hl_adapter import hl_adapter,hl_adapter_token,hl_adapter_token_router
from .hl import HighLowPyramid ##卷积型高低频分解器
from .hl_fft import FFTHighLowAligner ##傅里叶变换高低频分解器
from .hl_new import hl_fft_token_adapter,TokenHighLowAligner
import torch
moe_adapter = {
    "hl_adapter": hl_adapter,
    "hl_adapter_token":hl_adapter_token,
    "hl_adapter_token_router":hl_adapter_token_router,
    "hl_fft_token_adapter":hl_fft_token_adapter
}
@BACKBONES.register_module()
class HL_Adapter_DinoVisionTransformer(DinoVisionTransformer):
    def __init__(
        self,
        moe_adapter_type = None,
        adapter_config = {},
        hl_config={},
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.refine_feat = moe_adapter[moe_adapter_type](**adapter_config)
        # self.hl=HighLowPyramid(**hl_config)
        self.hl=TokenHighLowAligner(**hl_config)
    def forward_features(self, x, masks=None):
        B, _, h, w = x.shape
        H, W = h // self.patch_size, w // self.patch_size
        
        # # 打印高低频模块的输出范围
        # print(f"--- HL Output --- low: {x_low.abs().mean():.4f}, high: {x_high.abs().mean():.4f}")

        x = self.prepare_tokens_with_masks(x, masks)
        x_low, x_high = self.hl(x)
        outs = []
        for idx, blk in enumerate(self.blocks):
            x = blk(x)
            
            # # 2. 检查 Block 后的数值
            # print(f"Block {idx} out: mean={x.mean():.4f}, std={x.std():.4f}")

            # 3. 检查 Adapter 输入输出
            x_new = self.refine_feat.forward(
                x,
                x_low,
                x_high,
                batch_first=True,
                has_cls_token=True,
            )
            # print(f"Adapter {idx} out: mean={x_new.mean():.4f}, std={x_new.std():.4f}")
            
            # # --- 核心调试打印开始 ---
            # if torch.isnan(x_new).any():
            #     print(f"!!! [NAN DETECTED] Block {idx} Adapter output has NaN !!!")
            #     print(f"-> Before Adapter x: mean={x.abs().mean():.4f}, max={x.max():.4f}")
            #     print(f"-> Adapter increment: {(x_new - x).abs().mean():.4e}") # 检查 Adapter 产生的增量大小
            
            x = x_new
            # ---------------------

            if idx in self.out_indices:
                outs.append(
                    x[:, 1:, :].permute(0, 2, 1).reshape(B, -1, H, W).contiguous()
                )
        return outs
    # def forward_features(self, x, masks=None):
    #     B, _, h, w = x.shape
    #     H, W = h // self.patch_size, w // self.patch_size
    #     print("下面是图片的尺寸")
    #     print(x.shape)
    #     x_low, x_high = self.hl(x)
    #     print("x_low,x_high:",x_low.shape,x_high.shape)
    #     x = self.prepare_tokens_with_masks(x, masks)
    #     print("下面是经过prepare_tokens_with_mask")
    #     print(x.shape)
    #     outs = []
    #     for idx, blk in enumerate(self.blocks):
    #         x = blk(x)
            
    #         print("idx:",idx,"x.shape:",x.shape)
    #         x = self.refine_feat.forward(#
    #             x,#4,1025,1024
    #             x_low,
    #             x_high,
    #             batch_first=True,
    #             has_cls_token=True,
    #         )
    #         if idx in self.out_indices:
    #             outs.append(
    #                 x[:, 1:, :].permute(0, 2, 1).reshape(B, -1, H, W).contiguous()
    #             )
    #     return outs
    # def train(self, mode: bool = True):
    #     if not mode:
    #         return super().train(mode)#评估模式
    #     set_requires_grad(self, ["refine_feat"])
    #     set_train(self, ["refine_feat"])
    # def state_dict(self, destination, prefix, keep_vars):
    #     state = super().state_dict(destination, prefix, keep_vars)
    #     keys = [k for k in state.keys() if "refine_feat" not in k]
    #     # keys.extend[[k for k in state.keys() if "a_ema_model" in k]]
    #     for key in keys:
    #         state.pop(key)
    #         if key in destination:
    #             destination.pop(key)
    #     return state