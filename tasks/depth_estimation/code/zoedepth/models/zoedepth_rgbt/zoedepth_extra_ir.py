# import itertools
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from zoedepth.models.depth_model import DepthModel
# from zoedepth.models.base_models.depth_anything_extra import DepthAnythingCore_ExtraIR
# from zoedepth.models.layers.attractor import AttractorLayer, AttractorLayerUnnormed
# from zoedepth.models.layers.dist_layers import ConditionalLogBinomial
# from zoedepth.models.layers.localbins_layers import (
#     Projector,
#     SeedBinRegressor,
#     SeedBinRegressorUnnormed
# )
# from zoedepth.models.model_io import load_state_from_resource,load_wts,load_state_dict
# from .hl_adapter import *

# def load_from_dual_extra_branch(single_model, dual_state_dict):
#     single_sd = single_model.state_dict()

#     mapping = {
#         "core.core.pretrained_extra.": "core.core.pretrained_extra.",
#         "core.core.depth_head_extra.": "core.core.depth_head_extra.",
#         "conv2_extra.": "conv2.",
#         "seed_bin_regressor_extra.": "seed_bin_regressor.",
#         "seed_projector_extra.": "seed_projector.",
#         "projectors_extra.": "projectors.",
#         "attractors_extra.": "attractors.",
#         "conditional_log_binomial_extra.": "conditional_log_binomial.",
#     }

#     loaded = []
#     for k_dual, v in dual_state_dict.items():
#         for src_prefix, dst_prefix in mapping.items():
#             if k_dual.startswith(src_prefix):
#                 k_new = dst_prefix + k_dual[len(src_prefix):]
#                 if k_new in single_sd and single_sd[k_new].shape == v.shape:
#                     single_sd[k_new] = v
#                     loaded.append(k_new)

#     single_model.load_state_dict(single_sd, strict=False)
#     print(f"Loaded {len(loaded)} params from dual extra branch.")
#     return single_model

# class ZoeDepthExtraIR(DepthModel):
#     def __init__(
#         self,
#         core,
#         n_bins=64,
#         bin_centers_type="softplus",
#         bin_embedding_dim=128,
#         min_depth=1e-3,
#         max_depth=10,
#         n_attractors=[32, 16, 8, 2],
#         attractor_alpha=300,
#         attractor_gamma=2,
#         attractor_kind='sum',
#         attractor_type='exp',
#         min_temp=5,
#         max_temp=50,
#         train_midas=True,
#         midas_lr_factor=10,
#         encoder_lr_factor=10,
#         pos_enc_lr_factor=10,
#         inverse_midas=False,
        
#         use_adapter=True,
#         input_channels=3,
#         hl_channels=32,
#         adapter_hidden_dim=None,
#         adapter_cutoff_ratio=0.25,
#         adapter_use_attention=True,
#         hl_radiux=(2, 4, 6),
#         hl_eps_list=(1e-4, 1e-3),
#         hl_sizes=((128, 128), (32, 32), (16, 16), (8, 8)),
        
#         **kwargs
#     ):
#         super().__init__()

#         self.core = core
#         self.max_depth = max_depth
#         self.min_depth = min_depth
#         self.min_temp = min_temp
#         self.bin_centers_type = bin_centers_type

#         self.midas_lr_factor = midas_lr_factor
#         self.encoder_lr_factor = encoder_lr_factor
#         self.pos_enc_lr_factor = pos_enc_lr_factor
#         self.train_midas = train_midas
#         self.inverse_midas = inverse_midas

#         if self.encoder_lr_factor <= 0:
#             self.core.freeze_encoder(
#                 freeze_rel_pos=self.pos_enc_lr_factor <= 0
#             )
            
#         N_MIDAS_OUT = 32
#         btlnck_features = self.core.output_channels[0]
#         num_out_features = self.core.output_channels[1:]
#         ## adapter 调制
#         self.use_adapter = use_adapter
#         self.input_channels = input_channels
#         self.hl_channels = hl_channels
#         if self.use_adapter:
#             self.hl_pyramid = HighLowPyramid(
#                 channels=input_channels,
#                 out_channels=hl_channels,
#                 radiux=hl_radiux,
#                 eps_list=hl_eps_list,
#                 sizes=hl_sizes,
#                 use_attention=adapter_use_attention,
#             )
#             self.btlnck_adapter = MultiScaleAdapter(
#                 in_channels=btlnck_features,
#                 hl_channels=hl_channels,
#                 hidden_dim=adapter_hidden_dim,
#                 cutoff_ratio=adapter_cutoff_ratio,
#             )
            
    
        

#         self.conv2 = nn.Conv2d(btlnck_features, btlnck_features, kernel_size=1, stride=1, padding=0)

#         if bin_centers_type == "normed":
#             SeedBinRegressorLayer = SeedBinRegressor
#             Attractor = AttractorLayer
#         elif bin_centers_type == "softplus":
#             SeedBinRegressorLayer = SeedBinRegressorUnnormed
#             Attractor = AttractorLayerUnnormed
#         elif bin_centers_type == "hybrid1":
#             SeedBinRegressorLayer = SeedBinRegressor
#             Attractor = AttractorLayerUnnormed
#         elif bin_centers_type == "hybrid2":
#             SeedBinRegressorLayer = SeedBinRegressorUnnormed
#             Attractor = AttractorLayer
#         else:
#             raise ValueError("unsupported bin_centers_type")

#         self.seed_bin_regressor = SeedBinRegressorLayer(
#             btlnck_features, n_bins=n_bins, min_depth=min_depth, max_depth=max_depth
#         )
#         self.seed_projector = Projector(btlnck_features, bin_embedding_dim)

#         self.projectors = nn.ModuleList([
#             Projector(num_out, bin_embedding_dim)
#             for num_out in num_out_features
#         ])

#         self.attractors = nn.ModuleList([
#             Attractor(
#                 bin_embedding_dim,
#                 n_bins,
#                 n_attractors=n_attractors[i],
#                 min_depth=min_depth,
#                 max_depth=max_depth,
#                 alpha=attractor_alpha,
#                 gamma=attractor_gamma,
#                 kind=attractor_kind,
#                 attractor_type=attractor_type
#             )
#             for i in range(len(num_out_features))
#         ])

#         last_in = N_MIDAS_OUT + 1
#         self.conditional_log_binomial = ConditionalLogBinomial(
#             last_in, bin_embedding_dim, n_classes=n_bins, min_temp=min_temp, max_temp=max_temp
#         )
        
#     def _pick_hl_features(self, high_list, low_list, idx):
#         idx = min(idx, len(high_list) - 1)
#         return high_list[idx], low_list[idx]
    
#     def forward(
#         self,
#         x,
#         return_final_centers=False,
#         denorm=False,
#         return_probs=False,
#         return_features=False,
#         **kwargs
#     ):
#         b, c, h, w = x.shape
#         self.orig_input_width = w
#         self.orig_input_height = h
#         # print("x shape:",x.shape)
#         if self.use_adapter:
#             low_list, high_list = self.hl_pyramid(x)

#         rel_depth, out = self.core(x, denorm=denorm, return_rel_depth=True)

#         outconv_activation = out[0]
#         btlnck = out[1]
#         x_blocks = out[2:-1]
#         # print("btlnck shape:",btlnck.shape)
#         if self.use_adapter:
#             fh, fl = self._pick_hl_features(high_list, low_list, idx=len(high_list) - 1)
#             btlnck = self.btlnck_adapter(btlnck, fh, fl)

#         x_d0 = self.conv2(btlnck)
#         _, seed_b_centers = self.seed_bin_regressor(x_d0)

#         if self.bin_centers_type in ['normed', 'hybrid2']:
#             b_prev = (seed_b_centers - self.min_depth) / (self.max_depth - self.min_depth)
#         else:
#             b_prev = seed_b_centers

#         prev_b_embedding = self.seed_projector(x_d0)

#         for projector, attractor, x_block in zip(self.projectors, self.attractors, x_blocks):
#             b_embedding = projector(x_block)
#             b, b_centers = attractor(b_embedding, b_prev, prev_b_embedding, interpolate=True)
#             b_prev = b.clone()
#             prev_b_embedding = b_embedding.clone()

#         last = outconv_activation

#         if self.inverse_midas:
#             rel_depth = 1.0 / (rel_depth + 1e-6)
#             rel_depth = (rel_depth - rel_depth.min()) / (rel_depth.max() - rel_depth.min())

#         rel_cond = rel_depth.unsqueeze(1)
#         rel_cond = F.interpolate(rel_cond, size=last.shape[2:], mode='bilinear', align_corners=True)
#         last = torch.cat([last, rel_cond], dim=1)

#         b_embedding = F.interpolate(b_embedding, last.shape[-2:], mode='bilinear', align_corners=True)
#         probs = self.conditional_log_binomial(last, b_embedding)

#         b_centers = F.interpolate(b_centers, probs.shape[-2:], mode='bilinear', align_corners=True)
#         metric_depth = torch.sum(probs * b_centers, dim=1, keepdim=True)

#         output = dict(metric_depth=metric_depth, rel_depth=rel_depth)

#         if return_final_centers or return_probs:
#             output['bin_centers'] = b_centers
#         if return_probs:
#             output['probs'] = probs
#         if return_features:
#             output['features'] = torch.cat((last, b_embedding), dim=1)

#         return output

#     def get_lr_params(self, lr):
#         param_conf = []
#         if self.train_midas:
#             if self.encoder_lr_factor > 0:
#                 param_conf.append({
#                     'params': self.core.get_enc_params_except_rel_pos(),
#                     'lr': lr / self.encoder_lr_factor
#                 })

#             if self.pos_enc_lr_factor > 0:
#                 param_conf.append({
#                     'params': self.core.get_rel_pos_params(),
#                     'lr': lr / self.pos_enc_lr_factor
#                 })

#             midas_params = self.core.core.depth_head_extra.parameters()
#             param_conf.append({
#                 'params': midas_params,
#                 'lr': lr / self.midas_lr_factor
#             })

#         remaining_modules = []
#         for name, child in self.named_children():
#             if name != 'core':
#                 remaining_modules.append(child)

#         remaining_params = itertools.chain(*[child.parameters() for child in remaining_modules])
#         param_conf.append({'params': remaining_params, 'lr': lr})

#         return param_conf

#     @staticmethod
#     def build(
#         midas_model_type="dinov2_large",
#         pretrained_resource=None,
#         use_pretrained_midas=False,
#         train_midas=False,
#         freeze_midas_bn=True,
#         **kwargs
#     ):
#         core = DepthAnythingCore_ExtraIR.build(
#             midas_model_type=midas_model_type,
#             use_pretrained_midas=use_pretrained_midas,
#             train_midas=train_midas,
#             fetch_features=True,
#             freeze_bn=freeze_midas_bn,
#             **kwargs
#         )

#         model = ZoeDepthExtraIR(core, **kwargs)

#         if pretrained_resource:
#             model = load_wts(model, pretrained_resource)

#         return model

#     @staticmethod
#     def build_from_config(config):
#         return ZoeDepthExtraIR.build(**config)
    
import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F

from zoedepth.models.depth_model import DepthModel
from zoedepth.models.base_models.depth_anything_extra import DepthAnythingCore_ExtraIR
from zoedepth.models.layers.attractor import AttractorLayer, AttractorLayerUnnormed
from zoedepth.models.layers.dist_layers import ConditionalLogBinomial
from zoedepth.models.layers.localbins_layers import (
    Projector,
    SeedBinRegressor,
    SeedBinRegressorUnnormed
)
from zoedepth.models.model_io import load_state_from_resource, load_wts, load_state_dict
from .hl_adapter import *


def load_from_dual_extra_branch(single_model, dual_state_dict):
    single_sd = single_model.state_dict()

    mapping = {
        "core.core.pretrained_extra.": "core.core.pretrained_extra.",
        "core.core.depth_head_extra.": "core.core.depth_head_extra.",
        "conv2_extra.": "conv2.",
        "seed_bin_regressor_extra.": "seed_bin_regressor.",
        "seed_projector_extra.": "seed_projector.",
        "projectors_extra.": "projectors.",
        "attractors_extra.": "attractors.",
        "conditional_log_binomial_extra.": "conditional_log_binomial.",
    }

    loaded = []
    for k_dual, v in dual_state_dict.items():
        for src_prefix, dst_prefix in mapping.items():
            if k_dual.startswith(src_prefix):
                k_new = dst_prefix + k_dual[len(src_prefix):]
                if k_new in single_sd and single_sd[k_new].shape == v.shape:
                    single_sd[k_new] = v
                    loaded.append(k_new)

    single_model.load_state_dict(single_sd, strict=False)
    print(f"Loaded {len(loaded)} params from dual extra branch.")
    return single_model


class ZoeDepthExtraIR(DepthModel):
    def __init__(
        self,
        core,
        n_bins=64,
        bin_centers_type="softplus",
        bin_embedding_dim=128,
        min_depth=1e-3,
        max_depth=10,
        n_attractors=[32, 16, 8, 2],
        attractor_alpha=300,
        attractor_gamma=2,
        attractor_kind='sum',
        attractor_type='exp',
        min_temp=5,
        max_temp=50,
        train_midas=True,
        midas_lr_factor=10,
        encoder_lr_factor=10,
        pos_enc_lr_factor=10,
        inverse_midas=False,

        use_adapter=False,
        input_channels=3,
        hl_channels=32,
        adapter_hidden_dim=None,
        adapter_cutoff_ratio=0.25,
        adapter_use_attention=True,
        hl_radiux=(2, 4, 6),
        hl_eps_list=(1e-4, 1e-3),
        hl_sizes=((512, 512), (256, 256), (128, 128), (64, 64)),

        adapter_scale=0.2,
        use_btlnck_adapter=False,

        **kwargs
    ):
        super().__init__()

        self.core = core
        self.max_depth = max_depth
        self.min_depth = min_depth
        self.min_temp = min_temp
        self.bin_centers_type = bin_centers_type

        self.midas_lr_factor = midas_lr_factor
        self.encoder_lr_factor = encoder_lr_factor
        self.pos_enc_lr_factor = pos_enc_lr_factor
        self.train_midas = train_midas
        self.inverse_midas = inverse_midas

        if self.encoder_lr_factor <= 0:
            self.core.freeze_encoder(
                freeze_rel_pos=self.pos_enc_lr_factor <= 0
            )

        N_MIDAS_OUT = 32
        btlnck_features = self.core.output_channels[0]
        num_out_features = self.core.output_channels[1:]

        self.use_adapter = use_adapter
        self.input_channels = input_channels
        self.hl_channels = hl_channels
        self.adapter_scale = adapter_scale
        self.use_btlnck_adapter = use_btlnck_adapter

        if self.use_adapter:
            self.hl_pyramid = HighLowPyramid(
                channels=input_channels,
                out_channels=hl_channels,
                radiux=hl_radiux,
                eps_list=hl_eps_list,
                sizes=hl_sizes,
                use_attention=adapter_use_attention,
            )

            # 保留 bottleneck adapter 的能力，但默认关闭
            if self.use_btlnck_adapter:
                self.btlnck_adapter = MultiScaleAdapter(
                    in_channels=btlnck_features,
                    hl_channels=hl_channels,
                    hidden_dim=adapter_hidden_dim,
                    cutoff_ratio=adapter_cutoff_ratio,
                )

            # 关键修改：为每个 x_block 配一个 adapter
            self.xblock_adapters = nn.ModuleList([
                MultiScaleAdapter(
                    in_channels=num_out,
                    hl_channels=hl_channels,
                    hidden_dim=adapter_hidden_dim,
                    cutoff_ratio=adapter_cutoff_ratio,
                )
                for num_out in num_out_features
            ])

        self.conv2 = nn.Conv2d(
            btlnck_features, btlnck_features,
            kernel_size=1, stride=1, padding=0
        )

        if bin_centers_type == "normed":
            SeedBinRegressorLayer = SeedBinRegressor
            Attractor = AttractorLayer
        elif bin_centers_type == "softplus":
            SeedBinRegressorLayer = SeedBinRegressorUnnormed
            Attractor = AttractorLayerUnnormed
        elif bin_centers_type == "hybrid1":
            SeedBinRegressorLayer = SeedBinRegressor
            Attractor = AttractorLayerUnnormed
        elif bin_centers_type == "hybrid2":
            SeedBinRegressorLayer = SeedBinRegressorUnnormed
            Attractor = AttractorLayer
        else:
            raise ValueError("unsupported bin_centers_type")

        self.seed_bin_regressor = SeedBinRegressorLayer(
            btlnck_features,
            n_bins=n_bins,
            min_depth=min_depth,
            max_depth=max_depth
        )
        self.seed_projector = Projector(btlnck_features, bin_embedding_dim)

        self.projectors = nn.ModuleList([
            Projector(num_out, bin_embedding_dim)
            for num_out in num_out_features
        ])

        self.attractors = nn.ModuleList([
            Attractor(
                bin_embedding_dim,
                n_bins,
                n_attractors=n_attractors[i],
                min_depth=min_depth,
                max_depth=max_depth,
                alpha=attractor_alpha,
                gamma=attractor_gamma,
                kind=attractor_kind,
                attractor_type=attractor_type
            )
            for i in range(len(num_out_features))
        ])

        last_in = N_MIDAS_OUT + 1
        self.conditional_log_binomial = ConditionalLogBinomial(
            last_in,
            bin_embedding_dim,
            n_classes=n_bins,
            min_temp=min_temp,
            max_temp=max_temp
        )

    def _pick_hl_features(self, high_list, low_list, idx):
        idx = min(idx, len(high_list) - 1)
        return high_list[idx], low_list[idx]

    def _pick_hl_features_for_block(self, high_list, low_list, block_idx, num_blocks):
        """
        将 x_blocks 的层索引映射到 HL pyramid 的层索引。
        浅层 block 用相对细一点的 HL，深层 block 用相对粗一点的 HL。
        """
        if len(high_list) == 1:
            return high_list[0], low_list[0]

        hl_idx = round(block_idx * (len(high_list) - 1) / max(num_blocks - 1, 1))
        hl_idx = min(max(hl_idx, 0), len(high_list) - 1)
        return high_list[hl_idx], low_list[hl_idx]

    def _apply_adapter_with_residual(self, feat, adapter, fh, fl):
        """
        保守残差注入：
        adapted = adapter(feat, fh, fl)
        out = feat + scale * (adapted - feat)
        """
        adapted = adapter(feat, fh, fl)
        return feat + self.adapter_scale * (adapted - feat)

    def forward(
        self,
        x,
        return_final_centers=False,
        denorm=False,
        return_probs=False,
        return_features=False,
        **kwargs
    ):
        b, c, h, w = x.shape
        self.orig_input_width = w
        self.orig_input_height = h

        if self.use_adapter:
            low_list, high_list = self.hl_pyramid(x)

        rel_depth, out = self.core(x, denorm=denorm, return_rel_depth=True)

        outconv_activation = out[0]
        btlnck = out[1]
        x_blocks = list(out[2:-1])

        if self.use_adapter and self.use_btlnck_adapter:
            fh, fl = self._pick_hl_features_for_block(
                high_list, low_list,
                block_idx=len(x_blocks),
                num_blocks=len(x_blocks) + 1
            )
            btlnck = self._apply_adapter_with_residual(
                btlnck, self.btlnck_adapter, fh, fl
            )

        if self.use_adapter:
            new_x_blocks = []
            num_blocks = len(x_blocks)

            for i, (x_block, adapter) in enumerate(zip(x_blocks, self.xblock_adapters)):
                # =========================
                # 只在最浅的两层插 adapter
                # i = 0 -> 最浅层
                # i = 1 -> 次浅层
                # 其余层不做任何改动，直接保留原始特征
                # =========================
                if i < 2:
                    fh, fl = self._pick_hl_features_for_block(
                        high_list, low_list,
                        block_idx=i,
                        num_blocks=num_blocks
                    )
                    x_block = self._apply_adapter_with_residual(
                        x_block, adapter, fh, fl
                    )

                # 其余更深层不插 adapter，直接 append 原特征
                new_x_blocks.append(x_block)

            x_blocks = new_x_blocks

        x_d0 = self.conv2(btlnck)
        _, seed_b_centers = self.seed_bin_regressor(x_d0)

        if self.bin_centers_type in ['normed', 'hybrid2']:
            b_prev = (seed_b_centers - self.min_depth) / (self.max_depth - self.min_depth)
        else:
            b_prev = seed_b_centers

        prev_b_embedding = self.seed_projector(x_d0)

        for projector, attractor, x_block in zip(self.projectors, self.attractors, x_blocks):
            b_embedding = projector(x_block)
            b, b_centers = attractor(
                b_embedding,
                b_prev,
                prev_b_embedding,
                interpolate=True
            )
            b_prev = b.clone()
            prev_b_embedding = b_embedding.clone()

        last = outconv_activation

        if self.inverse_midas:
            rel_depth = 1.0 / (rel_depth + 1e-6)
            rel_depth = (rel_depth - rel_depth.min()) / (rel_depth.max() - rel_depth.min())

        rel_cond = rel_depth.unsqueeze(1)
        rel_cond = F.interpolate(
            rel_cond,
            size=last.shape[2:],
            mode='bilinear',
            align_corners=True
        )
        last = torch.cat([last, rel_cond], dim=1)

        b_embedding = F.interpolate(
            b_embedding,
            last.shape[-2:],
            mode='bilinear',
            align_corners=True
        )
        probs = self.conditional_log_binomial(last, b_embedding)

        b_centers = F.interpolate(
            b_centers,
            probs.shape[-2:],
            mode='bilinear',
            align_corners=True
        )
        metric_depth = torch.sum(probs * b_centers, dim=1, keepdim=True)

        output = dict(metric_depth=metric_depth, rel_depth=rel_depth)

        if return_final_centers or return_probs:
            output['bin_centers'] = b_centers
        if return_probs:
            output['probs'] = probs
        if return_features:
            output['features'] = torch.cat((last, b_embedding), dim=1)

        return output
    # def forward(
    #     self,
    #     x,
    #     return_final_centers=False,
    #     denorm=False,
    #     return_probs=False,
    #     return_features=False,
    #     debug=True,
    #     **kwargs
    # ):
    #     b, c, h, w = x.shape
    #     self.orig_input_width = w
    #     self.orig_input_height = h

    #     if debug:
    #         print("\n" + "=" * 100)
    #         print("[Forward Debug] Start")
    #         self._print_tensor_stats(x, "input_x", prefix="  ")

    #     if self.use_adapter:
    #         low_list, high_list = self.hl_pyramid(x)
    #         if debug:
    #             print("\n[HL Pyramid]")
    #             print(f"  num_low={len(low_list)}, num_high={len(high_list)}")
    #             for i, t in enumerate(low_list):
    #                 self._print_tensor_stats(t, f"low_{i}", prefix="  ")
    #             for i, t in enumerate(high_list):
    #                 self._print_tensor_stats(t, f"high_{i}", prefix="  ")

    #     rel_depth, out = self.core(x, denorm=denorm, return_rel_depth=True)

    #     outconv_activation = out[0]
    #     btlnck = out[1]
    #     x_blocks = list(out[2:-1])

    #     if debug:
    #         print("\n[Core Outputs Before Adapter]")
    #         self._print_tensor_stats(rel_depth, "rel_depth", prefix="  ")
    #         self._print_tensor_stats(outconv_activation, "outconv_activation", prefix="  ")
    #         self._print_tensor_stats(btlnck, "btlnck", prefix="  ")
    #         for i, xb in enumerate(x_blocks):
    #             self._print_tensor_stats(xb, f"x_block_before_{i}", prefix="  ")

    #     # 可选保留 btlnck adapter，但默认关闭
    #     if self.use_adapter and self.use_btlnck_adapter:
    #         fh, fl = self._pick_hl_features_for_block(
    #             high_list, low_list,
    #             block_idx=len(x_blocks),
    #             num_blocks=len(x_blocks) + 1
    #         )
    #         btlnck_before = btlnck
    #         btlnck = self._apply_adapter_with_residual(
    #             btlnck, self.btlnck_adapter, fh, fl
    #         )

    #         if debug:
    #             print("\n[BTLNCK Adapter]")
    #             self._print_tensor_stats(fh, "btlnck_hl_high", prefix="  ")
    #             self._print_tensor_stats(fl, "btlnck_hl_low", prefix="  ")
    #             self._print_tensor_stats(btlnck_before, "btlnck_before", prefix="  ")
    #             self._print_tensor_stats(btlnck, "btlnck_after", prefix="  ")
    #             self._print_tensor_stats(btlnck - btlnck_before, "btlnck_delta", prefix="  ")

    #     # 关键修改：在 x_blocks 上做 multi-scale adapter
    #     if self.use_adapter:
    #         new_x_blocks = []
    #         num_blocks = len(x_blocks)

    #         for i, (x_block, adapter) in enumerate(zip(x_blocks, self.xblock_adapters)):
    #             fh, fl = self._pick_hl_features_for_block(
    #                 high_list, low_list,
    #                 block_idx=i,
    #                 num_blocks=num_blocks
    #             )

    #             x_before = x_block
    #             x_after = self._apply_adapter_with_residual(
    #                 x_block, adapter, fh, fl
    #             )

    #             if debug:
    #                 print(f"\n[XBlock Adapter {i}]")
    #                 self._print_tensor_stats(fh, f"xblock_{i}_hl_high", prefix="  ")
    #                 self._print_tensor_stats(fl, f"xblock_{i}_hl_low", prefix="  ")
    #                 self._print_tensor_stats(x_before, f"xblock_{i}_before", prefix="  ")
    #                 self._print_tensor_stats(x_after, f"xblock_{i}_after", prefix="  ")
    #                 self._print_tensor_stats(x_after - x_before, f"xblock_{i}_delta", prefix="  ")

    #             new_x_blocks.append(x_after)

    #         x_blocks = new_x_blocks

    #     if debug:
    #         print("\n[Core Outputs After Adapter]")
    #         for i, xb in enumerate(x_blocks):
    #             self._print_tensor_stats(xb, f"x_block_after_{i}", prefix="  ")

    #     x_d0 = self.conv2(btlnck)
    #     _, seed_b_centers = self.seed_bin_regressor(x_d0)

    #     if debug:
    #         print("\n[Seed Stage]")
    #         self._print_tensor_stats(x_d0, "x_d0", prefix="  ")
    #         self._print_tensor_stats(seed_b_centers, "seed_b_centers", prefix="  ")
    #         self._print_hist_summary(seed_b_centers, "seed_b_centers", bins=10, prefix="  ")

    #     if self.bin_centers_type in ['normed', 'hybrid2']:
    #         b_prev = (seed_b_centers - self.min_depth) / (self.max_depth - self.min_depth)
    #     else:
    #         b_prev = seed_b_centers

    #     prev_b_embedding = self.seed_projector(x_d0)

    #     if debug:
    #         self._print_tensor_stats(b_prev, "b_prev_init", prefix="  ")
    #         self._print_tensor_stats(prev_b_embedding, "prev_b_embedding_init", prefix="  ")

    #     for i, (projector, attractor, x_block) in enumerate(zip(self.projectors, self.attractors, x_blocks)):
    #         b_embedding = projector(x_block)
    #         b_new, b_centers = attractor(
    #             b_embedding,
    #             b_prev,
    #             prev_b_embedding,
    #             interpolate=True
    #         )

    #         if debug:
    #             print(f"\n[Attractor Stage {i}]")
    #             self._print_tensor_stats(x_block, f"x_block_{i}", prefix="  ")
    #             self._print_tensor_stats(b_embedding, f"b_embedding_{i}", prefix="  ")
    #             self._print_tensor_stats(b_prev, f"b_prev_in_{i}", prefix="  ")
    #             self._print_tensor_stats(prev_b_embedding, f"prev_b_embedding_in_{i}", prefix="  ")
    #             self._print_tensor_stats(b_new, f"b_out_{i}", prefix="  ")
    #             self._print_tensor_stats(b_centers, f"b_centers_out_{i}", prefix="  ")
    #             self._print_hist_summary(b_centers, f"b_centers_out_{i}", bins=10, prefix="  ")

    #         b_prev = b_new.clone()
    #         prev_b_embedding = b_embedding.clone()

    #     if debug:
    #         print("\n[Final Bin State Before Head]")
    #         self._print_tensor_stats(b_prev, "b_prev_final", prefix="  ")
    #         self._print_tensor_stats(b_centers, "b_centers_final_before_interp", prefix="  ")
    #         self._print_hist_summary(b_centers, "b_centers_final_before_interp", bins=10, prefix="  ")

    #     last = outconv_activation

    #     if self.inverse_midas:
    #         rel_depth = 1.0 / (rel_depth + 1e-6)
    #         rel_depth = (rel_depth - rel_depth.min()) / (rel_depth.max() - rel_depth.min())

    #     rel_cond = rel_depth.unsqueeze(1)
    #     rel_cond = F.interpolate(
    #         rel_cond,
    #         size=last.shape[2:],
    #         mode='bilinear',
    #         align_corners=True
    #     )
    #     last = torch.cat([last, rel_cond], dim=1)

    #     b_embedding = F.interpolate(
    #         b_embedding,
    #         last.shape[-2:],
    #         mode='bilinear',
    #         align_corners=True
    #     )
    #     probs = self.conditional_log_binomial(last, b_embedding)

    #     if debug:
    #         print("\n[Head Stage]")
    #         self._print_tensor_stats(last, "last", prefix="  ")
    #         self._print_tensor_stats(b_embedding, "b_embedding_interp", prefix="  ")
    #         self._print_tensor_stats(probs, "probs", prefix="  ")
    #         self._print_prob_summary(probs, prefix="  ")

    #     b_centers = F.interpolate(
    #         b_centers,
    #         probs.shape[-2:],
    #         mode='bilinear',
    #         align_corners=True
    #     )
    #     metric_depth = torch.sum(probs * b_centers, dim=1, keepdim=True)

    #     if debug:
    #         print("\n[Final Output]")
    #         self._print_tensor_stats(b_centers, "b_centers_interp", prefix="  ")
    #         self._print_hist_summary(b_centers, "b_centers_interp", bins=10, prefix="  ")
    #         self._print_tensor_stats(metric_depth, "metric_depth", prefix="  ")
    #         self._print_hist_summary(metric_depth, "metric_depth", bins=10, prefix="  ")
    #         print("[Forward Debug] End")
    #         print("=" * 100 + "\n")

    #     output = dict(metric_depth=metric_depth, rel_depth=rel_depth)

    #     if return_final_centers or return_probs:
    #         output['bin_centers'] = b_centers
    #     if return_probs:
    #         output['probs'] = probs
    #     if return_features:
    #         output['features'] = torch.cat((last, b_embedding), dim=1)

    #     return output
    def _print_tensor_stats(self, x, name="tensor", prefix=""):
        if not torch.is_tensor(x):
            print(f"{prefix}[{name}] not a tensor: {type(x)}")
            return

        with torch.no_grad():
            x_det = x.detach()
            print(
                f"{prefix}[{name}] "
                f"shape={tuple(x_det.shape)} "
                f"mean={x_det.mean().item():.6f} "
                f"std={x_det.std().item():.6f} "
                f"min={x_det.min().item():.6f} "
                f"max={x_det.max().item():.6f} "
                f"abs_mean={x_det.abs().mean().item():.6f}"
            )


    def _print_hist_summary(self, x, name="tensor", bins=10, value_range=None, prefix=""):
        if not torch.is_tensor(x):
            print(f"{prefix}[{name}] not a tensor: {type(x)}")
            return

        with torch.no_grad():
            x = x.detach().float().flatten()
            if x.numel() == 0:
                print(f"{prefix}[{name}] empty tensor")
                return

            if value_range is None:
                xmin = float(x.min().item())
                xmax = float(x.max().item())
                if xmin == xmax:
                    xmax = xmin + 1e-6
            else:
                xmin, xmax = value_range

            hist = torch.histc(x, bins=bins, min=xmin, max=xmax)
            hist_list = [round(v, 2) for v in hist.cpu().tolist()]
            print(
                f"{prefix}[{name} hist] bins={bins} range=({xmin:.6f}, {xmax:.6f}) counts={hist_list}"
            )


    def _print_prob_summary(self, probs, prefix=""):
        with torch.no_grad():
            max_prob, max_idx = torch.max(probs.detach(), dim=1)   # [B,H,W]
            print(f"{prefix}[probs] summary:")
            self._print_tensor_stats(max_prob, "max_prob", prefix=prefix + "  ")
            self._print_tensor_stats(max_idx.float(), "argmax_bin", prefix=prefix + "  ")
            self._print_hist_summary(max_prob, "max_prob", bins=10, value_range=(0.0, 1.0), prefix=prefix + "  ")

            top1_mean = max_prob.mean().item()
            entropy = -(probs.detach().clamp_min(1e-8) * probs.detach().clamp_min(1e-8).log()).sum(dim=1).mean().item()
            print(f"{prefix}  top1_mean={top1_mean:.6f} entropy_mean={entropy:.6f}")
    
    def get_lr_params(self, lr):
        param_conf = []

        if self.train_midas:
            if self.encoder_lr_factor > 0:
                param_conf.append({
                    'params': self.core.get_enc_params_except_rel_pos(),
                    'lr': lr / self.encoder_lr_factor
                })

            if self.pos_enc_lr_factor > 0:
                param_conf.append({
                    'params': self.core.get_rel_pos_params(),
                    'lr': lr / self.pos_enc_lr_factor
                })

            midas_params = self.core.core.depth_head_extra.parameters()
            param_conf.append({
                'params': midas_params,
                'lr': lr / self.midas_lr_factor
            })

        remaining_modules = []
        for name, child in self.named_children():
            if name != 'core':
                remaining_modules.append(child)

        remaining_params = itertools.chain(
            *[child.parameters() for child in remaining_modules]
        )
        param_conf.append({'params': remaining_params, 'lr': lr})

        return param_conf

    @staticmethod
    def build(
        midas_model_type="dinov2_large",
        pretrained_resource=None,
        use_pretrained_midas=False,
        train_midas=False,
        freeze_midas_bn=True,
        **kwargs
    ):
        core = DepthAnythingCore_ExtraIR.build(
            midas_model_type=midas_model_type,
            use_pretrained_midas=use_pretrained_midas,
            train_midas=train_midas,
            fetch_features=True,
            freeze_bn=freeze_midas_bn,
            **kwargs
        )

        model = ZoeDepthExtraIR(core, **kwargs)

        if pretrained_resource:
            model = load_wts(model, pretrained_resource)

        return model

    @staticmethod
    def build_from_config(config):
        return ZoeDepthExtraIR.build(**config)