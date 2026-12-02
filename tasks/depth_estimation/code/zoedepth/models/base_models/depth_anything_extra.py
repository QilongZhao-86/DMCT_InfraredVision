import torch
import torch.nn as nn
from torchvision.transforms import Normalize

from zoedepth.models.base_models.depth_anything import get_activation, denormalize, Resize
from zoedepth.models.base_models.dpt_dinov2.dpt import DPT_DINOv2_dual


class PrepForMidas_ExtraIR(object):
    def __init__(self, resize_mode="minimal", keep_aspect_ratio=True, img_size=384, do_resize=True):
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        net_h, net_w = img_size

        # 红外输入归一化
        self.normalization = Normalize(
            mean=[0.45, 0.45, 0.45],
            std=[0.225, 0.225, 0.225]
        )

        self.resizer = Resize(
            net_w,
            net_h,
            keep_aspect_ratio=keep_aspect_ratio,
            ensure_multiple_of=14,
            resize_method=resize_mode
        ) if do_resize else nn.Identity()

    def __call__(self, x):
        return self.normalization(self.resizer(x))


class DepthAnythingCore_ExtraIR(nn.Module):
    def __init__(
        self,
        midas_dual,
        trainable=False,
        fetch_features=True,
        layer_names=('out_conv', 'l4_rn', 'r4', 'r3', 'r2', 'r1'),
        freeze_bn=False,
        keep_aspect_ratio=True,
        img_size=384,
        **kwargs
    ):
        super().__init__()
        self.core = midas_dual
        self.output_channels = None
        self.core_out = {}
        self.trainable = trainable
        self.fetch_features = fetch_features
        self.handles = []
        self.layer_names = layer_names

        self.prep = PrepForMidas_ExtraIR(
            keep_aspect_ratio=keep_aspect_ratio,
            img_size=img_size,
            do_resize=kwargs.get('do_resize', True)
        )

        self.set_trainable(trainable)
        self.set_fetch_features(fetch_features)

        if freeze_bn:
            self.freeze_bn()

    def set_trainable(self, trainable):
        self.trainable = trainable
        if trainable:
            self.unfreeze()
        else:
            self.freeze()
        return self

    def set_fetch_features(self, fetch_features):
        self.fetch_features = fetch_features
        if fetch_features:
            if len(self.handles) == 0:
                self.attach_hooks(self.core)
        else:
            self.remove_hooks()
        return self

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False
        self.trainable = False
        return self

    def unfreeze(self):
        for p in self.parameters():
            p.requires_grad = True
        self.trainable = True
        return self

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def attach_hooks(self, midas_dual):
        if len(self.handles) > 0:
            self.remove_hooks()

        if "out_conv" in self.layer_names:
            self.handles.append(
                list(midas_dual.depth_head_extra.scratch.output_conv2.children())[1]
                .register_forward_hook(get_activation("out_conv", self.core_out))
            )
        if "r4" in self.layer_names:
            self.handles.append(
                midas_dual.depth_head_extra.scratch.refinenet4
                .register_forward_hook(get_activation("r4", self.core_out))
            )
        if "r3" in self.layer_names:
            self.handles.append(
                midas_dual.depth_head_extra.scratch.refinenet3
                .register_forward_hook(get_activation("r3", self.core_out))
            )
        if "r2" in self.layer_names:
            self.handles.append(
                midas_dual.depth_head_extra.scratch.refinenet2
                .register_forward_hook(get_activation("r2", self.core_out))
            )
        if "r1" in self.layer_names:
            self.handles.append(
                midas_dual.depth_head_extra.scratch.refinenet1
                .register_forward_hook(get_activation("r1", self.core_out))
            )
        if "l4_rn" in self.layer_names:
            self.handles.append(
                midas_dual.depth_head_extra.scratch.layer4_rn
                .register_forward_hook(get_activation("l4_rn", self.core_out))
            )

        return self

    # def remove_hooks(self):
    #     for h in self.handles:
    #         h.remove()
    #     self.handles = []
    #     return self

    # def __del__(self):
    #     self.remove_hooks()
    
    def remove_hooks(self):
        handles = getattr(self, "handles", None)
        if not handles:
            return self

        for h in handles:
            try:
                h.remove()
            except Exception:
                pass

        try:
            object.__setattr__(self, "handles", [])
        except Exception:
            pass

        return self

    def __del__(self):
        try:
            self.remove_hooks()
        except Exception:
            pass

    def set_output_channels(self):
        self.output_channels = [256, 256, 256, 256, 256]

    def get_rel_pos_params(self):
        for name, p in self.core.pretrained_extra.named_parameters():
            if "pos_embed" in name:
                yield p

    def get_enc_params_except_rel_pos(self):
        for name, p in self.core.pretrained_extra.named_parameters():
            if "pos_embed" not in name:
                yield p

    def freeze_encoder(self, freeze_rel_pos=False):
        if freeze_rel_pos:
            for p in self.core.pretrained_extra.parameters():
                p.requires_grad = False
        else:
            for p in self.get_enc_params_except_rel_pos():
                p.requires_grad = False
        return self

    def forward(self, x, denorm=False, return_rel_depth=False):
        with torch.no_grad():
            if denorm:
                x = denormalize(x)
            x = self.prep(x)

        with torch.set_grad_enabled(self.trainable):
            rel_depth_extra, feat_dino_extra = self.core.forward_extra_only(x)
            if not self.fetch_features:
                return rel_depth_extra

        out = [self.core_out[k] for k in self.layer_names]

        feat_h, feat_w = x.shape[-2] // 14, x.shape[-1] // 14
        feat_ch = feat_dino_extra.shape[-1]
        out.append(
            feat_dino_extra.permute(0, 2, 1).reshape(
                (feat_dino_extra.shape[0], feat_ch, feat_h, feat_w)
            )
        )

        if return_rel_depth:
            return rel_depth_extra, out
        return out

    @staticmethod
    def build(
        midas_model_type="dinov2_large",
        train_midas=False,
        use_pretrained_midas=True,
        fetch_features=False,
        freeze_bn=True,
        force_keep_ar=False,
        force_reload=False,
        **kwargs
    ):
        if "img_size" in kwargs:
            kwargs = DepthAnythingCore_ExtraIR.parse_img_size(kwargs)
        img_size = kwargs.pop("img_size", [384, 384])

        depth_anything_dual = DPT_DINOv2_dual(
            out_channels=[256, 512, 1024, 1024],
            use_clstoken=False,
            fusion_block=None
        )

        state_dict = torch.load('./checkpoints/depth_anything_vitl14.pth', map_location='cpu')
        depth_anything_dual.load_state_dict(state_dict, strict=False)

        if 'depth_head_extra.projects.0.weight' not in state_dict:
            depth_anything_dual.set_extras()

        kwargs.update({'keep_aspect_ratio': force_keep_ar})

        core = DepthAnythingCore_ExtraIR(
            depth_anything_dual,
            trainable=train_midas,
            fetch_features=fetch_features,
            freeze_bn=freeze_bn,
            img_size=img_size,
            **kwargs
        )
        core.set_output_channels()
        return core

    @staticmethod
    def parse_img_size(config):
        assert 'img_size' in config
        if isinstance(config['img_size'], str):
            config['img_size'] = list(map(int, config['img_size'].split(",")))
        elif isinstance(config['img_size'], int):
            config['img_size'] = [config['img_size'], config['img_size']]
        else:
            assert isinstance(config['img_size'], list) and len(config['img_size']) == 2
        return config