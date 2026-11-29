import os
import re
import requests
import sys
import copy
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
from transformers import AutoTokenizer, CLIPTextModel
from diffusers_adapter import AutoencoderKL, UNet2DConditionModel
from peft import LoraConfig, get_peft_model

p = "src/"
sys.path.append(p)
from model import make_1step_sched, my_lora_fwd
from basicsr.archs.arch_util import default_init_weights


# from diffusers_adapter import AutoencoderKL, UNet2DConditionModel

def get_layer_number(module_name):
    base_layers = {
        'down_blocks': 0,
        'mid_block': 4,
        'up_blocks': 5
    }

    if module_name == 'conv_out':
        return 9

    base_layer = None
    for key in base_layers:
        if key in module_name:
            base_layer = base_layers[key]
            break

    if base_layer is None:
        return None

    additional_layers = int(
        re.findall(r'\.(\d+)', module_name)[0])  # sum(int(num) for num in re.findall(r'\d+', module_name))
    final_layer = base_layer + additional_layers
    return final_layer


def get_vae_lora_target_modules_list():
    return [
        # encoder conv in/out
        "encoder.conv_in",
        "encoder.conv_out",

        # down_blocks.0
        "encoder.down_blocks.0.resnets.0.conv1",
        "encoder.down_blocks.0.resnets.0.conv2",
        "encoder.down_blocks.0.resnets.1.conv1",
        "encoder.down_blocks.0.resnets.1.conv2",
        "encoder.down_blocks.0.downsamplers.0.conv",

        # down_blocks.1
        "encoder.down_blocks.1.resnets.0.conv1",
        "encoder.down_blocks.1.resnets.0.conv2",
        "encoder.down_blocks.1.resnets.0.conv_shortcut",
        "encoder.down_blocks.1.resnets.1.conv1",
        "encoder.down_blocks.1.resnets.1.conv2",
        "encoder.down_blocks.1.downsamplers.0.conv",

        # down_blocks.2
        "encoder.down_blocks.2.resnets.0.conv1",
        "encoder.down_blocks.2.resnets.0.conv2",
        "encoder.down_blocks.2.resnets.0.conv_shortcut",
        "encoder.down_blocks.2.resnets.1.conv1",
        "encoder.down_blocks.2.resnets.1.conv2",
        "encoder.down_blocks.2.downsamplers.0.conv",

        # down_blocks.3
        "encoder.down_blocks.3.resnets.0.conv1",
        "encoder.down_blocks.3.resnets.0.conv2",
        "encoder.down_blocks.3.resnets.1.conv1",
        "encoder.down_blocks.3.resnets.1.conv2",

        # mid_block resnets
        "encoder.mid_block.resnets.0.conv1",
        "encoder.mid_block.resnets.0.conv2",
        "encoder.mid_block.resnets.1.conv1",
        "encoder.mid_block.resnets.1.conv2",

        # mid_block attentions
        "encoder.mid_block.attentions.0.to_q",
        "encoder.mid_block.attentions.0.to_k",
        "encoder.mid_block.attentions.0.to_v",
        "encoder.mid_block.attentions.0.to_out.0",
    ]


class S3Diff(torch.nn.Module):
    def __init__(self, sd_path=None, pretrained_path=None, lora_rank_unet=32, lora_rank_vae=16, block_embedding_dim=64):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(sd_path, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(sd_path, subfolder="text_encoder").cuda()
        self.sched = make_1step_sched(sd_path)

        vae = AutoencoderKL.from_pretrained(sd_path, subfolder="vae", low_cpu_mem_usage=False, device_map=None, )
        unet = UNet2DConditionModel.from_pretrained(sd_path, subfolder="unet", low_cpu_mem_usage=False,
                                                    device_map=None, )

        # target_modules_vae = r"^encoder\..*(conv1|conv2|conv_in|conv_shortcut|conv|conv_out|to_k|to_q|to_v|to_out\.0)$"
        sd = None
        if pretrained_path is not None:
            sd = torch.load(pretrained_path, map_location="cpu")
            target_modules_vae = sd["vae_lora_target_modules"]
            target_modules_unet = sd["unet_lora_target_modules"]
            lora_rank_vae = sd["rank_vae"]
            lora_rank_unet = sd["rank_unet"]
        else:
            target_modules_vae = get_vae_lora_target_modules_list()
            target_modules_unet = [
                "to_k", "to_q", "to_v", "to_out.0", "conv", "conv1", "conv2", "conv_shortcut", "conv_out",
                "proj_in", "proj_out", "ff.net.2", "ff.net.0.proj"
            ]

        # target_modules_vae = r"^encoder\.(?!.*adapters).*?(conv1|conv2|conv_in|conv_shortcut|conv|conv_out|to_k|to_q|to_v|to_out\.0)$"

        num_embeddings = 64
        self.W = nn.Parameter(torch.randn(num_embeddings), requires_grad=False)

        self.vae_de_mlp = nn.Sequential(
            nn.Linear(num_embeddings * 4, 256),
            nn.ReLU(True),
        )

        self.unet_de_mlp = nn.Sequential(
            nn.Linear(num_embeddings * 4, 256),
            nn.ReLU(True),
        )

        self.vae_block_mlp = nn.Sequential(
            nn.Linear(block_embedding_dim, 64),
            nn.ReLU(True),
        )

        self.unet_block_mlp = nn.Sequential(
            nn.Linear(block_embedding_dim, 64),
            nn.ReLU(True),
        )

        self.vae_fuse_mlp = nn.Linear(256 + 64, lora_rank_vae ** 2)
        self.unet_fuse_mlp = nn.Linear(256 + 64, lora_rank_unet ** 2)

        default_init_weights([self.vae_de_mlp, self.unet_de_mlp, self.vae_block_mlp, self.unet_block_mlp, \
                              self.vae_fuse_mlp, self.unet_fuse_mlp], 1e-5)

        # vae
        self.vae_block_embeddings = nn.Embedding(6, block_embedding_dim)
        self.unet_block_embeddings = nn.Embedding(10, block_embedding_dim)

        if pretrained_path is not None:
            vae_lora_config = LoraConfig(
                r=sd["rank_vae"],
                init_lora_weights="gaussian",
                target_modules=sd["vae_lora_target_modules"],
            )
            vae.add_adapter(vae_lora_config, adapter_name="vae_skip")

            # for name, module in vae.named_modules():
            #     print(name, type(module))
            # vae.add_adapter(vae_lora_config, adapter_name="vae_skip")

            # 加载不到adapter的key就是training,加载adapter模型先构建adapter,否则后构建adapter

            _sd_vae = vae.state_dict()
            for k in sd["state_dict_vae"]:
                _sd_vae[k] = sd["state_dict_vae"][k]
            vae.load_state_dict(_sd_vae)

            unet_lora_config = LoraConfig(r=sd["rank_unet"], init_lora_weights="gaussian",
                                          target_modules=sd["unet_lora_target_modules"])
            unet.add_adapter(unet_lora_config)
            _sd_unet = unet.state_dict()
            for k in sd["state_dict_unet"]:
                _sd_unet[k] = sd["state_dict_unet"][k]
            unet.load_state_dict(_sd_unet)

            _vae_de_mlp = self.vae_de_mlp.state_dict()
            for k in sd["state_dict_vae_de_mlp"]:
                _vae_de_mlp[k] = sd["state_dict_vae_de_mlp"][k]
            self.vae_de_mlp.load_state_dict(_vae_de_mlp)

            _unet_de_mlp = self.unet_de_mlp.state_dict()
            for k in sd["state_dict_unet_de_mlp"]:
                _unet_de_mlp[k] = sd["state_dict_unet_de_mlp"][k]
            self.unet_de_mlp.load_state_dict(_unet_de_mlp)

            _vae_block_mlp = self.vae_block_mlp.state_dict()
            for k in sd["state_dict_vae_block_mlp"]:
                _vae_block_mlp[k] = sd["state_dict_vae_block_mlp"][k]
            self.vae_block_mlp.load_state_dict(_vae_block_mlp)

            _unet_block_mlp = self.unet_block_mlp.state_dict()
            for k in sd["state_dict_unet_block_mlp"]:
                _unet_block_mlp[k] = sd["state_dict_unet_block_mlp"][k]
            self.unet_block_mlp.load_state_dict(_unet_block_mlp)

            _vae_fuse_mlp = self.vae_fuse_mlp.state_dict()
            for k in sd["state_dict_vae_fuse_mlp"]:
                _vae_fuse_mlp[k] = sd["state_dict_vae_fuse_mlp"][k]
            self.vae_fuse_mlp.load_state_dict(_vae_fuse_mlp)

            _unet_fuse_mlp = self.unet_fuse_mlp.state_dict()
            for k in sd["state_dict_unet_fuse_mlp"]:
                _unet_fuse_mlp[k] = sd["state_dict_unet_fuse_mlp"][k]
            self.unet_fuse_mlp.load_state_dict(_unet_fuse_mlp)

            self.W = nn.Parameter(sd["w"], requires_grad=False)

            embeddings_state_dict = sd["state_embeddings"]
            self.vae_block_embeddings.load_state_dict(embeddings_state_dict['state_dict_vae_block'])
            self.unet_block_embeddings.load_state_dict(embeddings_state_dict['state_dict_unet_block'])

            count = 0
            for name, module in vae.named_modules():
                if hasattr(module, "lora_A"):
                    print("LoRA inserted in:", name)
                    count += 1

            print("Total LoRA layers:", count)
            for name, param in unet.named_parameters():
                if "up_adapters" in name or "down_adapters" in name or "mid_adapter" in name:
                    print(name, param.abs().mean().item())
        else:
            print("Initializing model with random weights")
            vae_lora_config = LoraConfig(r=lora_rank_vae, init_lora_weights="gaussian",
                                         target_modules=target_modules_vae)
            vae.add_adapter(vae_lora_config, adapter_name="vae_skip")
            unet_lora_config = LoraConfig(r=lora_rank_unet, init_lora_weights="gaussian",
                                          target_modules=target_modules_unet
                                          )
            unet.add_adapter(unet_lora_config)
        self.lora_rank_unet = lora_rank_unet
        self.lora_rank_vae = lora_rank_vae
        self.target_modules_vae = target_modules_vae
        self.target_modules_unet = target_modules_unet

        self.vae_lora_layers = []
        for name, module in vae.named_modules():
            if 'base_layer' in name:
                self.vae_lora_layers.append(name[:-len(".base_layer")])

        for name, module in vae.named_modules():
            if name in self.vae_lora_layers:
                module.forward = my_lora_fwd.__get__(module, module.__class__)

        self.unet_lora_layers = []
        for name, module in unet.named_modules():
            if 'base_layer' in name:
                self.unet_lora_layers.append(name[:-len(".base_layer")])

        for name, module in unet.named_modules():
            if name in self.unet_lora_layers:
                module.forward = my_lora_fwd.__get__(module, module.__class__)

        self.unet_layer_dict = {name: get_layer_number(name) for name in self.unet_lora_layers}

        self.unet, self.vae = unet, vae
        self.timesteps = torch.tensor([999], device="cuda").long()
        self.text_encoder.requires_grad_(False)

    def set_eval(self):
        self.unet.eval()
        self.vae.eval()
        self.vae_de_mlp.eval()
        self.unet_de_mlp.eval()
        self.vae_block_mlp.eval()
        self.unet_block_mlp.eval()
        self.vae_fuse_mlp.eval()
        self.unet_fuse_mlp.eval()

        self.vae_block_embeddings.requires_grad_(False)
        self.unet_block_embeddings.requires_grad_(False)

        self.unet.requires_grad_(False)
        self.vae.requires_grad_(False)

    def set_train(self):
        self.unet.train()
        self.vae.train()
        self.vae_de_mlp.train()
        self.unet_de_mlp.train()
        self.vae_block_mlp.train()
        self.unet_block_mlp.train()
        self.vae_fuse_mlp.train()
        self.unet_fuse_mlp.train()

        self.vae_block_embeddings.requires_grad_(True)
        self.unet_block_embeddings.requires_grad_(True)

        for n, p in self.unet.named_parameters():
            if ("lora" in n
                    or "down_adapters" in n
                    or "mid_adapter" in n
                    or "up_adapters" in n
            ):
                p.requires_grad = True
            else:
                p.requires_grad = False
        self.unet.conv_in.requires_grad_(True)

        # --------- VAE: 训练 lora + adapters ---------
        for n, p in self.vae.named_parameters():
            if ("lora" in n
                    or "encoder.down_adapters" in n
                    or "encoder.mid_adapter" in n
                    or "decoder.up_adapters" in n
                    or "decoder.mid_adapter" in n):
                p.requires_grad = True
            else:
                p.requires_grad = False

    def forward(self, c_t, prompt, high_freq_list, low_freq_list,return_feat=False,use_adapter=True):

        if prompt is not None:
            # encode the text prompt
            caption_tokens = self.tokenizer(prompt, max_length=self.tokenizer.model_max_length,
                                            padding="max_length", truncation=True, return_tensors="pt").input_ids.cuda()
            caption_enc = self.text_encoder(caption_tokens)[0]
        else:
            caption_enc = self.text_encoder(prompt_tokens)[0]
        batch_size = c_t.shape[0]
        deg_score = torch.zeros(batch_size, 2, device=c_t.device)
        # degradation fourier embedding
        deg_proj = deg_score[..., None] * self.W[None, None, :] * 2 * np.pi
        deg_proj = torch.cat([torch.sin(deg_proj), torch.cos(deg_proj)], dim=-1)
        deg_proj = torch.cat([deg_proj[:, 0], deg_proj[:, 1]], dim=-1)

        # degradation mlp forward
        vae_de_c_embed = self.vae_de_mlp(deg_proj)
        unet_de_c_embed = self.unet_de_mlp(deg_proj)

        # block embedding mlp forward
        vae_block_c_embeds = self.vae_block_mlp(self.vae_block_embeddings.weight)
        unet_block_c_embeds = self.unet_block_mlp(self.unet_block_embeddings.weight)
        vae_embeds = self.vae_fuse_mlp(torch.cat([vae_de_c_embed.unsqueeze(1).repeat(1, vae_block_c_embeds.shape[0], 1), \
                                                  vae_block_c_embeds.unsqueeze(0).repeat(vae_de_c_embed.shape[0], 1,
                                                                                         1)], -1))
        unet_embeds = self.unet_fuse_mlp(
            torch.cat([unet_de_c_embed.unsqueeze(1).repeat(1, unet_block_c_embeds.shape[0], 1), \
                       unet_block_c_embeds.unsqueeze(0).repeat(unet_de_c_embed.shape[0], 1, 1)], -1))

        for layer_name, module in self.vae.named_modules():
            if layer_name in self.vae_lora_layers:
                split_name = layer_name.split(".")
                if split_name[1] == 'down_blocks':
                    block_id = int(split_name[2])
                    vae_embed = vae_embeds[:, block_id]
                elif split_name[1] == 'mid_block':
                    vae_embed = vae_embeds[:, -2]
                else:
                    vae_embed = vae_embeds[:, -1]
                module.de_mod = vae_embed.reshape(-1, self.lora_rank_vae, self.lora_rank_vae)

        for layer_name, module in self.unet.named_modules():
            if layer_name in self.unet_lora_layers:
                split_name = layer_name.split(".")

                if split_name[0] == 'down_blocks':
                    block_id = int(split_name[1])
                    unet_embed = unet_embeds[:, block_id]
                elif split_name[0] == 'mid_block':
                    unet_embed = unet_embeds[:, 4]
                elif split_name[0] == 'up_blocks':
                    block_id = int(split_name[1]) + 5
                    unet_embed = unet_embeds[:, block_id]
                else:
                    unet_embed = unet_embeds[:, -1]
                module.de_mod = unet_embed.reshape(-1, self.lora_rank_unet, self.lora_rank_unet)

        encoded_control = self.vae.encode(c_t).latent_dist.sample() * self.vae.config.scaling_factor  # 3G
        if return_feat==True:
            model_pred ,mid_feat = self.unet(encoded_control, self.timesteps, encoder_hidden_states=caption_enc,
                                   high_freq_list=high_freq_list, low_freq_list=low_freq_list, return_feat=return_feat,use_adapter=use_adapter)# 2G
            model_pred = model_pred.sample
        else:
            model_pred = self.unet(encoded_control, self.timesteps, encoder_hidden_states=caption_enc,
                                             high_freq_list=high_freq_list, low_freq_list=low_freq_list,
                                             return_feat=return_feat, use_adapter=use_adapter).sample  # 2G
        x_denoised = self.sched.step(model_pred, self.timesteps, encoded_control, return_dict=True).prev_sample
        output_image = (self.vae.decode(x_denoised / self.vae.config.scaling_factor).sample).clamp(-1, 1)  # 6G

        if return_feat:
            return output_image, mid_feat

        return output_image

    def save_model(self, outf: str):
        """
        Save a checkpoint compatible with __init__(pretrained_path != None) loading logic.
        It saves:
          - UNet trainable params: LoRA + adapters + conv_in (whatever requires_grad=True)
          - VAE trainable params: LoRA + adapters (whatever requires_grad=True)
          - conditioning MLPs + fuse MLPs
          - embeddings
          - W (Fourier embedding weights)
        """

        sd = {}

        # Keep these keys for compatibility with your __init__ loading logic
        sd["unet_lora_target_modules"] = self.target_modules_unet
        sd["vae_lora_target_modules"] = self.target_modules_vae
        sd["rank_unet"] = self.lora_rank_unet
        sd["rank_vae"] = self.lora_rank_vae

        # ---- save trainable params via state_dict keys (more robust) ----
        unet_trainable_keys = {n for n, p in self.unet.named_parameters() if p.requires_grad}
        vae_trainable_keys = {n for n, p in self.vae.named_parameters() if p.requires_grad}

        unet_sd = self.unet.state_dict()
        vae_sd = self.vae.state_dict()

        sd["state_dict_unet"] = {
            k: v.detach().cpu()
            for k, v in unet_sd.items()
            if k in unet_trainable_keys
        }

        sd["state_dict_vae"] = {
            k: v.detach().cpu()
            for k, v in vae_sd.items()
            if k in vae_trainable_keys
        }

        # --- Save the extra conditioning modules you load in __init__ ---
        sd["state_dict_vae_de_mlp"] = {k: v.detach().cpu() for k, v in self.vae_de_mlp.state_dict().items()}
        sd["state_dict_unet_de_mlp"] = {k: v.detach().cpu() for k, v in self.unet_de_mlp.state_dict().items()}
        sd["state_dict_vae_block_mlp"] = {k: v.detach().cpu() for k, v in self.vae_block_mlp.state_dict().items()}
        sd["state_dict_unet_block_mlp"] = {k: v.detach().cpu() for k, v in self.unet_block_mlp.state_dict().items()}
        sd["state_dict_vae_fuse_mlp"] = {k: v.detach().cpu() for k, v in self.vae_fuse_mlp.state_dict().items()}
        sd["state_dict_unet_fuse_mlp"] = {k: v.detach().cpu() for k, v in self.unet_fuse_mlp.state_dict().items()}

        # W: store as cpu tensor
        sd["w"] = self.W.detach().cpu()

        # embeddings
        sd["state_embeddings"] = {
            "state_dict_vae_block": {k: v.detach().cpu() for k, v in self.vae_block_embeddings.state_dict().items()},
            "state_dict_unet_block": {k: v.detach().cpu() for k, v in self.unet_block_embeddings.state_dict().items()},
        }

        torch.save(sd, outf)
