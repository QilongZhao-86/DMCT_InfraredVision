import os
import sys
import time
import argparse
import wandb
from torch.utils.data import DataLoader, random_split

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm.auto import tqdm
from torch import autograd
from accelerate.utils import DistributedDataParallelKwargs

from accelerate import Accelerator
from accelerate.utils import set_seed

from omegaconf import OmegaConf

# ----------------- 你原工程里的模块 -----------------
from utils_local.utility import pre_process, ssim
from model_NG import NG as NGModel            # NG 网络（已整合退化函数的版本）
from de_net import DEResNet                  # 退化估计网络
from s3diff_adapter import S3Diff            # S3Diff 主网 (作为新的 NE)
from freq_decompose import HighLowPyramid   # 高频/低频金字塔
from my_utils.training_utils_adapter import parse_args_paired_training, PairedDataset, degradation_proc

import lpips
import vision_aided_loss


def get_adapter_params_from_s3diff(net_sr):
    # 兼容 DDP / FSDP / 普通 nn.Module
    sr = net_sr.module if hasattr(net_sr, "module") else net_sr

    unet_adapter_params = [
        p for n, p in sr.unet.named_parameters()
        if ("down_adapters" in n or "mid_adapter" in n or "up_adapters" in n)
    ]
    vae_adapter_params = [
        p for n, p in sr.vae.named_parameters()
        if (
            "encoder.down_adapters" in n
            or "encoder.mid_adapter" in n
            or "decoder.up_adapters" in n
            or "decoder.mid_adapter" in n
        )
    ]
    return unet_adapter_params + vae_adapter_params


def _sqnorm(tensors):
    s = 0.0
    for t in tensors:
        if t is None:
            continue
        s = s + t.detach().pow(2).sum()
    return s

@torch.no_grad()
def _perturb_params(params, vecs, scale: float):
    for p, v in zip(params, vecs):
        p.add_(scale * v)

def one_step_scale_penalty_fd_params(
    accelerator,
    x_params, y_params,
    opt_x, opt_y,
    batch_train, batch_val,
    L_train, L_val,
    beta=1.0, delta=1e-12, tau0=1e-3,
    clip_grad_norm=None,
):
    # 0) 清梯度
    opt_x.zero_grad(set_to_none=True)
    opt_y.zero_grad(set_to_none=True)

    # 1) g(train), v = ∇_y g, h = ||v||^2
    g = L_train(batch_train)
    v = autograd.grad(g, y_params, create_graph=False, retain_graph=False, allow_unused=False)
    h = sum((vi ** 2).sum() for vi in v)

    # 2) f(val), ∇f
    # f = L_val(batch_val)
    # grad_f_x = autograd.grad(f, x_params, create_graph=False, retain_graph=False, allow_unused=False)
    # grad_f_y = autograd.grad(f, y_params, create_graph=False, retain_graph=False, allow_unused=False)
    f = L_val(batch_val)
    nx = len(x_params)
    grads_f = autograd.grad(
        f, x_params + y_params,
        create_graph=False, retain_graph=False,
        allow_unused=False,
    )
    grad_f_x = grads_f[:nx]
    grad_f_y = grads_f[nx:]

    # 3) 中心差分近似 ∇h
    v_norm = torch.sqrt(_sqnorm(v) + 1e-30)
    tau = float(tau0 / (v_norm + 1.0))

    with torch.no_grad():
        _perturb_params(y_params, v, +tau)
    # g_plus = L_train(batch_train)
    # gy_plus = autograd.grad(g_plus, y_params, create_graph=False, retain_graph=False, allow_unused=False)
    # gx_plus = autograd.grad(g_plus, x_params, create_graph=False, retain_graph=False, allow_unused=False)
    g_plus = L_train(batch_train)
    grads_plus = autograd.grad(
        g_plus, x_params + y_params,
        create_graph=False, retain_graph=False,
        allow_unused=False,
    )
    gx_plus = grads_plus[:nx]
    gy_plus = grads_plus[nx:]

    with torch.no_grad():
        _perturb_params(y_params, v, -2.0 * tau)
    # g_minus = L_train(batch_train)
    # gy_minus = autograd.grad(g_minus, y_params, create_graph=False, retain_graph=False, allow_unused=False)
    # gx_minus = autograd.grad(g_minus, x_params, create_graph=False, retain_graph=False, allow_unused=False)
    g_minus = L_train(batch_train)
    grads_minus = autograd.grad(
        g_minus, x_params + y_params,
        create_graph=False, retain_graph=False,
        allow_unused=False,
    )
    gx_minus = grads_minus[:nx]
    gy_minus = grads_minus[nx:]

    with torch.no_grad():
        _perturb_params(y_params, v, +tau)

    hvp_yy = [(gp - gm) / (2.0 * tau) for gp, gm in zip(gy_plus, gy_minus)]
    hvp_xy = [(gp - gm) / (2.0 * tau) for gp, gm in zip(gx_plus, gx_minus)]
    grad_h_x = [2.0 * t for t in hvp_xy]
    grad_h_y = [2.0 * t for t in hvp_yy]

    # 4) theta
    norm_f2 = _sqnorm(grad_f_x) + _sqnorm(grad_f_y)
    norm_h2 = _sqnorm(grad_h_x) + _sqnorm(grad_h_y)
    theta = float(beta * norm_f2 / (norm_h2 + delta))

    # 5) 写 grad
    for p, gf, gh in zip(x_params, grad_f_x, grad_h_x):
        p.grad = (gf.detach() + theta * gh.detach())
    for p, gf, gh in zip(y_params, grad_f_y, grad_h_y):
        p.grad = (gf.detach() + theta * gh.detach())

    # —— DDP: 手动 all-reduce mean（关键！）
    if accelerator.num_processes > 1:
        for p in list(x_params) + list(y_params):
            if p.grad is not None:
                p.grad = accelerator.reduce(p.grad, reduction="mean")

    if clip_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(x_params, clip_grad_norm)
        torch.nn.utils.clip_grad_norm_(y_params, clip_grad_norm)

    opt_x.step()
    opt_y.step()

    return {
        "loss_val_f": float(f.detach().cpu()),
        "loss_train_g": float(g.detach().cpu()),
        "kkt_res_h": float(h.detach().cpu()),
        "theta_bal": theta,
        "tau_fd": tau,
        "norm_f2": float(norm_f2.detach().cpu()),
        "norm_h2": float(norm_h2.detach().cpu()),
    }
    
def parse_hilo_sizes(hilo_sizes_str):
    """
    把 '32,32;16,16;8,8;...' 解析成 ((32,32),(16,16),(8,8),...)
    """
    sizes = []
    for pair in hilo_sizes_str.split(";"):
        h, w = pair.split(",")
        sizes.append((int(h), int(w)))
    return tuple(sizes)


def build_s3diff_param_groups(net_sr, hilo_pyr_train):
    layers_to_opt = []
    layers_to_opt += list(net_sr.vae_block_embeddings.parameters()) + list(
        net_sr.unet_block_embeddings.parameters()
    )
    layers_to_opt += (
        list(net_sr.vae_de_mlp.parameters())
        + list(net_sr.unet_de_mlp.parameters())
        + list(net_sr.vae_block_mlp.parameters())
        + list(net_sr.unet_block_mlp.parameters())
        + list(net_sr.vae_fuse_mlp.parameters())
        + list(net_sr.unet_fuse_mlp.parameters())
    )

    # HighLowPyramid 参数也参与训练
    layers_to_opt += list(hilo_pyr_train.parameters())

    # UNet 里的 LoRA 参数
    for n, p in net_sr.unet.named_parameters():
        if "lora" in n:
            assert p.requires_grad
            layers_to_opt.append(p)
    # UNet conv_in
    layers_to_opt += list(net_sr.unet.conv_in.parameters())

    # VAE 里的 LoRA 参数
    for n, p in net_sr.vae.named_parameters():
        if "lora" in n:
            assert p.requires_grad
            layers_to_opt.append(p)

    # UNet adapters
    unet_adapter_params = [
        p
        for n, p in net_sr.unet.named_parameters()
        if ("down_adapters" in n or "mid_adapter" in n or "up_adapters" in n)
    ]
    layers_to_opt += unet_adapter_params

    # VAE adapters
    vae_adapter_params = [
        p
        for n, p in net_sr.vae.named_parameters()
        if (
            "encoder.down_adapters" in n
            or "encoder.mid_adapter" in n
            or "decoder.up_adapters" in n
            or "decoder.mid_adapter" in n
        )
    ]
    layers_to_opt += vae_adapter_params

    return layers_to_opt

def sr_total_loss_on_batch(
    img_batch,
    net_ng, net_de, net_sr, net_disc, net_lpips,
    hilo_pyr, pos_prompt,
    lambda_l2, lambda_lpips, lambda_gan,
):
    # NG 输出不参与 bilevel（你原本就是 detach）
    lq = net_ng(img_batch).detach()

    # with torch.no_grad():
    #     deg_score = net_de(lq)

    low_list, high_list = hilo_pyr(lq)  # 这里需要对 hilo_pyr 求导（net_x）

    prompts = [pos_prompt] * img_batch.size(0)
    hq = net_sr(
        lq, prompts,
        high_freq_list=high_list,
        low_freq_list=low_list,
    )

    l2 = F.mse_loss(hq.float(), img_batch.float(), reduction="mean") * lambda_l2
    lp = net_lpips(hq.float(), img_batch.float()).mean() * lambda_lpips

    # 判别器参数冻结，但允许梯度通过输入 hq 回到 SR/adapter/hilo
    for p in net_disc.parameters():
        p.requires_grad_(False)
    lossG = net_disc(hq, for_G=True).mean() * lambda_gan
    for p in net_disc.parameters():
        p.requires_grad_(True)

    return l2 + lp + lossG


def main(args):

    config = OmegaConf.load(args.base_config)

    # ----------------- Accelerator 初始化 -----------------
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=None,  # 如需 W&B，可改成 "wandb" 并在外面 init
        kwargs_handlers=[ddp_kwargs]
    )

    if accelerator.is_main_process:
    # 你可以按需改 project / name / group
        accelerator.init_trackers(
            project_name="s3diff",
        )
    accelerator.wait_for_everyone()

    if args.seed is not None:
        set_seed(args.seed)

    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    # ----------------- 路径 & 三阶段划分 -----------------
    pt_path = os.path.join(args.output_dir, "checkpoint", "ne")
    os.makedirs(pt_path, exist_ok=True)

    # 新增：val 图片保存根目录
    val_root = os.path.join(args.output_dir, "val")
    os.makedirs(val_root, exist_ok=True)

    num_epoch = config.epoch
    start_epo = int(num_epoch * args.start_ratio)
    end_epo = int(num_epoch * args.end_ratio)

    accelerator.print(f"EPOCHS: {num_epoch}, NG train from epoch {start_epo} to {end_epo}")

    # ----------------- DataLoader -----------------
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = pre_process(
        config.train.gt_path,
        transform,
        resize_to=(config.train.crop_size, config.train.crop_size),
    )
    train_size = int( len(dataset))
    val_size = len(dataset) - train_size

    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size], generator=generator
    )

    dataloader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.dataloader_num_workers,
        pin_memory=True,
    )

    # ----------------- 构建 NG / DE / SR / HiLo -----------------
    ng_types = [s.strip() for s in config.degradation.ng_types]
    net_ng = NGModel(ng_types)

    net_de = DEResNet(num_in_ch=3, num_degradation=2)
    net_de.load_model(args.de_net_path)
    net_de.eval()

    net_sr = S3Diff(
        lora_rank_unet=args.lora_rank_unet,
        lora_rank_vae=args.lora_rank_vae,
        sd_path=args.sd_path,
        pretrained_path=args.pretrained_path,
    )
    net_sr.set_train()

    hilo_sizes = parse_hilo_sizes(args.hilo_sizes)
    hilo_pyr_train = HighLowPyramid(radius=2, sizes=hilo_sizes)
    hilo_pyr_val = HighLowPyramid(radius=2, sizes=hilo_sizes)
    # if "hilo_state_dict" in ckpt:
    #     hilo_pyr_val.load_state_dict(ckpt["hilo_state_dict"], strict=True)
    #     hilo_pyr_train.load_state_dict(ckpt["hilo_state_dict"], strict=True)
    #
    # else:
    #     hilo_pyr_val.load_state_dict(ckpt, strict=True)
    #     hilo_pyr_train.load_state_dict(ckpt, strict=True)


    # ----------------- LPIPS 网络 -----------------
    net_lpips = lpips.LPIPS(net="vgg")
    net_lpips.eval()
    net_lpips.requires_grad_(False)

    # ----------------- 判别器 (VAGAN) -----------------
    if args.gan_disc_type == "vagan":
        net_disc = vision_aided_loss.Discriminator(
            cv_type="dino",
            output_type="conv_multi_level",
            loss_type=args.gan_loss_type,
            device="cuda",  # 会被 accelerator.prepare 覆盖
        )
    else:
        raise NotImplementedError(f"Discriminator type {args.gan_disc_type} not implemented")

    net_disc.requires_grad_(True)
    # 不训练 CV backbone
    net_disc.cv_ensemble.requires_grad_(False)
    net_disc.train()

    # ----------------- 优化器：SR(+HiLo) / NG / 判别器 -----------------
    # layers_to_opt_sr = build_s3diff_param_groups(net_sr, hilo_pyr_train)
    adapter_params = get_adapter_params_from_s3diff(net_sr)

    layers_to_opt_sr_all = build_s3diff_param_groups(net_sr, hilo_pyr_train)

    adapter_param_ids = {id(p) for p in adapter_params}
    hilo_param_ids = {id(p) for p in hilo_pyr_train.parameters()}

    base_sr_params = [p for p in layers_to_opt_sr_all if id(p) not in adapter_param_ids and id(p) not in hilo_param_ids]


    # optimizer_sr = optim.AdamW(
    #     layers_to_opt_sr,
    #     lr=args.lr_sr,
    #     betas=(args.adam_beta1, args.adam_beta2),
    #     weight_decay=args.adam_weight_decay,
    #     eps=args.adam_epsilon,
    # )
    optimizer_sr = optim.AdamW(base_sr_params, lr=args.lr_sr, betas=(args.adam_beta1, args.adam_beta2),
                           weight_decay=args.adam_weight_decay, eps=args.adam_epsilon)

    optimizer_adapter = optim.AdamW(adapter_params, lr=args.lr_sr, betas=(args.adam_beta1, args.adam_beta2),
                                    weight_decay=args.adam_weight_decay, eps=args.adam_epsilon)

    optimizer_hilo = optim.AdamW(hilo_pyr_train.parameters(), lr=args.lr_sr, betas=(args.adam_beta1, args.adam_beta2),
                                 weight_decay=args.adam_weight_decay, eps=args.adam_epsilon)


    optimizer_ng = optim.AdamW(
        net_ng.parameters(),
        lr=args.lr_ng,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    optimizer_disc = optim.AdamW(
        net_disc.parameters(),
        lr=args.lr_sr,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    L1_loss = nn.L1Loss()

    # ----------------- Accelerator.prepare -----------------
    (
        net_ng,
        net_sr,
        net_de,
        net_disc,
        hilo_pyr_train,
        hilo_pyr_val,
        net_lpips,
        optimizer_sr,
        optimizer_adapter,
        optimizer_hilo,
        optimizer_ng,
        optimizer_disc,
        dataloader,
    ) = accelerator.prepare(
        net_ng,
        net_sr,
        net_de,
        net_disc,
        hilo_pyr_train,
        hilo_pyr_val,
        net_lpips,
        optimizer_sr,
        optimizer_adapter,
        optimizer_hilo,
        optimizer_ng,
        optimizer_disc,
        dataloader,
    )

    adapter_params = get_adapter_params_from_s3diff(net_sr)


    count = len(dataset)
    iter_per_epo = int(count / args.train_batch_size)
    accelerator.print(f"Dataset size: {count}")
    accelerator.print("Start training...")

    total_steps = num_epoch * iter_per_epo
    progress_bar = tqdm(
        range(total_steps),
        disable=True,
        desc="Training steps",
    )
    global_step = 0

    to_pil = transforms.ToPILImage()

    def save_checkpoint(tag: str):
        ckpt_dir = os.path.join(args.output_dir, "checkpoint", "final")
        os.makedirs(ckpt_dir, exist_ok=True)

        # Save SR using S3Diff.save_model()
        sr_path = os.path.join(ckpt_dir, f"s3diff_{tag}.pth")
        accelerator.unwrap_model(net_sr).save_model(sr_path)

        # Keep saving HiLo separately (still needed because HiLo is outside S3Diff)
        hilo_path = os.path.join(ckpt_dir, f"hilo_{tag}.pth")
        torch.save(
            {"hilo_state_dict": accelerator.unwrap_model(hilo_pyr_train).state_dict()},
            hilo_path
        )

        accelerator.print(f"[SAVE] S3Diff ckpt -> {sr_path}")
        accelerator.print(f"[SAVE] HiLo  ckpt -> {hilo_path}")


    # ----------------- 训练循环 -----------------
    for epoch in range(int(num_epoch)):
        net_sr.train()
        net_ng.train()
        net_disc.train()

        optimizer_sr.zero_grad(set_to_none=True)
        optimizer_disc.zero_grad(set_to_none=True)
        optimizer_ng.zero_grad(set_to_none=True)


        prev_img = None
        accum_steps = args.gradient_accumulation_steps

        for iteration, img in enumerate(dataloader):
            step_start = time.time()
            img = img.to(accelerator.device)

            is_bilevel_step = ((iteration + 1) % accum_steps == 0) 
            if (prev_img is not None) and is_bilevel_step:
                # 定义 g / f（闭包里捕获当前网络与超参）
                def L_train_fn(batch_train):
                    return sr_total_loss_on_batch(
                        batch_train,
                        net_ng=net_ng, net_de=net_de, net_sr=net_sr,
                        net_disc=net_disc, net_lpips=net_lpips,
                        hilo_pyr=hilo_pyr_train,
                        pos_prompt=args.pos_prompt,
                        lambda_l2=args.lambda_l2,
                        lambda_lpips=args.lambda_lpips,
                        lambda_gan=args.lambda_gan,
                    )

                def L_val_fn(batch_val):
                    return sr_total_loss_on_batch(
                        batch_val,
                        net_ng=net_ng, net_de=net_de, net_sr=net_sr,
                        net_disc=net_disc, net_lpips=net_lpips,
                        hilo_pyr=hilo_pyr_train,
                        pos_prompt=args.pos_prompt,
                        lambda_l2=args.lambda_l2,
                        lambda_lpips=args.lambda_lpips,
                        lambda_gan=args.lambda_gan,
                    )

                bilevel_info = one_step_scale_penalty_fd_params(
                    accelerator=accelerator,
                    x_params=[p for p in hilo_pyr_train.parameters() if p.requires_grad],
                    y_params=[p for p in adapter_params if p.requires_grad],
                    opt_x=optimizer_hilo,
                    opt_y=optimizer_adapter,
                    batch_train=img,
                    batch_val=prev_img,
                    L_train=L_train_fn,
                    L_val=L_val_fn,
                    beta=1.0, delta=1e-12, tau0=1e-3,
                    clip_grad_norm=args.max_grad_norm,
                )

                if accelerator.is_main_process:
                    accelerator.log({f"bilevel/{k}": v for k, v in bilevel_info.items()}, step=global_step)

            with accelerator.accumulate(net_sr, net_ng, net_disc):

                # ===== bilevel step: 只有当有 prev batch 且到达 sync step 时才做（否则太贵）=====
                # -------------------- 1) NG 生成退化图 --------------------
                t_ng_start = time.time()
                lq = net_ng(img)  # low-quality
                t_ng = time.time() - t_ng_start

                # -------------------- 2) DE 推理 --------------------
                t_de_start = time.time()
                # with torch.no_grad():
                #     deg_score = net_de(lq.detach())
                t_de = time.time() - t_de_start

                # -------------------- 3) 高频/低频金字塔 --------------------
                t_hilo_start = time.time()

                for p in hilo_pyr_train.parameters(): 
                    p.requires_grad_(False)
                for p in adapter_params:
                    p.requires_grad_(False)

                low_freq_list, high_freq_list = hilo_pyr_train(lq.detach())
                t_hilo = time.time() - t_hilo_start

                # -------------------- 4) SR 前向（生成 HQ） --------------------
                t_sr_start = time.time()
                hq = net_sr(
                    lq.detach(),
                    # deg_score,
                    [args.pos_prompt] * img.size(0),
                    high_freq_list=high_freq_list,
                    low_freq_list=low_freq_list,
                )
                t_sr = time.time() - t_sr_start

                # -------------------- 5) SR 的 L2 + LPIPS + GAN (Generator) --------------------
                t_backward_start = time.time()

                ne_l2_loss = F.mse_loss(hq.float(), img.float(), reduction="mean") * args.lambda_l2
                ne_lpips_loss = net_lpips(hq.float(), img.float()).mean() * args.lambda_lpips
                ne_recon_loss = ne_l2_loss + ne_lpips_loss

                # 冻结判别器参数，避免 Generator loss 反传进 D（省显存也更干净）
                for p in net_disc.parameters():
                    p.requires_grad_(False)
                lossG = net_disc(hq, for_G=True).mean() * args.lambda_gan
                for p in net_disc.parameters():
                    p.requires_grad_(True)

                ne_total_loss = ne_recon_loss + lossG

                accelerator.backward(ne_total_loss)

                if accelerator.sync_gradients:
                    # accelerator.clip_grad_norm_(layers_to_opt_sr, args.max_grad_norm)
                    accelerator.clip_grad_norm_(base_sr_params, args.max_grad_norm)
                    optimizer_sr.step()
                    optimizer_sr.zero_grad(set_to_none=True)
                
                for p in hilo_pyr_train.parameters(): 
                    p.requires_grad_(True)
                for p in adapter_params:
                    p.requires_grad_(True)

                t_backward = time.time() - t_backward_start

                # -------------------- 5.1) 判别器更新 (合并 real+fake 一次更新) --------------------
                lossD_real = net_disc(img.detach(), for_real=True).mean() * args.lambda_gan
                lossD_fake = net_disc(hq.detach(), for_real=False).mean() * args.lambda_gan
                lossD = lossD_real + lossD_fake

                accelerator.backward(lossD)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(net_disc.parameters(), args.max_grad_norm)
                    optimizer_disc.step()
                    optimizer_disc.zero_grad(set_to_none=True)

                # -------------------- 6) NG 对抗训练（如果在中间阶段） --------------------
                if start_epo < epoch < end_epo:
                    t_ng_adv_start = time.time()

                    lq_detached = lq  # 允许梯度回到 NG

                    ng_ssim_loss = ssim(img, lq_detached) * args.ssim_weight
                    ng_l1_loss = -L1_loss(img, lq_detached) * args.l1_weight
                    ng_loss = (ng_ssim_loss + ng_l1_loss) * 0.45 - ne_recon_loss.detach() * 0.55

                    accelerator.backward(ng_loss)

                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(net_ng.parameters(), args.max_grad_norm)
                        optimizer_ng.step()
                        optimizer_ng.zero_grad(set_to_none=True)

                    t_ng_adv = time.time() - t_ng_adv_start
                else:
                    ng_loss = torch.tensor(0.0, device=accelerator.device)
                    t_ng_adv = 0.0


            # ----------------- 统计 & 日志 -----------------
            t_iter = time.time() - step_start
            global_step += 1
            progress_bar.update(1)

            if accelerator.is_main_process:
                accelerator.log(
                   {
                       "time/ng": t_ng,
                       "time/de": t_de,
                       "time/hilo": t_hilo,
                       "time/sr": t_sr,
                       "time/backward": t_backward,
                       "loss/ne_recon": ne_recon_loss.detach().float().item(),
                       "loss/ne_l2": ne_l2_loss.detach().float().item(),
                       "loss/ne_lpips": ne_lpips_loss.detach().float().item(),
                       "loss/lossG": lossG.detach().float().item(),
                       "loss/lossD": lossD.detach().float().item(),
                       "loss/ng_loss": ng_loss.detach().float().item(),
                       "epoch": epoch + 1,
                       "iter": iteration + 1,
                   },
                   step=global_step,
                )

            # -------------------- 在线“验证”并保存中间图片 --------------------
            if global_step % args.eval_freq == 0:
                # 所有 rank 都要 forward，避免 DDP 卡死
                with torch.no_grad():
                    lq_vis = net_ng(img)
                    # deg_score_vis = net_de(lq_vis.detach())
                    low_f_vis, high_f_vis = hilo_pyr_val(lq_vis.detach())
                    pos_tag_prompt_vis = [args.pos_prompt for _ in range(lq_vis.size(0))]

                    hq_vis = accelerator.unwrap_model(net_sr)(
                        lq_vis.detach(),
                        # deg_score_vis,
                        pos_tag_prompt_vis,
                        high_freq_list=high_f_vis,
                        low_freq_list=low_f_vis,
                    )

                if accelerator.is_main_process:
                    xs = lq_vis.cpu().detach().clamp(0.0, 1.0)
                    xp = hq_vis.cpu().detach().clamp(0.0, 1.0)
                    xt = img.cpu().detach().clamp(0.0, 1.0)

                    B_vis = xs.size(0)
                    max_save = min(B_vis, 4)

                    step_dir = os.path.join(val_root, str(global_step))
                    os.makedirs(step_dir, exist_ok=True)

                    t_val_start = time.time()
                    for i in range(max_save):
                        combined = torch.cat([xs[i : i + 1], xp[i : i + 1], xt[i : i + 1]], dim=3)
                        output_pil = to_pil(combined[0])
                        outf = os.path.join(step_dir, f"val_{i}.png")
                        output_pil.save(outf)
                    t_val = time.time() - t_val_start

                    # print(f"[VAL] step {global_step} save {max_save} images, time: {t_val:.3f}s", flush=True)

                if accelerator.is_main_process:

                    save_checkpoint(tag=f"step_{global_step:07d}")
            
            prev_img = img.detach()

                


if __name__ == "__main__":
    args = parse_args_paired_training()
    main(args)
