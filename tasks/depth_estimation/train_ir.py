import os
import random
import numpy as np
import torch

from zoedepth.utils.config import get_config
from zoedepth.data.ms2thermal_ir import MS2DataLoader
from zoedepth.models.zoedepth_rgbt.zoedepth_extra_ir import ZoeDepthExtraIR
from zoedepth.trainers.nir_trainer import NIRTrainer


def fix_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def build_config():
    config = get_config("zoedepth_rgbt", "train", "ms2thermal")

    config["distributed"] = False
    config["batch_size"] = 2
    config["workers"] = 12
    data_root = os.environ.get("MS2_DATA_ROOT", "./data/ms2thermal")
    config["data_path"] = data_root
    config["split_path"] = os.environ.get("MS2_SPLIT_ROOT", data_root)
    config["modality"] = "td"
    config["epochs"] = 40
    config["lr"] = 1e-3
    config["min_lr"] = 1e-6
    config["weight_decay"] = 1e-2
    config["scheduler"] = "cosine"
    config["clip_grad"] = 1.0
    config["use_amp"] = True
    config["seed"] = 43
    config["print_every"] = 20
    config["w_si"] = 1.0
    config["w_grad"] = 0.1
    config["w_depth_smooth"] = 0.0

    # =========================
    # Degrade config
    # =========================
    config["train_enable_degrade"] = True
    config["train_degrade_gamma"] = 0.6
    config["train_degrade_blend"] = (0.6, 0.4)
    config["train_degrade_ops"] = [
        "StripedNoise",
        "DownUpSample",
        "GaussianNoise",
        "GaussianBlur",
    ]
    config["train_degrade_always_include"] = []
    config["train_degrade_num_ops"] = None
    config["train_degrade_random_order"] = False
    config["save_dir"] = os.environ.get("DEPTH_SAVE_DIR", "./outputs/depth-ng")
    os.makedirs(config["save_dir"], exist_ok=True)
    return config


def build_model():
    model = ZoeDepthExtraIR.build(
        train_midas=False,
        freeze_midas_bn=True,
        img_size=[384, 384],
        pretrained_resource=os.environ.get(
            "DEPTH_PRETRAINED_CKPT",
            "./checkpoints/ZoeDepthDualv1_05-Aug_17-28-23b9f4b49f50_latest.pt",
        ),
    )
    return model


def main():
    config = build_config()
    fix_random_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    print("[Config] train_enable_degrade:", config["train_enable_degrade"])
    print("[Config] train_degrade_gamma:", config["train_degrade_gamma"])
    print("[Config] train_degrade_blend:", config["train_degrade_blend"])
    print("[Config] train_degrade_ops:", config["train_degrade_ops"])

    train_loader = MS2DataLoader(config=config, mode="train", modality="td").data
    val_loader = MS2DataLoader(config=config, mode="online_eval", modality="td").data

    batch = next(iter(train_loader))
    print("[Sanity Check]")
    print("image_path:", batch["image_path"])
    print("depth_path:", batch["depth_path"])
    print("image shape:", batch["image"].shape)
    print("depth shape:", batch["depth"].shape)
    print("mask shape:", batch["mask"].shape)

    model = build_model()
    model = model.to(device)

    trainer = NIRTrainer(
        config=config,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )

    trainer.train()


if __name__ == "__main__":
    main()
