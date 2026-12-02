# Depth estimation

This folder contains the MonoTher-Depth thermal-depth implementation used for this task. Source, configs, training/evaluation entry points, DINOv2 code, and MS2 list files are organized directly in this folder. Dataset pixels and model weights are not committed into the source tree.

## Checkpoints

Two `best.pt` files from the NG and pure runs are available in the [Thermal Depth Estimation Checkpoints Release](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/tag/depth-estimation-checkpoints-2026-12-02). Each file is distributed as two parts to meet the GitHub per-asset size limit. Download all four parts and use [`release_support/restore_depth_checkpoints.py`](release_support/restore_depth_checkpoints.py); the script verifies part and reconstructed-file SHA-256 values. See [`CHECKPOINTS.md`](CHECKPOINTS.md) and [`release_support/README.md`](release_support/README.md) for inventory and instructions.

The run-directory labels distinguish the NG and pure checkpoints. No run-level evaluation is available here to identify either as the final paper-selected checkpoint.

## Setup and data

The environment file is [`environment.yml`](environment.yml); its machine-specific Conda prefix has been removed. Dataset roots and pretrained model locations must be set for the machine running the code. The source project's instructions and MS2/Vivid references are retained in [`SOURCE_README.md`](SOURCE_README.md).

The folder preserves upstream MonoTher-Depth and DINOv2 components. Check [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md) and the copied licenses before redistribution or commercial use.
