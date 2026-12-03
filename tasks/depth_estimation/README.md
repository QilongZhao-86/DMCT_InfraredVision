# Depth estimation

This folder contains the MonoTher-Depth thermal-depth implementation used for this task. Source, configs, training/evaluation entry points, DINOv2 code, and MS2 list files are organized directly in this folder. Dataset pixels and model weights are not committed into the source tree.

## Checkpoints

Two `best.pt` files from the NG and pure runs are inventoried in [`CHECKPOINTS.md`](CHECKPOINTS.md). Their four-part Release package and verified restore script are prepared in [`release_support/`](release_support/), but the public Release is not yet available.

The run-directory labels distinguish the NG and pure checkpoints. No run-level evaluation is available here to identify either as the final paper-selected checkpoint.

## Setup and data

The environment file is [`environment.yml`](environment.yml); its machine-specific Conda prefix has been removed. Dataset roots and pretrained model locations must be set for the machine running the code. The source project's instructions and MS2/Vivid references are retained in [`SOURCE_README.md`](SOURCE_README.md).

The folder preserves upstream MonoTher-Depth and DINOv2 components. Check [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md) and the copied licenses before redistribution or commercial use.
