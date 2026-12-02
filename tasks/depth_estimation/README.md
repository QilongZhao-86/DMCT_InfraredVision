# Depth estimation

This folder contains the MonoTher-Depth thermal-depth implementation used for this task. Source, configs, training/evaluation entry points, DINOv2 code, and MS2 list files are organized directly in this folder. Dataset pixels and model weights are not committed into the source tree.

## Checkpoints found locally

Two `best.pt` files were found on the attached F: drive and verified by SHA-256. Their directory names distinguish the NG and pure runs; no evaluation record was available here to establish which is the final paper checkpoint. These are local files, not assets in the public GitHub Release. See [`CHECKPOINTS.md`](CHECKPOINTS.md) for paths, sizes, and hashes.

## Setup and data

The environment file is [`environment.yml`](environment.yml); its machine-specific Conda prefix has been removed. Dataset roots and pretrained model locations must be set for the machine running the code. The source project's instructions and MS2/Vivid references are retained in [`SOURCE_README.md`](SOURCE_README.md).

The folder preserves upstream MonoTher-Depth and DINOv2 components. Check [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md) and the copied licenses before redistribution or commercial use.
