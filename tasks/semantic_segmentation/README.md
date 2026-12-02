# Semantic segmentation

This folder contains the FMB infrared semantic-segmentation implementation files recovered from the project source. Earth-Adapter extensions, FMB configs, and training/evaluation utilities are organized directly in this folder. The copied upstream GPL-3.0 license is [`LICENSE.txt`](LICENSE.txt). FMB images and split manifests are not included; available checkpoints and recorded metrics are listed in [`MODEL_CHECKPOINTS.md`](../../MODEL_CHECKPOINTS.md) and the GitHub Release.

The main config is [`configs/SS/dinov2/earth_adapter/ir_config.py`](configs/SS/dinov2/earth_adapter/ir_config.py). Dataset root, pretrained DINOv2 weights, and output directory must be configured for the local machine; see [`UPSTREAM_README.md`](UPSTREAM_README.md) for dependencies and launch instructions.
