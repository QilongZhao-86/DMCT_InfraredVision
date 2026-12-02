# DEAL-PAMI: Infrared Image Enhancement

This module contains the infrared image-enhancement code from the `DEAL_PAMI` archive: training and inference entry points, configs, utility code, and the bundled source dependencies used by the project.

## Layout

| Path | Purpose |
|:--|:--|
| `src/` | Training, inference, and metric evaluation code. |
| `configs/` | Training and test configuration templates. |
| `basicsr/`, `diffusers_adapter/` | Vendored source dependencies; see the parent repository's `THIRD_PARTY_NOTICES.md`. |
| `run_training.sh` | Training launcher. |
| `run_inference.sh` | Inference launcher. |
| `evaluate.sh` | Metric evaluation launcher. |

The archive did not include a dependency lockfile or a complete public dataset package. Install the Python packages required by the imports in `src/` in a Linux environment with a compatible PyTorch, CUDA, and Accelerate setup. The scripts assume they are run from this directory.

## Data and weights

Dataset images, generated degraded images, and pretrained foundation weights are not stored in this Git module. Two task checkpoints are included in the task checkpoint folder and indexed in [`CHECKPOINTS.md`](CHECKPOINTS.md). Place dataset and pretrained files on local storage and provide paths through command-line options or configuration. Do not add private datasets or other large model files.

Training uses `configs/sr.yaml`. Update its `train`, `validation`, and `test` path fields to match the paired low-quality and reference image directories. Model paths are supplied with `--sd_path`, `--de_net_path`, and `--pretrained_path` where applicable. For inference, provide the input directory, output directory, SD-Turbo model, and the S3Diff/HiLo checkpoints explicitly.

The included launch scripts are examples. Set `DEAL_*` environment variables for your environment, then inspect the expanded command before starting a long run.

## Entry points

```bash
# From this directory
bash run_training.sh
bash run_inference.sh
bash evaluate.sh
```

The example scripts accept paths through environment variables. Training and evaluation require data and weights that are supplied separately.

## Provenance

Source was organized from the user-provided `DEAL_PAMI.zip` archive. The original archive is retained outside this repository. The parent repository groups this as the infrared image-enhancement task alongside depth estimation, small-target detection, and semantic segmentation.
