# Task modules

The repository groups the paper's infrared perception tasks as peer modules. Existing root-level implementations stay where they are; task-specific projects live under this directory.

## Task pages

| Task | Code and records |
|:--|:--|
| Infrared image enhancement | [`infrared_image_enhancement/`](infrared_image_enhancement/) |
| Depth estimation | [`depth_estimation/`](depth_estimation/) |
| Small-target detection | [`small_target_detection/`](small_target_detection/) |
| Semantic segmentation | [`semantic_segmentation/`](semantic_segmentation/) |

## Artifact map

| Task | Source and artifact scope |
|:--|:--|
| Infrared image enhancement | DEAL-PAMI code and launchers are included; datasets and model weights are supplied separately. |
| Depth estimation | Qualitative examples are included; standalone source, data, and checkpoints are not in this checkout. |
| Small-target detection | Source, dataset adapters, fixed split manifests, run records, and detector checkpoints are available across the repository and Release. |
| Semantic segmentation | FMB results and checkpoints are available; dataset, split manifests, and standalone source are not in this checkout. |

Each task page links to its code or result records. Keep large datasets, generated outputs, and model files out of Git unless a Release explicitly packages them.
