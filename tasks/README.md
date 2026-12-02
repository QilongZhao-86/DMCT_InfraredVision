# Task modules

The repository groups the paper's infrared perception tasks as four peer modules. Task-specific source, configs, and artifact notes live inside their respective folders; shared project documentation and figures remain at the repository root.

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
| Infrared image enhancement | DEAL-PAMI source, configs, launchers, and two task checkpoints are under `infrared_image_enhancement/`; datasets are external. |
| Depth estimation | MonoTher-Depth code, configs, MS2 list files, and a release restore utility are under `depth_estimation/`; two checkpoints are published in the depth Release and inventoried in `depth_estimation/CHECKPOINTS.md`. |
| Small-target detection | Source, dependencies, and fixed manifests are under `small_target_detection/`; detector checkpoints and run records are in the Release. |
| Semantic segmentation | FMB Earth-Adapter task source, configs, launch/evaluation tools, and GPL-3.0 notice are under `semantic_segmentation/`; dataset files remain external and checkpoints are in the Release. |

Each task folder keeps its code, configs, and task notes together. Large datasets, generated outputs, and model files stay out of ordinary Git history; checkpoint manifests identify local files and Release assets.
