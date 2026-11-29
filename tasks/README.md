# Task modules

The repository groups the paper's infrared perception tasks as peer modules. Existing root-level implementations stay where they are; task-specific projects live under this directory.

| Task | Code and records |
|:--|:--|
| Infrared image enhancement | [`infrared_image_enhancement/`](infrared_image_enhancement/) |
| Depth estimation | [`depth_estimation/`](depth_estimation/) |
| Small-target detection | [`small_target_detection/`](small_target_detection/) |
| Semantic segmentation | [`semantic_segmentation/`](semantic_segmentation/) |

Each task should document its own datasets, environment, checkpoints, and entry points. Keep large datasets, generated outputs, and model files out of Git unless a release explicitly packages them.
