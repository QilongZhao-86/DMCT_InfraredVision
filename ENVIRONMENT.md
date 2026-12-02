# Environment by task

| Task | Environment files and requirements |
|:--|:--|
| Infrared image enhancement | [`tasks/infrared_image_enhancement/DEAL_PAMI/`](tasks/infrared_image_enhancement/DEAL_PAMI/) uses Python, PyTorch, CUDA, and Accelerate. The supplied archive has no dependency lockfile; install versions compatible with the target GPU environment. |
| Depth estimation | [`tasks/depth_estimation/code/environment.yml`](tasks/depth_estimation/code/environment.yml) records the MonoTher-Depth environment. Its machine-specific Conda prefix has been removed; resolve packages for your platform and CUDA stack. |
| Small-target detection | [`tasks/small_target_detection/code/environment.yml`](tasks/small_target_detection/code/environment.yml) records the Linux/CUDA package set for the detector implementation. |
| Semantic segmentation | [`tasks/semantic_segmentation/code/environment.yml`](tasks/semantic_segmentation/code/environment.yml) records the Earth-Adapter/MMseg environment. Its machine-specific Conda prefix has been removed; resolve packages for your platform and CUDA stack. |

For small-target detection, install PyTorch and torchvision builds compatible
with the machine's CUDA driver, then install the remaining packages from the
task Conda file. Download the SAM 2.0 Hiera Tiny checkpoint with
`bash tasks/small_target_detection/code/scripts/download_sam2_tiny.sh`.

The task environment YAML files are starting points rather than cross-platform lockfiles.
For every reproduced run, record the OS, Python, PyTorch, CUDA, GPU, command
line, split hashes, source hash, and output checkpoint hash.
