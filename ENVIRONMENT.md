# Environment by task

| Task | Environment files and requirements |
|:--|:--|
| Infrared image enhancement | [`tasks/infrared_image_enhancement/DEAL_PAMI/`](tasks/infrared_image_enhancement/DEAL_PAMI/) uses Python, PyTorch, CUDA, and Accelerate. The supplied archive has no dependency lockfile; install versions compatible with the target GPU environment. |
| Depth estimation | No task-specific environment or source package is included in this checkout. |
| Small-target detection | [`environment.yml`](environment.yml) records the Linux/CUDA package set for the root detector implementation. The host-specific Conda prefix has been removed. |
| Semantic segmentation | No standalone segmentation environment file is included in this checkout. |

For small-target detection, install PyTorch and torchvision builds compatible
with the machine's CUDA driver, then install the remaining packages from the
Conda file. Download the SAM 2.0 Hiera Tiny checkpoint with
`bash scripts/download_sam2_tiny.sh`.

`environment.yml` is a starting point rather than a cross-platform lockfile.
For every reproduced run, record the OS, Python, PyTorch, CUDA, GPU, command
line, split hashes, source hash, and output checkpoint hash.
