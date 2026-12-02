# Third-party notices

Third-party code is kept with the task module that uses it. The four task
entry points and artifact scope are summarized in [`tasks/README.md`](tasks/README.md).

- **SAM 2 code and model interface:** parts of `tasks/small_target_detection/code/infrared_model/` derive from Meta's
  SAM 2 source. SAM 2 is distributed under Apache License 2.0. See the
  [official SAM 2 repository and license](https://github.com/facebookresearch/sam2).
- **BasicSR:** the detector's vendored `tasks/small_target_detection/code/BasicSR/`
  source is covered by the upstream Apache License 2.0. Its license text is
  preserved as `tasks/small_target_detection/code/THIRD_PARTY_LICENSES/BasicSR_LICENSE.txt`.
- **DEAL-PAMI task module:** `tasks/infrared_image_enhancement/DEAL_PAMI/basicsr/`
  and `diffusers_adapter/` contain vendored BasicSR and Hugging Face Diffusers
  source under Apache License 2.0. The Apache license text is preserved in
  `tasks/infrared_image_enhancement/DEAL_PAMI/THIRD_PARTY_LICENSES/Apache-2.0.txt`. Upstream projects:
  [BasicSR](https://github.com/XPixelGroup/BasicSR) and
  [Diffusers](https://github.com/huggingface/diffusers).
- **MonoTher-Depth task source:** `tasks/depth_estimation/code/` preserves source attribution to [MonoTher-Depth](https://github.com/ZuoJiaxing/monother_depth). The upstream repository does not declare a repository-level license in its GitHub metadata; verify redistribution rights for these files before reuse beyond this project. No license is added to that source here.
- **DINOv2 source:** `tasks/depth_estimation/code/torchhub/facebookresearch_dinov2_main/` includes its upstream `LICENSE`, which specifies CC BY-NC 4.0. That license's attribution and non-commercial terms apply to those files.
- **Earth-Adapter task source:** `tasks/semantic_segmentation/code/` preserves the upstream `LICENSE.txt` (GNU GPL-3.0) and attribution to [Earth-Adapter](https://github.com/VisionXLab/Earth-Adapter); the GPL terms apply to the copied component.
- **PyTorch, torchvision, and Python packages:** these are dependencies, not
  bundled copies of their distribution packages. Their respective licenses
  continue to apply.

This notice identifies the upstream terms recorded with those components; it
does not assign a license to the project's original contributions.
