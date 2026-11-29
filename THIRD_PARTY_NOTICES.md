# Third-party notices

Third-party code is kept with the task module that uses it. The four task
entry points and artifact scope are summarized in [`tasks/README.md`](tasks/README.md).

- **SAM 2 code and model interface:** parts of `infrared_model/` derive from Meta's
  SAM 2 source. SAM 2 is distributed under Apache License 2.0. See the
  [official SAM 2 repository and license](https://github.com/facebookresearch/sam2).
- **BasicSR:** the vendored `BasicSR/` source is covered by the upstream Apache
  License 2.0. Its license text is preserved as
  `THIRD_PARTY_LICENSES/BasicSR_LICENSE.txt`.
- **DEAL-PAMI task module:** `tasks/infrared_image_enhancement/DEAL_PAMI/basicsr/`
  and `diffusers_adapter/` contain vendored BasicSR and Hugging Face Diffusers
  source under Apache License 2.0. The Apache license text is preserved in
  `THIRD_PARTY_LICENSES/Apache-2.0.txt`. Upstream projects:
  [BasicSR](https://github.com/XPixelGroup/BasicSR) and
  [Diffusers](https://github.com/huggingface/diffusers).
- **PyTorch, torchvision, and Python packages:** these are dependencies, not
  bundled copies of their distribution packages. Their respective licenses
  continue to apply.

This notice identifies the upstream terms recorded with those components; it
does not assign a license to the project's original contributions.
