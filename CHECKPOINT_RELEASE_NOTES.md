# Checkpoint releases

The repository provides checkpoint records alongside the four task modules. The [Ours Checkpoints and Run Records Release](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/tag/ours-checkpoints-2026-11-12) contains 39 detection and segmentation checkpoints in eight packages. Enhancement checkpoints remain in Git LFS. A separate depth Release is not yet public; its two-file inventory and prepared restore package are documented below and in the depth task folder.

## Task-aligned release assets

| Task | Release asset | Contents |
|:--|:--|:--|
| **Infrared image enhancement** | — | No enhancement checkpoint archive is attached to this Release. The two task checkpoints are stored in the repository through Git LFS; see [`CHECKPOINTS.md`](tasks/infrared_image_enhancement/DEAL_PAMI/CHECKPOINTS.md). |
| **Thermal depth estimation** | Not yet in a public Release. | Two original `best.pt` files have verified source hashes; the task support folder has the prepared restore script, chunk manifest, and original-file hashes. |
| **Small-target detection** | [`Ours_NUDT-SIRST_candidate_runs_public.tar`](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/download/ours-checkpoints-2026-11-12/Ours_NUDT-SIRST_candidate_runs_public.tar) | NUDT-SIRST candidate runs and their available run records. |
| **Small-target detection** | [`Ours_IRSTD-1K_candidate_runs_public.tar`](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/download/ours-checkpoints-2026-11-12/Ours_IRSTD-1K_candidate_runs_public.tar) | IRSTD-1K candidate runs and their available run records. |
| **Small-target detection** | [`Ours_IRSTDID-SKY_candidate_runs_public.tar`](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/download/ours-checkpoints-2026-11-12/Ours_IRSTDID-SKY_candidate_runs_public.tar) | IRSTDID-SKY candidate runs and their available run records. |
| **Small-target detection** | [`Ours_SKY_job6857_best_history_public.tar`](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/download/ours-checkpoints-2026-11-12/Ours_SKY_job6857_best_history_public.tar) | SKY best-internal-validation checkpoint history for job 6857. |
| **Small-target detection** | [`Ours_smalltarget_paper_named_and_variants_public.tar`](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/download/ours-checkpoints-2026-11-12/Ours_smalltarget_paper_named_and_variants_public.tar) | Archived detector checkpoints retaining their original paper-related filenames, with recorded run evaluations. |
| **Semantic segmentation** | [`Ours_Segmentation_iter18000_public.tar`](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/download/ours-checkpoints-2026-11-12/Ours_Segmentation_iter18000_public.tar) | FMB segmentation checkpoint package at 18,000 iterations and its available run records. |
| **Semantic segmentation** | [`Ours_Segmentation_robust_iter5000_public.tar`](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/download/ours-checkpoints-2026-11-12/Ours_Segmentation_robust_iter5000_public.tar) | Robust fine-tuning checkpoint selected at iteration 5,000 and available run records. |
| **Semantic segmentation** | [`Archived_Segmentation_iter20000_public.tar`](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/download/ours-checkpoints-2026-11-12/Archived_Segmentation_iter20000_public.tar) | Archived FMB checkpoint at 20,000 iterations, retained under its archived filename. |

The Ours Release also contains [`ALL_WEIGHTS_MANIFEST.csv`](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/download/ours-checkpoints-2026-11-12/ALL_WEIGHTS_MANIFEST.csv) with per-file paths, sizes, SHA-256 values, and available run metadata, plus [`PUBLIC_ASSET_SIZES.csv`](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/download/ours-checkpoints-2026-11-12/PUBLIC_ASSET_SIZES.csv) with archive sizes and hashes. The prepared depth manifest and restore instructions are under [`tasks/depth_estimation/release_support/`](tasks/depth_estimation/release_support/).

## Reading the records

- The Ours Release manifest is the index for its 39 checkpoint files; the prepared depth manifest describes four intended download parts and two reconstructed files.
- Small-target candidate runs, completed runs, and SKY validation-history snapshots remain separate records. The SKY baseline evaluation is not an Ours checkpoint result.
- The paper reports 300 training epochs for the three small-target datasets. Some archived detector runs use earlier configurations, including 350-epoch, smoke, and partial runs; consult each run's metadata before comparing checkpoints.
- The Release preserves original checkpoint filenames and recorded evaluations. Some archived evaluations differ from the paper's final result tables; they are not silently relabeled.
- For the paper's FMB results and recorded checkpoint evaluations, see [`MODEL_CHECKPOINTS.md`](MODEL_CHECKPOINTS.md).
- Dataset images and masks are obtained separately from their providers.
