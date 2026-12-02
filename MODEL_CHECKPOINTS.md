# Checkpoint inventory

Checkpoint records are organized below by the same four task groups used in the repository. The [Ours Checkpoints and Run Records Release](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/tag/ours-checkpoints-2026-11-12) covers detection and segmentation. Depth checkpoints are in a separate [Thermal Depth Estimation Checkpoints Release](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/tag/depth-estimation-checkpoints-2026-12-02); enhancement checkpoints are tracked through Git LFS.

## Infrared image enhancement

Two task checkpoints are tracked through Git LFS in [`tasks/infrared_image_enhancement/DEAL_PAMI/checkpoints/`](tasks/infrared_image_enhancement/DEAL_PAMI/checkpoints/). Their architecture/configuration association should be checked against the corresponding training run before evaluation.

| File | Size (bytes) | SHA-256 |
|:--|--:|:--|
| `hilo_step_0218000.pth` | 23,346 | `5f500df8454c5b0a7a0e410c316d26f14c5b5649d3096d27e1ce6833ba680ca9` |
| `s3diff_step_0218000.pth` | 177,890,397 | `c1562612c9656c2b074df8652d1722f6f01c869f911551c7060971f1572c309e` |

These are repository assets rather than assets in the public Release. Dataset files and pretrained foundation weights are separate.

## Thermal depth estimation

Two `best.pt` files are published in the depth Release as four parts, each below GitHub's per-asset limit. Download all parts and use [`restore_depth_checkpoints.py`](tasks/depth_estimation/release_support/restore_depth_checkpoints.py) with [`depth_checkpoint_parts_manifest.csv`](tasks/depth_estimation/release_support/depth_checkpoint_parts_manifest.csv) to reconstruct and verify the original files.

| Run label from parent directory | File | Size (bytes) | SHA-256 |
|:--|:--|--:|:--|
| `checkpoints_ir_test_final_adapter_hlup_ng` | `best.pt` | 2,688,649,822 | `177653c3fd0229fa952b9ad3ad35b3be8b007b60d0fb95ecae42974f81ab4cb5` |
| `checkpoints_ir_test_final_adapter_hlup_pure` | `best.pt` | 2,688,649,822 | `534b2ea5ee549fab90d0d6c4d0766185620e761fa12769d429d128486bffa417` |

The directory labels distinguish the NG and pure runs. No run-level evaluation was available in this inventory to identify either as the final paper checkpoint. The depth Release also includes [`DEPTH_CHECKPOINT_LICENSE_NOTES.md`](tasks/depth_estimation/release_support/DEPTH_CHECKPOINT_LICENSE_NOTES.md).

## Small-target detection

The public Release has five detector packages: NUDT-SIRST, IRSTD-1K, IRSTDID-SKY candidates, SKY job 6857 best-history snapshots, and archived paper-named variants. It also contains the per-file manifest. Open the package links in [`CHECKPOINT_RELEASE_NOTES.md`](CHECKPOINT_RELEASE_NOTES.md).

### Recorded run evaluations

| Dataset / model | Archived run and evaluation | Checkpoint in manifest |
|:--|:--|:--|
| NUDT-SIRST Ours, job 6754 | 350 epochs; batch 12; seed 2727; best internal-validation mIoU 94.7192. Recorded evaluation: mIoU 95.13, F1 97.50, nIoU 95.03, Pd 99.05, Fa 290 (×10⁻⁶). | `NUDT-SIRST_ours_job6754_legacy350.pth` · SHA-256 `30e1ec5841b961c0377792ad9c4932210557b8b8fbd419fe56506f1a911a452b` |
| IRSTD-1K Ours, job 6791 | 350 epochs; batch 8; seed 2727; best internal-validation mIoU 70.9068 at epoch 257. | `IRSTD-1K_ours_job6791_legacy350.pth` · SHA-256 `3ac1cdb91f6d745b884d92b2a13747dcc98ee4e5fe335de7407a8e62376cc5f4` |
| IRSTDID-SKY baseline, job 6854 | 300 epochs; batch 8; seed 2727; upstream 342/60/98 train/validation/test split. Recorded official-test mIoU 68.66. | `IRSTDID-SKY_baseline_job6854_canonical300.pth` · SHA-256 `4a6d5f202ec7dcdc982bbb0e6b1de4581e05dd28bef3d0f296972016afa5683b` |

The SKY job 6857 package uses the upstream 402/98 train/test lists and a fixed seed-2727 split of 342 training and 60 validation images. Its highest recorded internal-validation mIoU is 72.3026 at epoch 197. Baseline test results and Ours internal-validation results are distinct records. The Release retains detector weights originally named for the paper's Ours method; use the manifest for each file's recorded evaluation and run metadata.

## Semantic segmentation

The public Release has three FMB packages: the 18,000-iteration Ours checkpoint, robust fine-tuning at iteration 5,000, and the archived 20,000-iteration checkpoint. Open the package links in [`CHECKPOINT_RELEASE_NOTES.md`](CHECKPOINT_RELEASE_NOTES.md).

| Checkpoint group | Recorded evaluation |
|:--|:--|
| Ours, 18,000 iterations | Archived FMB segmentation run; see the Release manifest for file-level metadata. |
| Robust fine-tuning, 5,000 iterations | Recorded clean/mild/moderate/severe mIoU: 52.81 / 52.73 / 51.90 / 52.12. |
| Archived, 20,000 iterations | Kept under its archived filename; see the Release manifest for the corresponding run label and checksum. |

The paper's final FMB results are 52.03 mIoU at ×2 scaling, 51.13 at ×4 scaling, 50.93 with moderate stripe noise, and 50.56 with severe stripe noise. These paper-table values are separate from the recorded checkpoint evaluations above.

## Release manifest and verification

The [Ours Release manifest](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/download/ours-checkpoints-2026-11-12/ALL_WEIGHTS_MANIFEST.csv) indexes 39 checkpoint files in eight task packages. The [depth part manifest](tasks/depth_estimation/release_support/depth_checkpoint_parts_manifest.csv) records the four Release-part hashes and the two reconstructed-file hashes. Archive links and details are in [`CHECKPOINT_RELEASE_NOTES.md`](CHECKPOINT_RELEASE_NOTES.md); the repository-level [`CHECKPOINT_SHA256SUMS.txt`](CHECKPOINT_SHA256SUMS.txt) contains standalone checkpoint checksums.
