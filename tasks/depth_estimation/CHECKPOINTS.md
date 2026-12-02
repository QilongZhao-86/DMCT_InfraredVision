# Thermal depth checkpoint inventory

The two checkpoints listed below are published in the [Thermal Depth Estimation Checkpoints Release](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/tag/depth-estimation-checkpoints-2026-12-02). Each original file is split into two Release assets because it exceeds GitHub's per-asset limit. Download all four parts and restore them with [`release_support/restore_depth_checkpoints.py`](release_support/restore_depth_checkpoints.py); it verifies each part and the reconstructed file against SHA-256.

| Source run label | Restored filename | Size (bytes) | SHA-256 |
|:--|:--|--:|:--|
| `checkpoints_ir_test_final_adapter_hlup_ng` | `Depth_NG_best.pt` | 2,688,649,822 | `177653c3fd0229fa952b9ad3ad35b3be8b007b60d0fb95ecae42974f81ab4cb5` |
| `checkpoints_ir_test_final_adapter_hlup_pure` | `Depth_pure_best.pt` | 2,688,649,822 | `534b2ea5ee549fab90d0d6c4d0766185620e761fa12769d429d128486bffa417` |

The source files were named `best.pt` in their respective run directories. No run-level evaluation was available to identify either as the final paper-selected checkpoint. The Release includes the part manifest, original-file checksums, restore instructions, and attribution notes in [`release_support/`](release_support/).
