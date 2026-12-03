# Thermal depth checkpoint inventory

The two checkpoints listed below were inventoried from local storage and their original SHA-256 values verified. The four-part Release package and restore script are prepared, but a public Release is not yet available. Each original file exceeds GitHub's per-asset limit; [`release_support/restore_depth_checkpoints.py`](release_support/restore_depth_checkpoints.py) is prepared to verify and reconstruct the original files once the parts are published.

| Source run label | Restored filename | Size (bytes) | SHA-256 |
|:--|:--|--:|:--|
| `checkpoints_ir_test_final_adapter_hlup_ng` | `Depth_NG_best.pt` | 2,688,649,822 | `177653c3fd0229fa952b9ad3ad35b3be8b007b60d0fb95ecae42974f81ab4cb5` |
| `checkpoints_ir_test_final_adapter_hlup_pure` | `Depth_pure_best.pt` | 2,688,649,822 | `534b2ea5ee549fab90d0d6c4d0766185620e761fa12769d429d128486bffa417` |

The source files were named `best.pt` in their respective run directories. No run-level evaluation was available to identify either as the final paper-selected checkpoint. The Release includes the part manifest, original-file checksums, restore instructions, and attribution notes in [`release_support/`](release_support/).
