# Thermal depth-estimation checkpoints

This prepared package covers two MS2 thermal-depth checkpoints from runs identified by their source directory labels: `checkpoints_ir_test_final_adapter_hlup_ng` and `checkpoints_ir_test_final_adapter_hlup_pure`. Each original checkpoint is intended to be split into two GitHub Release assets because the original file is larger than GitHub's per-asset limit. The public Release is not yet available.

## Download and restore

Once the four `Depth_*_best.pt.part*` assets are published, download all four parts, `depth_checkpoint_parts_manifest.csv`, and `restore_depth_checkpoints.py` into the same directory. Then run:

```bash
python restore_depth_checkpoints.py --parts-dir . --output-dir ./restored
```

The script checks each part's byte size and SHA-256 while joining it, then checks the reconstructed file's size and SHA-256. It writes `Depth_NG_best.pt` and `Depth_pure_best.pt` into the output directory. Existing output files are never overwritten.

| Restored file | Source run label | Size (bytes) | SHA-256 |
|:--|:--|--:|:--|
| `Depth_NG_best.pt` | `checkpoints_ir_test_final_adapter_hlup_ng` | 2,688,649,822 | `177653c3fd0229fa952b9ad3ad35b3be8b007b60d0fb95ecae42974f81ab4cb5` |
| `Depth_pure_best.pt` | `checkpoints_ir_test_final_adapter_hlup_pure` | 2,688,649,822 | `534b2ea5ee549fab90d0d6c4d0766185620e761fa12769d429d128486bffa417` |

The run labels and original filenames are preserved in [`depth_checkpoint_parts_manifest.csv`](depth_checkpoint_parts_manifest.csv). They identify the archived files; they do not by themselves establish which checkpoint is the final paper-selected model. Dataset files and any separately required pretrained assets are not included.

## Attribution and third-party terms

The code lineage is attributed to [MonoTher-Depth](https://github.com/ZuoJiaxing/monother_depth). The upstream repository does not declare a repository-level license in its GitHub metadata. The depth module also contains DINOv2 files whose included license is CC BY-NC 4.0. These checkpoint files do not grant a license to upstream code or third-party materials. See [`DEPTH_CHECKPOINT_LICENSE_NOTES.md`](DEPTH_CHECKPOINT_LICENSE_NOTES.md) and the repository's [`THIRD_PARTY_NOTICES.md`](../../../../THIRD_PARTY_NOTICES.md).
