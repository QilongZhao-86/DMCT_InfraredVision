# Reproducibility files: small-target detection

These split manifests apply to the small-target detection task. They are not
split definitions for image enhancement, depth estimation, or FMB segmentation.

`train_ids.txt` and `val_ids.txt` are the fixed seed-2727 training and internal
validation IDs used by the archived protocol for each dataset. They do not
contain image or mask data.

For IRSTDID-SKY, `official_train_ids.txt` and `official_test_ids.txt` reproduce
the upstream benchmark list files. The internal validation list is derived only
from the official training IDs; the official test list is kept separate.

For NUDT-SIRST and IRSTD-1K, the archived train/validation IDs are included.
The original dataset packages provide their official test lists. Supply the
matching official list through `TEST_LIST` only after the model is locked.
Each split manifest is generated locally by `make_manifest.py` and records the
SHA-256 of the included list files. See the root [`tasks/README.md`](../tasks/README.md)
for the four-task artifact map.
