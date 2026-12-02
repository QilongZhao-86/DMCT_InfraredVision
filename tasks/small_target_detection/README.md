# Small-target detection

All small-target detection source is in [`code/`](code/), including the trainer, model, dataset adapters, scripts, fixed split manifests, BasicSR dependency, and run-metadata helpers. No second detector source tree is kept at the repository root.

Main task-local entry points and components:

- [`code/train_final.py`](code/train_final.py)
- [`code/training/`](code/training/)
- [`code/infrared_model/`](code/infrared_model/)
- [`code/dataset/`](code/dataset/)
- [`code/scripts/`](code/scripts/)
- [`code/reproducibility/`](code/reproducibility/)

The root [`README.md`](../../README.md) documents the paper-aligned settings, data layout, and commands.

Checkpoint inventory and evaluation records: [`MODEL_CHECKPOINTS.md`](../../MODEL_CHECKPOINTS.md) and [`CHECKPOINT_RELEASE_NOTES.md`](../../CHECKPOINT_RELEASE_NOTES.md). Dataset split manifests: [`code/reproducibility/`](code/reproducibility/).
