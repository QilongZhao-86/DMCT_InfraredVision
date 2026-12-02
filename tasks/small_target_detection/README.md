# Small-target detection

All small-target detection source is organized directly in this task folder, including the trainer, model, dataset adapters, scripts, fixed split manifests, BasicSR dependency, and run-metadata helpers. No second detector source tree is kept at the repository root.

Main task-local entry points and components:

- [`train_final.py`](train_final.py)
- [`training/`](training/)
- [`infrared_model/`](infrared_model/)
- [`dataset/`](dataset/)
- [`scripts/`](scripts/)
- [`reproducibility/`](reproducibility/)

The root [`README.md`](../../README.md) documents the paper-aligned settings, data layout, and commands.

Checkpoint inventory and evaluation records: [`MODEL_CHECKPOINTS.md`](../../MODEL_CHECKPOINTS.md) and [`CHECKPOINT_RELEASE_NOTES.md`](../../CHECKPOINT_RELEASE_NOTES.md). Dataset split manifests: [`reproducibility/`](reproducibility/).
