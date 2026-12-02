#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
CONFIG="${CONFIG:-configs/SS/dinov2/earth_adapter/ir_config.py}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the segmentation checkpoint file}"
WORK_DIR="${WORK_DIR:-work_dirs/eval-fmb}"

python tools/test.py \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --work-dir "$WORK_DIR" \
  "$@"
