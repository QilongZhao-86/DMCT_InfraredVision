#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
CONFIG="${CONFIG:-configs/SS/dinov2/earth_adapter/ir_config.py}"
WORK_DIR="${WORK_DIR:-work_dirs/dmct-fmb}"

python tools/train_earth.py \
  --config "$CONFIG" \
  --work-dir "$WORK_DIR" \
  --no_debug \
  "$@"
