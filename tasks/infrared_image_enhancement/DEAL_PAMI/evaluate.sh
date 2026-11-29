#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
DEAL_PRED_ROOT="${DEAL_PRED_ROOT:-outputs/enhanced}"
DEAL_REFERENCE_ROOT="${DEAL_REFERENCE_ROOT:-data/reference}"
DEAL_LOG_DIR="${DEAL_LOG_DIR:-outputs/metrics}"
DEAL_LEVELS="${DEAL_LEVELS:-moderate}"
mkdir -p "$DEAL_LOG_DIR"

for level in $DEAL_LEVELS; do
    predictions="$DEAL_PRED_ROOT/$level"
    [[ -d "$predictions" ]] || { echo "Missing predictions: $predictions" >&2; exit 2; }
    echo "Evaluating $level"
    python src/evaluate_metrics.py \
        -i "$predictions" \
        -r "$DEAL_REFERENCE_ROOT" \
        > "$DEAL_LOG_DIR/${level}.txt"
done
