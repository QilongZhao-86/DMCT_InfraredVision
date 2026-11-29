#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"

: "${DEAL_S3DIFF_CKPT:?Set DEAL_S3DIFF_CKPT to the trained S3Diff checkpoint}"
: "${DEAL_HILO_CKPT:?Set DEAL_HILO_CKPT to the trained HiLo checkpoint}"
: "${DEAL_DE_NET_PATH:?Set DEAL_DE_NET_PATH to the de_net weights}"
DEAL_SD_PATH="${DEAL_SD_PATH:-data/sd-turbo}"
DEAL_INPUT_ROOT="${DEAL_INPUT_ROOT:-data/degraded/stripe}"
DEAL_OUTPUT_ROOT="${DEAL_OUTPUT_ROOT:-outputs/enhanced}"
DEAL_LEVELS="${DEAL_LEVELS:-moderate}"

for model_file in "$DEAL_S3DIFF_CKPT" "$DEAL_HILO_CKPT" "$DEAL_DE_NET_PATH"; do
    [[ -f "$model_file" ]] || { echo "Missing model file: $model_file" >&2; exit 2; }
done
[[ -e "$DEAL_SD_PATH" ]] || { echo "Missing SD-Turbo model: $DEAL_SD_PATH" >&2; exit 2; }

for level in $DEAL_LEVELS; do
    input_dir="$DEAL_INPUT_ROOT/$level"
    output_dir="$DEAL_OUTPUT_ROOT/$level"
    [[ -d "$input_dir" ]] || { echo "Missing input directory: $input_dir" >&2; exit 2; }
    echo "Running inference for $level..."
    accelerate launch --num_processes=1 --gpu_ids="0" --main_process_port 29300 src/inference_s3diff.py \
        --de_net_path "$DEAL_DE_NET_PATH" \
        --output_dir "$output_dir" \
        --input_dir "$input_dir" \
        --sd_path "$DEAL_SD_PATH" \
        --s3diff_ckpt "$DEAL_S3DIFF_CKPT" \
        --hilo_ckpt "$DEAL_HILO_CKPT" \
        --batch_size "${DEAL_BATCH_SIZE:-1}" \
        --crop_size "${DEAL_CROP_SIZE:-512}" \
        --fp16
done
