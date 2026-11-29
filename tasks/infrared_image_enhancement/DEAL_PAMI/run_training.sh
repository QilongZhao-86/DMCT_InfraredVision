
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DEAL_BASE_CONFIG="${DEAL_BASE_CONFIG:-configs/sr.yaml}"
DEAL_SD_PATH="${DEAL_SD_PATH:-data/sd-turbo}"
DEAL_DE_NET_PATH="${DEAL_DE_NET_PATH:-data/de_net.pth}"
DEAL_OUTPUT_DIR="${DEAL_OUTPUT_DIR:-outputs/training}"

[[ -f "$DEAL_BASE_CONFIG" ]] || { echo "Missing config: $DEAL_BASE_CONFIG" >&2; exit 2; }
[[ -e "$DEAL_SD_PATH" ]] || { echo "Missing SD-Turbo model: $DEAL_SD_PATH" >&2; exit 2; }
[[ -f "$DEAL_DE_NET_PATH" ]] || { echo "Missing de_net weights: $DEAL_DE_NET_PATH" >&2; exit 2; }

PYTHONUNBUFFERED=1 accelerate launch --multi_gpu --num_processes=1 --gpu_ids="0" --main_process_port 29300 src/train.py \
    --base_config="$DEAL_BASE_CONFIG" \
    --sd_path="$DEAL_SD_PATH" \
    --de_net_path="$DEAL_DE_NET_PATH" \
    --output_dir="$DEAL_OUTPUT_DIR" \
    --pos_prompt="Restore high-resolution infrared details with crisp thermal gradients, fine-grained heat textures, smooth edges, enhanced surface contrast, precise contour definition, and stable infrared noise patterns. Ultra-sharp micro-details, accurate temperature transitions, and clean structural clarity." \
    --train_batch_size=1 \
    --lr_sr 5e-6 \
    --lr_ng 5e-6 \
    --mixed_precision fp16

