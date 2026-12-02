#!/usr/bin/env bash

ROOT=.
PYTHON_BIN=python
CKPT=$ROOT/checkpoints_ir_test_final_adapter_hlup_pure/best.pt
GT_DIR=$ROOT/data/ms2thermal/proj_depth/_2021-08-13-22-36-41_val/nir/depth_filtered_myrefine
RESULTS_DIR=$ROOT/results
DEPTH_DIR=$ROOT/deblur_output

mkdir -p "$RESULTS_DIR"

run_job() {
  local gpu="$1"
  local method="$2"

  echo "[Launch] $method on GPU $gpu"

  nohup bash -lc "
    CUDA_VISIBLE_DEVICES=$gpu \"$PYTHON_BIN\" \"$ROOT/test_ir.py\" \
      --ckpt_path \"$CKPT\" \
      --image_dir \"$DEPTH_DIR/$method\" \
      --gt_dir \"$GT_DIR\" \
      --save_dir \"$RESULTS_DIR/$method\" \
      --batch_size 2 \
      --workers 12 \
      --input_height 352 \
      --input_width 1280 \
      --gt_scale 256
  " > "$RESULTS_DIR/${method}.log" 2>&1 &
}

count_gpu_jobs() {
  local gpu="$1"
  nvidia-smi pmon -c 1 2>/dev/null | awk -v g="$gpu" '
    $1 == g && $2 != "-" {c++}
    END {print c+0}
  '
}

wait_for_gpu() {
  local gpu="$1"
  local limit=2

  while true; do
    local cnt
    cnt=$(count_gpu_jobs "$gpu")
    echo "[GPU $gpu] current jobs: $cnt / $limit"
    if [ "$cnt" -lt "$limit" ]; then
      break
    fi
    sleep 10
  done
}

methods=("DeblurGANv2" "fftformer_infer" "HM-TIR" "MIMO" "stripe_former")

for method in "${methods[@]}"; do
  gpu=1
  wait_for_gpu "$gpu"
  run_job "$gpu" "$method"
  sleep 2
done

echo "[All jobs submitted]"