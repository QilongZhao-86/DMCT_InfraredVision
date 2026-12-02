CUDA_VISIBLE_DEVICES=1 python test_ir.py \
  --ckpt_path ./checkpoints_ir/best.pt \
  --image_dir ./Depth/LRRNet\
  --gt_dir ./data/ms2thermal/proj_depth/_2021-08-13-22-36-41/nir/depth_filtered_myrefine \
  --save_dir ./compare/LRRNet \
  --batch_size 2 \
  --workers 12 \
  --input_height 352 \
  --input_width 1280 \
  --gt_scale 256