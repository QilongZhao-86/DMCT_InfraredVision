IN_DIR="./data_test/img"
OUT_DIR="./degrade_test"      # 最终结构：lr_x2 / lr_x4 / stripe/mild|moderate|severe

# mild/moderate 的条纹方向（默认 mild=竖 0°, moderate=横 90°）
ANGLE_MILD=0
ANGLE_MODERATE=90

# 三档强度（0~1）
STRIPE_MILD=0.5
STRIPE_MODERATE=0.5
STRIPE_SEVERE=0.90

# 混合
BLEND_A=0.3
BLEND_B=0.7

SEED=42

python ./de_ng/ng_test.py \
  --in-dir "$IN_DIR" \
  --out-dir "$OUT_DIR" \
  --stripe-angle-mild $ANGLE_MILD \
  --stripe-angle-moderate $ANGLE_MODERATE \
  --stripe-mild $STRIPE_MILD \
  --stripe-moderate $STRIPE_MODERATE \
  --stripe-severe $STRIPE_SEVERE \
  --blend $BLEND_A $BLEND_B \
  --recursive \
  --seed $SEED