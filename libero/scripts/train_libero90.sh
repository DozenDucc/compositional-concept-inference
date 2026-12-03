#!/bin/bash
# Full-data LIBERO-90 model: ResNet-50, one task latent of size 256, 60-epoch cosine schedule.
set -euo pipefail
source "$(dirname "$0")/common.sh"
python train.py $COIN_FLAGS \
  --dataset_dir "$DATA/libero_90" \
  --vision_backbone resnet50 --latent_dim 256 --obs_image_dropout 0.01 \
  --num_epochs 60 --lr_warmup_steps 100 --seed 42 \
  --output_dir "$OUT/coin_libero90_rn50"
