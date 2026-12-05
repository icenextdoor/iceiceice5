#!/usr/bin/env bash
# Run this on a GPU machine, not on the Railway web service.
set -euo pipefail
: "${DATA_YAML:?Set DATA_YAML to your dataset YAML file}"
: "${EPOCHS:=100}"
: "${BATCH:=16}"
: "${IMG_SIZE:=640}"
python /opt/YOLOv6/tools/train.py \
  --batch-size "$BATCH" \
  --conf-file /opt/YOLOv6/configs/yolov6n_finetune.py \
  --data-path "$DATA_YAML" \
  --img-size "$IMG_SIZE" \
  --epochs "$EPOCHS" \
  --device 0 \
  --workers 4
