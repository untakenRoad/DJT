#!/usr/bin/env bash
set -euo pipefail

export EXPERIMENT_NAME="${EXPERIMENT_NAME:-DJT-S-256}"

torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" \
  src/train.py \
  --config "${CONFIG:-configs/DJT-S-256.yaml}" \
  --data-path "${DATA_PATH:-data/imagenet/train}" \
  --results-dir "${RESULTS_DIR:-results}" \
  --image-size 256 --precision fp32 "$@"
