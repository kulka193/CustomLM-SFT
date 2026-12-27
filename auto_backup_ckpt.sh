#!/bin/bash
# Usage: bash backup.sh <seconds> <gs://bucket/path> [ckpt_dir]
# Example: bash backup.sh 1800 gs://my-bucket/saved_models/customlm

SECONDS_INTERVAL=${1:?usage: bash backup.sh <seconds> <gs://bucket/path> [ckpt_dir]}
GS_PATH=${2:?usage: bash backup.sh <seconds> <gs://bucket/path> [ckpt_dir]}
CKPT_DIR=${3:-./checkpoints}

last=""
while true; do
  latest=$(ls "$CKPT_DIR"/ckpt_*.pt 2>/dev/null | sort -V | tail -1)
  if [ -z "$latest" ]; then
    echo "$(date) no checkpoint yet in $CKPT_DIR"
  elif [ "$latest" = "$last" ]; then
    echo "$(date) $latest already backed up, skipping"
  else
    echo "$(date) backing up $latest -> $GS_PATH/"
    if gcloud storage cp "$latest" "$GS_PATH/"; then
      last="$latest"
      echo "$(date) done"
    else
      echo "$(date) FAILED, will retry next interval"
    fi
  fi
  sleep "$SECONDS_INTERVAL"
done
