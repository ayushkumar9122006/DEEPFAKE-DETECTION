#!/usr/bin/env bash
# Run one complete FaceForensics++ experiment. Finished steps are skipped when run again.
#
#   VIDEOS=data/ffpp LANDMARKS=data/shape_predictor_68_face_landmarks.dat \
#     OFFICIAL_SPLIT=data/splits SEED=0 bash scripts/run_experiment.sh
#
# Optional: CONFIG (configs/default.yaml), DATA (data/prepared), OUT (runs/<config>_seed<seed>),
# MAX_FRAMES (32). Without OFFICIAL_SPLIT, an identity-disjoint random split is created.
set -euo pipefail

: "${VIDEOS:?Set VIDEOS to the folder with the videos}"
: "${LANDMARKS:?Set LANDMARKS to shape_predictor_68_face_landmarks.dat}"
CONFIG=${CONFIG:-configs/default.yaml}
SEED=${SEED:-42}
DATA=${DATA:-data/prepared}
OUT=${OUT:-runs/$(basename "$CONFIG" .yaml)_seed$SEED}
MAX_FRAMES=${MAX_FRAMES:-32}

dfd() { python -m deepfake_detection --config "$CONFIG" --seed "$SEED" "$@"; }
step() { printf '\n== %s\n' "$1"; }

mkdir -p "$DATA" "$OUT"

step "1/7 Face crops"
[ -f "$DATA/faces/manifest.csv" ] ||
  dfd preprocess --video-dir "$VIDEOS" --dataset ffpp --output "$DATA/faces"

step "2/7 Split"
if [ ! -f "$OUT/split.csv" ]; then
  if [ -n "${OFFICIAL_SPLIT:-}" ]; then
    dfd split --manifest "$DATA/faces/manifest.csv" --output "$OUT/split.csv" \
      --official-dir "$OFFICIAL_SPLIT"
  else
    dfd split --manifest "$DATA/faces/manifest.csv" --output "$OUT/split.csv"
  fi
fi

step "3/7 Texture features"
# Features depend on the texture arithmetic of the configuration, so each run keeps its own.
[ -f "$OUT/texture.npz" ] ||
  dfd texture --manifest "$OUT/split.csv" --images "$DATA/faces" \
    --landmarks "$LANDMARKS" --output "$OUT/texture.npz"

step "4/7 Pseudo-labels"
[ -f "$OUT/labels/pseudo_label_report.json" ] ||
  dfd pseudo-label --manifest "$OUT/split.csv" --features "$OUT/texture.npz" --output "$OUT/labels"

step "5/7 Training"
if [ ! -f "$OUT/model/done" ]; then
  resume=()
  [ -f "$OUT/model/last.pth" ] && resume=(--resume "$OUT/model/last.pth")
  dfd train --labels "$OUT/labels/pseudo_labels_train.json" \
    --val-labels "$OUT/labels/pseudo_labels_val.json" \
    --images "$DATA/faces" --output "$OUT/model" ${resume[@]+"${resume[@]}"}
  touch "$OUT/model/done"
fi

step "6/7 Authenticator (unlabelled validation videos) and test predictions"
[ -f "$OUT/authenticator.npz" ] ||
  dfd fit-authenticator --video-dir "$VIDEOS" --manifest "$OUT/split.csv" --split val \
    --checkpoint "$OUT/model/best.pth" --output "$OUT/authenticator.npz" --max-frames "$MAX_FRAMES"
[ -f "$OUT/predictions.json" ] ||
  dfd predict --video-dir "$VIDEOS" --manifest "$OUT/split.csv" --split test \
    --checkpoint "$OUT/model/best.pth" --authenticator "$OUT/authenticator.npz" \
    --max-frames "$MAX_FRAMES" --output "$OUT/predictions.json" >/dev/null

step "7/7 Evaluation"
dfd evaluate --predictions "$OUT/predictions.json" --dataset ffpp --output "$OUT/evaluation"
