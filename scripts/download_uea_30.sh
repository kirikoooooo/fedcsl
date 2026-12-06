#!/usr/bin/env bash
# Download the 30 original UEA multivariate classification datasets as .ts files.
# Source: Hugging Face mirror of sktime/tsc-datasets.
set -euo pipefail

cd "$(dirname "$0")/.."

BASE_URL="${UEA_MIRROR_URL:-https://hf-mirror.com/datasets/sktime/tsc-datasets/resolve/main}"
DEST="${UEA_DEST:-Multivariate_ts}"
JOBS="${JOBS:-6}"
MANIFEST="$DEST/uea30_manifest.tsv"

DATASETS=(
  ArticularyWordRecognition
  AtrialFibrillation
  BasicMotions
  CharacterTrajectories
  Cricket
  DuckDuckGeese
  EigenWorms
  Epilepsy
  EthanolConcentration
  ERing
  FaceDetection
  FingerMovements
  HandMovementDirection
  Handwriting
  Heartbeat
  InsectWingbeat
  JapaneseVowels
  Libras
  LSST
  MotorImagery
  NATOPS
  PenDigits
  PEMS-SF
  PhonemeSpectra
  RacketSports
  SelfRegulationSCP1
  SelfRegulationSCP2
  SpokenArabicDigits
  StandWalkJump
  UWaveGestureLibrary
)

mkdir -p "$DEST"
printf 'dataset\ttrain_bytes\ttest_bytes\ttrain_sha256\ttest_sha256\n' >"$MANIFEST"

fetch_one() {
  local dataset="$1"
  local dir="$DEST/$dataset"
  local name
  mkdir -p "$dir"
  for split in TRAIN TEST; do
    local name="${dataset}_${split}.ts"
    local url="$BASE_URL/$dataset/$name"
    local tmp="$dir/.$name.part"
    curl -4 -fL --retry 5 --retry-delay 2 --connect-timeout 20 \
      --max-time 900 "$url" -o "$tmp"
    if ! grep -q '^@data' "$tmp"; then
      echo "invalid ts file: $url" >&2
      rm -f "$tmp"
      return 1
    fi
    mv "$tmp" "$dir/$name"
  done
  echo "downloaded $dataset"
}
export -f fetch_one
export BASE_URL DEST

printf '%s\n' "${DATASETS[@]}" | xargs -r -P "$JOBS" -I{} bash -c 'fetch_one "$@"' _ {}

for dataset in "${DATASETS[@]}"; do
  train="$DEST/$dataset/${dataset}_TRAIN.ts"
  test="$DEST/$dataset/${dataset}_TEST.ts"
  printf '%s\t%s\t%s\t%s\t%s\n' \
    "$dataset" \
    "$(stat -c %s "$train")" \
    "$(stat -c %s "$test")" \
    "$(sha256sum "$train" | cut -d' ' -f1)" \
    "$(sha256sum "$test" | cut -d' ' -f1)" >>"$MANIFEST"
done

echo "downloaded ${#DATASETS[@]} datasets; manifest: $MANIFEST"
