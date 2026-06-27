#!/bin/bash
# Downloads only the flag_simple dataset used by this reproduction.

set -e

OUTPUT_ROOT="${1:-./data}"
DATASET_NAME="flag_simple"
OUTPUT_DIR="${OUTPUT_ROOT}/${DATASET_NAME}"
BASE_URL="https://storage.googleapis.com/dm-meshgraphnets/${DATASET_NAME}"

mkdir -p "${OUTPUT_DIR}"
for file in meta.json train.tfrecord valid.tfrecord test.tfrecord
do
  curl \
    --location \
    --continue-at - \
    --retry 20 \
    --retry-delay 5 \
    --retry-all-errors \
    --fail \
    --output "${OUTPUT_DIR}/${file}" \
    "${BASE_URL}/${file}"
done

echo "flag_simple dataset saved to ${OUTPUT_DIR}"
