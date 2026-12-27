#!/usr/bin/env bash
# Build outside the DOCA SDK applications tree.
set -euo pipefail
: "${DOCA_APPLICATIONS:?Set DOCA_APPLICATIONS to the DOCA applications source directory}"
: "${TENSORRT_ROOT:?Set TENSORRT_ROOT to the TensorRT development prefix}"
src=$(cd "$(dirname "$0")" && pwd)
sdk=$(realpath "$DOCA_APPLICATIONS")
out=$(realpath -m "${OUT:-build-service}")
if [[ -e "$out" ]]; then
    echo 'Choose a new OUT directory for a clean build.' >&2
    exit 2
fi
mkdir -p "$out/buildsrc"
for file in VERSION common meson.build meson_options.txt; do
    test -e "$sdk/$file"
    ln -s "$sdk/$file" "$out/buildsrc/$file"
done
ln -s "$src" "$out/buildsrc/gpu_packet_processing"
meson setup "$out/build" "$out/buildsrc" --buildtype=release \
    -Denable_all_applications=false -Denable_gpu_packet_processing=true
ninja -C "$out/build" -j "${JOBS:-2}" gpu_packet_processing/GAZSI
