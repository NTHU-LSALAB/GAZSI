#!/usr/bin/env bash
# Build both host services with the same compiler and options.
set -euo pipefail
: "${TRT_INCLUDE:?Set TRT_INCLUDE to the TensorRT header directory}"
: "${TRT_LIB:?Set TRT_LIB to the TensorRT library directory}"
: "${CUDA_ROOT:?Set CUDA_ROOT to the CUDA toolkit directory}"
cd "$(dirname "$0")"
out=$(realpath -m "${OUT:-build-host}")
mkdir -p "$out"
cd baseline
for variant in baseline_trt baseline_pipelined; do
    "${CXX:-g++}" -O3 -std=c++17 -pthread -Wall -Wextra -Werror \
        -isystem "$TRT_INCLUDE" -isystem "$CUDA_ROOT/include" \
        "$variant.cpp" -L"$TRT_LIB" -L"$CUDA_ROOT/lib64" -lnvinfer -lcudart \
        -Wl,-rpath,"$TRT_LIB" -o "$out/$variant"
done
"${CC:-cc}" -O2 -fPIC -shared epoll_pwait2.c -o "$out/epoll_pwait2.so"
