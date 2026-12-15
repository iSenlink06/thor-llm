#!/bin/bash
set -e
BASE=<build-host>/Thor-pico-mm-20261207
B=<build-host>/trt1150-eval/edge-plugin-build-trt1150-v0120
REPO=<build-host>/thor-driveos/trt-edge-llm-v0120/repo.git
TK=<build-host>/trt11-eval/cuda131-aarch64/toolkit
TRT=<build-host>/trt1150-eval/extracted/TensorRT-11.5.0.63

NJ=$(find "$REPO" -name json.hpp -path "*nlohmann*" 2>/dev/null | head -1)
NJDIR=$(dirname "$(dirname "$NJ")")
DEVLINK=$(find "$B/examples/cpp/CMakeFiles" -name "cmake_device_link.o" 2>/dev/null | head -1)
INC="-I$B/include -I$B/cpp -I$REPO/cpp -I$NJDIR -I$TK/targets/sbsa-linux/include -I$TK/include -I$TRT/include"

aarch64-linux-gnu-g++ -std=c++20 -O2 -fPIC \
  -isystem <build-host>/thor-driveos/xbuild/sbsa-linux/include \
  $INC \
  -Wl,--unresolved-symbols=ignore-in-shared-libs \
  -L"$TK/targets/sbsa-linux/lib" \
  "$BASE/vision/qwen4_vision_worker.cpp" \
  "$DEVLINK" \
  -o "$BASE/vision/qwen4-vision-worker" \
  -Wl,-rpath,"$TRT/lib:$TK/targets/sbsa-linux/lib" \
  "$B/lib/libedgellmCore.a" \
  "$B/lib/libedgellmApplicationSupport.a" \
  "$B/lib/libedgellmCore.a" \
  "$B/lib/libedgellmChatTemplate.a" \
  "$TRT/lib/libnvinfer.so" \
  "$TK/targets/sbsa-linux/lib/libcudart.so" \
  "$B/lib/libxgrammarCore.a" \
  "$REPO/cpp/kernels/cuteDSLArtifact/aarch64/sm_110/libcutedsl_aarch64.a" \
  -lcuda -ldl -lcudadevrt -lcudart -lpthread
ls -lh "$BASE/vision/qwen4-vision-worker"
file "$BASE/vision/qwen4-vision-worker"
