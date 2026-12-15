#!/bin/bash
set -e
D=<board-data>/qwen4-pico
mkdir -p "$D/logs"
rm -f /tmp/qwen4-vision.sock /tmp/pico-qwen4.sock

# 1. Start vision worker (TRT Qwen3VLViTRunner over Unix socket)
(
  export LD_LIBRARY_PATH=<board-data>/deploy/cu13/trt1150lib:<board-data>/deploy/cu13/compat135:<board-data>/deploy/cu13/cu135lib
  export EDGELLM_PLUGIN_PATH=<board-data>/qwen4-edgellm/v0120bin/lib/libNvInfer_edgellm_plugin.so
  nohup setsid "$D/qwen4-vision-worker"     --visual-dir <board-map>/qwen4-builder/engines-256k-mm-bs4-kv4096/visual     --ckpt-dir <board-data>/qwen4-edgellm/ckpt     --sock /tmp/qwen4-vision.sock > "$D/logs/qwen4-vision.log" 2>&1 < /dev/null &
)
for i in $(seq 1 60); do [ -S /tmp/qwen4-vision.sock ] && break; sleep 1; done
[ -S /tmp/qwen4-vision.sock ] || { echo "vision sock TIMEOUT"; tail -n 20 "$D/logs/qwen4-vision.log"; exit 1; }
echo "vision sock ready"

# 2. Start pico-qwen4 daemon (NVFP4 + fp8 dense + fp8 kv, 4x256K, dflash2)
(
  export LD_LIBRARY_PATH=<board-data>/deploy/cu13/compat135:<board-data>/deploy/cu13/cu135lib
  export PICO_LT_WARMUP=0
  nohup setsid "$D/pico-qwen4"     --model <board-data>/qwen4-edgellm/ckpt     --dflash2 <board-map>/qwen4-dflash2     --dense-dtype fp8     --kv-dtype fp8     --serve-sock /tmp/pico-qwen4.sock > "$D/logs/pico-daemon.log" 2>&1 < /dev/null &
)
for i in $(seq 1 90); do [ -S /tmp/pico-qwen4.sock ] && break; sleep 2; done
[ -S /tmp/pico-qwen4.sock ] || { echo "pico sock TIMEOUT"; tail -n 30 "$D/logs/pico-daemon.log"; exit 1; }
echo "pico sock ready"

# 3. Start lightweight HTTP server on :8080
export PYTHONPATH="$D/pylibs"
nohup setsid python3 "$D/server.py"   --model "$D/tokenizer"   --alias qwen4-35b   --sock /tmp/pico-qwen4.sock   --vision-sock /tmp/qwen4-vision.sock   --port 8080 > "$D/logs/pico-server.log" 2>&1 < /dev/null &
sleep 3
tail -n 10 "$D/logs/pico-server.log"
