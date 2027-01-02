#!/bin/sh
# What `lake exe sim --races` prints for every kernel of the browser demo on every GPU its listing is for, into
# DIR/<gpu>-<kernel>.txt: what the WebAssembly module must answer (smoke.mjs). A kernel that races exits 1.
# Usage: tools/wasm/native.sh DIR
set -eu
mkdir -p "$1"
for pair in a100-80:sm_80 h100:sm_90a b200:sm_100a b300:sm_103a; do
  for spec in site/public/demo/kernels/"${pair#*:}"/*.json; do
    out="$1/${pair%:*}-$(basename "$spec" .json).txt"
    lake exe sim "$spec" --gpu "${pair%:*}" --races > "$out" 2> "$out.err" || [ $? = 1 ]
  done
done
# Blackwell's tensor core on a GPU without one.
for gpu in a100-80 h100; do
  lake exe sim site/public/demo/kernels/sm_103a/tcgen05_gemm.json --gpu $gpu > "$1/$gpu-refused.txt" 2>&1 && exit 1
done
cat "$1"/*-refused.txt
