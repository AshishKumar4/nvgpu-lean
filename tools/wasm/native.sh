#!/bin/sh
# What `lake exe sim` prints for every kernel of the browser demo on every GPU its listing is for, into
# DIR/<gpu>-<kernel>.txt: what the WebAssembly module must answer (smoke.mjs). With `--races`, but for the perceptron's
# kernels, whose bytes are too many to check each time; a kernel that races exits 1. One worker, as the module has.
# Usage: tools/wasm/native.sh DIR
set -eu
mkdir -p "$1"
sim=.lake/build/bin/sim
for pair in a100-80:sm_80 h100:sm_90a b200:sm_100a b300:sm_103a; do
  for spec in site/public/demo/kernels/"${pair#*:}"/*.json; do
    name="${pair%:*}-$(basename "$spec" .json)"
    case $name in *mnist*) checks= ;; *) checks=--races ;; esac
    began=$(date +%s%N)
    "$sim" "$spec" --gpu "${pair%:*}" --workers 1 $checks > "$1/$name.txt" 2> "$1/$name.err" || [ $? = 1 ]
    echo "$name: $((($(date +%s%N) - began) / 1000000)) ms, $(sed -n 's/^  cycles *//p' "$1/$name.txt" | tr '\n' ';')"
  done
done
# Blackwell's tensor core on a GPU without one.
for gpu in a100-80 h100; do
  "$sim" site/public/demo/kernels/sm_103a/tcgen05_gemm.json --gpu $gpu > "$1/$gpu-refused.txt" 2>&1 && exit 1
done
cat "$1"/*-refused.txt
