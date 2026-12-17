#!/bin/sh
# Generate calibration results on this machine's GPU: `measurements/run.sh PART DIR`.
#
# For every results file the calibration cases read for PART (`lake exe calibrate --manifest`), build
# the bench that produces it with the same nvcc flags `calibrate` uses, run it with no arguments, and
# write DIR/PART/out/FILE: one metadata line, then the bench's output. The metadata records what a
# comparison needs (`docs/calibration.md`): the part, the GPU's name, its SM and memory clocks as
# nvidia-smi reports them while the benches run, the driver, nvcc's version, the flags, the date.
# `lake exe calibrate --results DIR` then compares the engine with them; it refuses a file measured on
# another part, or at an SM clock more than 2% from the one a case simulates.
#
# Results generated here are new measurements of this machine. They reproduce no earlier receipt.
#
# A machine without the Lean toolchain or nvcc runs the calibration package instead (the bundle
# release's nvgpu-lean-calibration.tar.gz, made by `measurements/run.sh --package FILE`): its
# manifest and its benches built for every case's target, with this script. `PREBUILT=DIR` takes the
# benches from DIR (named `<bench>-<target>`) and the manifest from DIR/manifest.
set -eu
if [ "${1:-}" = --package ]; then
  # The calibration package: the manifest, each bench built as the cases' flags say, and this script.
  # `--package FILE PART`: the cases of PART alone (the files under measurements/PART/), for one part's window.
  # A machine without a GPU driver links the benches against the emulated driver's libcuda.so.1
  # (tools/cudadev/build.sh's; LIBCUDA_DIR), whose every entry point the real one has: they load the
  # real driver where they run.
  out=${2:?usage: measurements/run.sh --package FILE [PART]}
  only=${3:-}
  nvcc=${NVCC:-nvcc}
  stub=${LIBCUDA_DIR:-.lake/build/cudadev}
  pkg=$(mktemp -d)
  trap 'rm -rf "$pkg"' EXIT
  mkdir -p "$pkg/calibration"
  lake exe calibrate --manifest | awk -v p="$only/" 'p == "/" || index($1, p) == 1' > "$pkg/calibration/manifest"
  while read -r file src arch flags; do
    bin="$pkg/calibration/$(basename "$src" .cu)-$arch"
    flags=$(echo $flags | sed 's/-arch=sm_\([0-9]*a\)/-gencode arch=compute_\1,code=sm_\1/')
    [ -x "$bin" ] || "$nvcc" $flags -o "$bin" "$src" -L"$stub" -l:libcuda.so.1
  done < "$pkg/calibration/manifest"
  "$nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' > "$pkg/calibration/nvcc-version"
  cp "$0" "$pkg/calibration/run.sh"
  tar czf "$out" -C "$pkg" calibration
  exit 0
fi
part=${1:?usage: measurements/run.sh PART DIR}
dir=${2:?usage: measurements/run.sh PART DIR}
prebuilt=${PREBUILT:-}
nvcc=${NVCC:-nvcc}
mkdir -p "$dir/$part/out"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# LOCK_MHZ=N: the SM clock locked at N MHz while the benches run (nvidia-smi -lgc, as root or through
# sudo) and reset after. A part's cases simulate one clock (the A100's 1095 MHz); unlocked, it boosts
# past it, and the comparison refuses files measured more than 2% away.
if [ -n "${LOCK_MHZ:-}" ]; then
  smi=nvidia-smi
  [ "$(id -u)" = 0 ] || smi="sudo -n nvidia-smi"
  $smi -lgc "$LOCK_MHZ,$LOCK_MHZ" >&2
  trap 'rm -rf "$work"; $smi -rgc >&2 || true' EXIT
fi
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
if [ -n "$prebuilt" ]; then
  nvccv=$(cat "$prebuilt/nvcc-version")
  awk -v p="$part/" 'index($1, p) == 1' "$prebuilt/manifest" > "$work/manifest"
else
  nvccv=$("$nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')
  lake exe calibrate --manifest | awk -v p="$part/" 'index($1, p) == 1' > "$work/manifest"
fi
[ -s "$work/manifest" ] || { echo "no calibration case reads results of part $part"; exit 1; }
# A file the cases read under more than one bench came from a combined run: listed, not generated.
cut -d' ' -f1 "$work/manifest" | sort | uniq -d > "$work/several"
while read -r f; do
  echo "$dir/$f: not generated (the cases read it under several benches: $(awk -v f="$f" '$1 == f {print $2}' "$work/manifest" | tr '\n' ' '))"
done < "$work/several"
grep -v -F -f "$work/several" "$work/manifest" > "$work/single" || true
while read -r file src arch flags; do
  bin="$work/$(basename "$src" .cu)-$arch"
  # An architecture-specific target (`-arch=sm_100a`) as its SASS alone: CUDA 13's nvcc also embeds generic PTX for
  # the `-arch` shorthand (compute_100), which cannot hold the target's own instructions (tcgen05): ptxas refuses it.
  flags=$(echo $flags | sed 's/-arch=sm_\([0-9]*a\)/-gencode arch=compute_\1,code=sm_\1/')
  if [ -n "$prebuilt" ]; then
    bin="$prebuilt/$(basename "$src" .cu)-$arch"
  else
    [ -x "$bin" ] || "$nvcc" $flags -o "$bin" "$src" -lcuda
  fi
  # The clocks while the bench runs: sampled once a second, the median kept.
  ( while true; do nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv,noheader,nounits | head -1; sleep 1; done ) > "$work/clocks" &
  sampler=$!
  "$bin" > "$work/out"
  kill "$sampler" 2>/dev/null || true
  sm=$(cut -d, -f1 "$work/clocks" | tr -d ' ' | sort -n | awk '{a[NR]=$1} END {print a[int((NR + 1) / 2)]}')
  mem=$(cut -d, -f2 "$work/clocks" | tr -d ' ' | sort -n | awk '{a[NR]=$1} END {print a[int((NR + 1) / 2)]}')
  { echo "# nvgpu-lean results part=$part gpu=$gpu sm_clock_mhz=$sm mem_clock_mhz=$mem driver=$driver nvcc=$nvccv flags=$(echo $flags | tr ' ' ',') date=$(date -u +%Y-%m-%dT%H:%M:%SZ) bench=$src"
    cat "$work/out"; } > "$dir/$file"
  echo "$dir/$file: $(wc -l < "$work/out") lines, SM $sm MHz"
done < "$work/single"
