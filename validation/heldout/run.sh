#!/bin/bash
# One held-out cell on an emulated GPU (GPU, a part of NV.Arch.parts; b300 by default), no GPU: Dew's cell CELL (heldout.py) in the Dew checkout DEW, the launches
# whose kernel names contain TIMED (a comma list) simulated and timed at CLOCK MHz, every other launch run
# functionally. NVGPU_LEAN_HOME is an unpacked bundle. Each timed launch's log line and report go to stdout.
#   CELL=gmm CLOCK=1817 TIMED=dew_gmm__lf8a33ef630 [GPU=b300] [TSIM=1] DEW=../dew NVGPU_LEAN_HOME=... bash run.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${DEW:?}"
export NVGPU_LEAN_CACHE=${NVGPU_LEAN_CACHE:-$HOME/.cache/nvgpu-lean-heldout} NVGPU_LEAN_HOME=${NVGPU_LEAN_HOME:?}
export NVGPU_LEAN_GPU=${GPU:-b300} NVGPU_LEAN_CLOCK=${CLOCK:?} NVGPU_LEAN_TIMED=${TIMED:?} NVGPU_LEAN_VERBOSE=1
export NVGPU_LEAN_UNCHECKED=1 NVGPU_LEAN_REPORT=1 MODE=once CELL=${CELL:?} PYTHONPATH=src:tools:tests
# TSIM=1: the timed launches timed by the bundle's tools/tsim (`NV.Core.TsimRun`), the same cycles in less time.
if [ "${TSIM:-}" = 1 ]; then export NVGPU_LEAN_TSIM=$NVGPU_LEAN_HOME/bin/tsim; fi
# TSIM_KEEP=DIR: the recordings kept there, to time again with bin/tsim alone (`--set` what-ifs).
if [ -n "${TSIM_KEEP:-}" ]; then export NVGPU_LEAN_TSIM_KEEP=$TSIM_KEEP; fi
# TSIM_CHECK=1: the engine times each timed launch too, and the reports are compared (`tsim check`).
if [ "${TSIM_CHECK:-}" = 1 ]; then export NVGPU_LEAN_TSIM_CHECK=1; fi
t0=$(date +%s)
sh tools/build_rust.sh > "$here/rust.log" 2>&1 || { tail -20 "$here/rust.log"; exit 1; }
bash tools/nvgpu_lean_run.sh python -u "$here/heldout.py" > "$here/heldout.log" 2>&1; s=$?
echo "exit $s after $(( $(date +%s) - t0 )) s"
grep -a '^{\|launch of .*(simulated)\|rror\|report$\|^  ' "$here/heldout.log" | grep -av 'host wall, [0-9]* device cycles (simulated)$' | cut -c1-400 | tail -150
grep -a 'launch of .*'"${TIMED%%,*}" "$here/heldout.log" | cut -c1-400 | tail -20
exit $s
