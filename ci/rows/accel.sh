# The accelerated mode on this machine's GPU (a GPU session's row: on a machine without one it says so and runs
# nothing, as every row runs on the CI's CPU runners too): the bundle built
# and unpacked, its accel.sh and env.sh sourced, then tools/cudadev/accel_times.sh (a launch's kept cycles keyed by
# its parameters, each launch's cycles named) and accel_race.sh (another thread's copies into the page a cold
# launch writes, made while its lifted kernel builds, kept; resident and checked against the simulator), and accel_sparse.sh (a device whose reservation spans its size,
# a granule of it mapped: resident on the host's GPU, backed where mapped).
set -eu
nvidia-smi > /dev/null 2>&1 || { echo "accel: not run, no GPU on this machine"; exit 0; }
work=$(mktemp -d)
CUDA="$HOME/cuda" sh tools/cudadev/bundle.sh "$work/bundle.tar.gz" > /dev/null
tar xzf "$work/bundle.tar.gz" -C "$work"
. "$work/nvgpu-lean/accel.sh" "$HOME/cuda"
. "$work/nvgpu-lean/env.sh"
[ -n "${NVGPU_LEAN_ACCEL:-}" ] || { echo "accel: accel.sh left the accelerated mode off"; exit 1; }
export NVCC=${NVGPU_LEAN_ACCEL_NVCC:-$HOME/cuda/bin/nvcc}
sh tools/cudadev/accel_times.sh
sh tools/cudadev/accel_race.sh
sh tools/cudadev/accel_sparse.sh
