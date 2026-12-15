"""JAX's CUDA backend started on the emulated GPUs with no change to the program, as `python -m pytest`'s GPU
tests do on a machine with GPUs: `install` (which a bundle's sitecustomize.py runs in every Python process
under its env.sh, tools/cudadev/bundle.sh), or `defaults` and `ready` called by hand (jax_mesh.setup).

What it does:
- the environment's defaults for the emulated device (`defaults`): no autotuning, no collective
  rendezvous timeouts, no CUDA constraint check, no one-shot ragged all-to-all kernel;
- when JAX looks for NVIDIA device nodes (`jax._src.hardware_utils`), the driver's state file standing
  for one, and the emulated NCCL loaded before XLA dlopens its own (`ready`);
- the emulated device's libcupti loaded as the process starts (`profiler`).
"""

import importlib.abc
import importlib.util
import os
import sys


def defaults() -> None:
    """The environment JAX needs on the emulated device, where the caller set none of it."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    # JAX's CUDA plugin checks its CUDA libraries' versions (CUPTI's among them) at start; the bundle's
    # libcupti is no NVIDIA release.
    os.environ.setdefault("JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "1")
    flags = os.environ.get("XLA_FLAGS", "")
    # No autotuning: it times kernels with XLA's delay kernel, which spins on host memory (jax_check.py).
    if "xla_gpu_autotune_level" not in flags:
        flags += " --xla_gpu_autotune_level=0"
    # The devices run one kernel at a time between them, so a device can reach a collective minutes
    # after its peers: XLA's rendezvous would end the program after 40 seconds (8 x B200 did).
    for timeout in ("xla_gpu_first_collective_call_terminate_timeout_seconds",
                    "xla_gpu_first_collective_call_warn_stuck_timeout_seconds",
                    "xla_gpu_executable_terminate_timeout", "xla_gpu_executable_warn_stuck_timeout"):
        if timeout not in flags:
            flags += f" --{timeout}=86400"
    # XLA's ragged all-to-all runs as NCCL's collectives, not as its one-shot kernel: that kernel's devices
    # meet in a barrier kernel each runs, spinning until its peers' have signalled (MultiGpuBarrierKernel,
    # or through an NCCL window), and the devices run one kernel at a time between them, so the first
    # would spin forever (an expert-parallel step did, 30 minutes). XLA refuses NCCL's sends and receives
    # for it unless they are allowed.
    if _jaxlib_at_least(0, 12):
        for flag, value in (("xla_gpu_unsupported_use_ragged_all_to_all_one_shot_kernel", "false"),
                            ("xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl", "false"),
                            ("xla_gpu_allow_ragged_all_to_all_nccl_send_recv_fallback", "true")):
            if flag not in flags:
                flags += f" --{flag}={value}"
    os.environ["XLA_FLAGS"] = flags.strip()


def _jaxlib_at_least(major: int, minor: int) -> bool:
    """Whether the installed jaxlib is at least `major.minor` (an older one's XLA refuses a flag it lacks)."""
    import importlib.metadata
    import re

    try:
        found = re.match(r"(\d+)\.(\d+)", importlib.metadata.version("jaxlib"))
    except importlib.metadata.PackageNotFoundError:
        return False
    return bool(found) and (int(found[1]), int(found[2])) >= (major, minor)


def ready(hardware_utils) -> None:
    """JAX initializes its CUDA backend only where an NVIDIA device node exists (`/dev/nvidia0`,
    `/dev/nvidiactl`: `hardware_utils`). The emulated device has none; its driver's state file
    (`/dev/shm/nvgpu-lean-$UID`, tools/cudadev/state.h), written when the driver initializes, stands for
    one. The emulated NCCL (nccl.c) is loaded first, locally, so XLA's dlopen("libnccl.so.2") finds it
    and not NVIDIA's. Nothing changes on a machine with a GPU."""
    import ctypes

    state = f"/dev/shm/nvgpu-lean-{os.getuid()}"
    if not os.path.exists(state) and not hardware_utils.has_visible_nvidia_gpu():
        ctypes.CDLL("libcuda.so.1").cuInit(0)
    if state not in hardware_utils._NVIDIA_GPU_DEVICES:
        hardware_utils._NVIDIA_GPU_DEVICES.append(state)
    ctypes.CDLL("libnccl.so.2")


def profiler() -> None:
    """The bundle's libcupti (cupti.c) loaded under the names NVIDIA's has, `libcupti.so.13` and `.12`, before
    anything loads NVIDIA's, which cannot run over the emulated driver: XLA's dlopen (jax.profiler, JAX's
    profile-guided latency estimator) and PyTorch's libtorch_cpu, linked against it, then find this one."""
    import ctypes

    lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib")
    for version in (13, 12):
        path = os.path.join(lib, f"libcupti.so.{version}")
        if os.path.exists(path):
            ctypes.CDLL(path)


class _Readied(importlib.abc.MetaPathFinder):
    """Runs `ready` on `jax._src.hardware_utils` as it is first imported."""

    def find_spec(self, name, path, target=None):
        if name != "jax._src.hardware_utils":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        executed = spec.loader.exec_module

        def exec_module(module):
            executed(module)
            ready(module)

        spec.loader.exec_module = exec_module
        return spec


def install() -> None:
    """Where the environment names the emulated GPUs (NVGPU_LEAN_GPU): `profiler`; and where JAX's first
    platform is CUDA's (or none is named), `defaults`, and `ready` when JAX first imports hardware_utils."""
    if os.environ.get("NVGPU_LEAN_GPU"):
        profiler()
    if os.environ.get("NVGPU_LEAN_GPU") and os.environ.get("JAX_PLATFORMS", "cuda").split(",")[0] in ("cuda", "gpu"):
        defaults()
        sys.meta_path.insert(0, _Readied())
