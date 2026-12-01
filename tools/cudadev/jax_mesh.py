"""JAX on a mesh of emulated devices (NVGPU_LEAN_GPU=h100x2, b200x8, ...): the setup a program needs
before JAX's CUDA backend starts, and a runner for any program.
    python tools/cudadev/jax_mesh.py PROGRAM.py [ARGS...]   # runs PROGRAM as __main__ on the mesh
The runner refuses (exit 2) to run on other devices than the mesh's, as where JAX_PLATFORMS=cpu is
inherited (a job's GPU-free prepare sets it), and says on stderr which it runs on.
"""
import ctypes
import os
import runpy
import sys


def devices_named() -> int:
    """The GPU count NVGPU_LEAN_GPU names (`b200x8` 8, `h100,h100` 2)."""
    spec = os.environ.get("NVGPU_LEAN_GPU", "h200")
    return sum(int(t.rsplit("x", 1)[1]) if "x" in t and t.rsplit("x", 1)[1].isdigit() else 1
               for t in spec.split(","))


def setup():
    """Import JAX for the emulated devices, before its backend starts; return the jax module."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    # The device has no profiler (CUPTI), whose version JAX's CUDA plugin checks at start.
    os.environ.setdefault("JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "1")
    # No autotuning: it times kernels with XLA's delay kernel, which spins on host memory (jax_check.py).
    flags = os.environ.get("XLA_FLAGS", "")
    if "xla_gpu_autotune_level" not in flags:
        flags += " --xla_gpu_autotune_level=0"
    # The devices run one kernel at a time between them, so a device can reach a collective minutes
    # after its peers: XLA's rendezvous would end the program after 40 seconds (8 x B200 did).
    for timeout in ("xla_gpu_first_collective_call_terminate_timeout_seconds",
                    "xla_gpu_first_collective_call_warn_stuck_timeout_seconds",
                    "xla_gpu_executable_terminate_timeout", "xla_gpu_executable_warn_stuck_timeout"):
        if timeout not in flags:
            flags += f" --{timeout}=86400"
    os.environ["XLA_FLAGS"] = flags.strip()
    import jax

    # The driver's state file stands for the device nodes JAX looks for (jax_check.py says why).
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from jax_check import emulated_device_visible

    emulated_device_visible()
    # The emulated NCCL (nccl.c), loaded before the backend starts: XLA's dlopen("libnccl.so.2")
    # then finds it loaded. Local, as XLA loads its libraries: the Lean runtime under it stays out
    # of the global namespace.
    ctypes.CDLL("libnccl.so.2")
    return jax


def check_devices(jax) -> None:
    """Exit (status 2) unless JAX's devices are the emulated ones NVGPU_LEAN_GPU names: JAX on another
    platform (an inherited JAX_PLATFORMS=cpu, which `setup` leaves as it is) runs the program without
    them, and the driver neither runs nor keeps anything of it. Where they are, says so on stderr
    (`jax_mesh.py: N emulated devices: KIND`), which a check of the run's evidence can require."""
    devices = jax.devices()
    if (len(devices) != devices_named() or
            not all(d.platform == "gpu" and d.device_kind.endswith("(nvgpu-lean)") for d in devices)):
        print(f"jax_mesh.py: JAX's devices are {[f'{d.platform} {d.device_kind}' for d in devices]}, not the "
              f"{devices_named()} emulated devices NVGPU_LEAN_GPU={os.environ.get('NVGPU_LEAN_GPU', 'h200')} "
              f"names (JAX_PLATFORMS={os.environ.get('JAX_PLATFORMS')})", file=sys.stderr, flush=True)
        sys.exit(2)
    print(f"jax_mesh.py: {len(devices)} emulated devices: {devices[0].device_kind}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    check_devices(setup())
    program = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(program, run_name="__main__")
