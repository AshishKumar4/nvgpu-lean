"""JAX on a mesh of emulated devices (NVGPU_LEAN_GPU=h100x2, b200x8, ...): the setup a program needs
before JAX's CUDA backend starts, and a runner for any program.
    python tools/cudadev/jax_mesh.py PROGRAM.py [ARGS...]   # runs PROGRAM as __main__ on the mesh
The runner refuses (exit 2) to run on other devices than the mesh's, as where JAX_PLATFORMS=cpu is
inherited (a job's GPU-free prepare sets it), and says on stderr which it runs on.
"""
import os
import runpy
import sys


def devices_named() -> int:
    """The GPU count NVGPU_LEAN_GPU names (`b200x8` 8, `h100,h100` 2)."""
    spec = os.environ.get("NVGPU_LEAN_GPU", "h200")
    return sum(int(t.rsplit("x", 1)[1]) if "x" in t and t.rsplit("x", 1)[1].isdigit() else 1
               for t in spec.split(","))


def setup():
    """Import JAX for the emulated devices, before its backend starts; return the jax module (what a
    bundle's sitecustomize.py does for any process under its env.sh, emulated_jax.install, done explicitly)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import emulated_jax

    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    emulated_jax.defaults()
    import jax
    from jax._src import hardware_utils

    emulated_jax.ready(hardware_utils)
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
