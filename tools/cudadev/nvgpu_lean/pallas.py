"""Pallas launches run on an emulated GPU from a process with no GPU, the rest of the program on its CPU.

    from nvgpu_lean import pallas_on
    with pallas_on("sm_100a"):
        y = jax.jit(model)(x)       # each Pallas kernel the model builds runs on an emulated B200

Within the context every launch `jax.experimental.pallas.pallas_call` and `pallas.mosaic_gpu.kernel` build
is lowered natively for the target (its `interpret` flag dropped) and runs through `on_gpu`: the kernel
alone leaves the CPU, as ptxas compiled it, its references and everything around it staying where they
are. A project whose code picks interpreted or native paths by its own notion of the target sets that
notion too (Dew: `generation.assumed`).
"""

import contextlib

from .programs import on_gpu


@contextlib.contextmanager
def pallas_on(target: str):
    """Pallas's launch builders routed to `target`'s emulated part (`PARTS`) while the context is open."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import mosaic_gpu as plgpu

    saved = pl.pallas_call, plgpu.kernel

    def routed(build):
        def built(*args, **kwargs):
            kwargs.pop("interpret", None)
            return on_gpu(build(*args, **kwargs), target)
        return built

    pl.pallas_call, plgpu.kernel = routed(saved[0]), routed(saved[1])
    try:
        yield
    finally:
        pl.pallas_call, plgpu.kernel = saved
