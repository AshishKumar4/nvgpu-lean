"""A JAX function run on an emulated GPU from a process whose JAX has none (its CPU alone).

    from nvgpu_lean import on_gpu
    kernel_on_b200 = on_gpu(kernel_call, "sm_100a")
    y = jax.jit(lambda x: kernel_on_b200(x) + 1)(x)     # the rest of the program stays on the CPU

Each call is traced where it is made, under the caller's contexts, and exported for CUDA (`jax.export`), so a
Pallas kernel is lowered natively for the target and compiled by ptxas, which an interpreter never sees; its
program runs on the target's emulated part (`Emulator.for_target`) through a host callback
(`jax.pure_callback`), so the call composes with `jax.jit` and `jax.vmap` in the CPU's program and only its own
program leaves the CPU. A call's arguments and results are arrays (pytrees of them).
"""

import numpy as np

from .emulator import Emulator

# Pallas's custom calls (Mosaic GPU's, Triton's), which jax.export's compatibility check does not list as stable.
_UNLISTED_TARGETS = ("mosaic_gpu", "mosaic_gpu_v2", "__gpu$xla.gpu.triton")


def on_gpu(fn, target: str):
    """`fn`, each call's program run on the emulated part of `target` (`sm_90a`, `sm_100a`: `PARTS`)."""
    import jax
    from jax import export

    checks = [export.DisabledSafetyCheck.custom_call(name) for name in _UNLISTED_TARGETS]

    def called(*args):
        leaves, tree = jax.tree.flatten(args)
        avals = [jax.ShapeDtypeStruct(np.shape(x), x.dtype) for x in leaves]
        out_tree = []

        def flat(*xs):
            outputs, structure = jax.tree.flatten(fn(*jax.tree.unflatten(tree, xs)))
            out_tree.append(structure)
            return outputs

        exported = export.export(jax.jit(flat), platforms=("cuda",), disabled_checks=checks)(*avals)
        program = bytes(exported.serialize())
        emulator = Emulator.for_target(target)
        results = tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in exported.out_avals)

        def host(*xs):
            return tuple(emulator.run(program, [np.asarray(x) for x in xs]))

        outputs = jax.pure_callback(host, results, *leaves, vmap_method="sequential")
        return jax.tree.unflatten(out_tree[-1], list(outputs))

    return called
