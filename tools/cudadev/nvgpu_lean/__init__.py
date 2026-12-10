"""nvgpu-lean's emulated GPUs from Python (a bundle's python/, tools/cudadev/bundle.sh): `Emulator`, a server
process holding one emulated part that runs exported JAX programs; `on_gpu`, a function whose calls run on
an emulated part from a process with no GPU; `pallas_on`, every Pallas launch built within run so, the rest of
the program on the CPU."""

from .emulator import PARTS, Emulator, EmulatorError
from .pallas import pallas_on
from .programs import on_gpu

__all__ = ["PARTS", "Emulator", "EmulatorError", "on_gpu", "pallas_on"]
