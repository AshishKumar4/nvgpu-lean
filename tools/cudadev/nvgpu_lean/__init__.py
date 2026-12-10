"""nvgpu-lean's emulated GPUs from Python (a bundle's python/, tools/cudadev/bundle.sh): `Emulator`, a server
process holding one emulated part that runs exported JAX programs; `on_gpu`, a function whose calls run on
an emulated part from a process with no GPU."""

from .emulator import PARTS, Emulator, EmulatorError
from .programs import on_gpu

__all__ = ["PARTS", "Emulator", "EmulatorError", "on_gpu"]
