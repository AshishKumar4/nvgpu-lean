"""A bundle's sitecustomize (tools/cudadev/bundle.sh puts it on PYTHONPATH with env.sh): JAX in every Python
process under env.sh starts on the emulated GPUs (`emulated_jax.install`); then the sitecustomize this one
stands before on sys.path (a distribution's own), as Python would have run it."""

import importlib.util
import os
import sys

import emulated_jax

emulated_jax.install()

_here = os.path.dirname(os.path.abspath(__file__))
for _entry in sys.path:
    _path = os.path.join(_entry or ".", "sitecustomize.py")
    if os.path.abspath(_entry or ".") != _here and os.path.isfile(_path):
        _spec = importlib.util.spec_from_file_location("_sitecustomize_next", _path)
        _spec.loader.exec_module(importlib.util.module_from_spec(_spec))
        break
