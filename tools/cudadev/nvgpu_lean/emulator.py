"""JAX programs on an emulated GPU from a process that has none: the program exported for CUDA where it is
traced (`jax.export`), run by a server process that holds one emulated GPU (`python -m nvgpu_lean.emulator`
under env.sh), its outputs handed back (`programs.on_gpu` wraps a function so). A Pallas kernel's launch, exported from a CPU process, runs as
ptxas compiled it, on the simulator, where Pallas's interpreter would run its Python.

    from nvgpu_lean import Emulator          # a bundle's python/ (tools/cudadev/bundle.sh)
    gpu = Emulator.for_target("sm_90a")      # the part of that target (`PARTS`), its server started once
    outputs = gpu.run(exported.serialize(), [x, y])

The server runs functional launches (NVGPU_LEAN_TIMED=1 in its environment: timed, each reply then
carrying the program's simulated nanoseconds); its modules and launch results cache where NVGPU_LEAN_CACHE and
NVGPU_LEAN_LAUNCH_CACHE say, so a program run before simulates nothing. Requests and replies are pickled
frames, each behind its 8-byte length (both sides need `flatbuffers`, which jax.export's serialization
imports): {"key", "program" (the first time a key is sent), "args"} and
{"outputs", "seconds", "device_ns"} or {"error"}.
"""

import atexit
import hashlib
import os
import pickle
import struct
import subprocess
import sys
import threading
import time

PYTHON = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
"""The directory holding this package and jax_mesh.py: a bundle's python/, or tools/cudadev."""

PARTS = {"sm_80": "a100-80", "sm_90a": "h100", "sm_100a": "b200", "sm_103a": "b300", "sm_120a": "rtxpro6000"}
"""The part each target's programs run on: the most common GPU of the target among the parts the simulator
models (NV/Arch, tools/cudadev/README.md's NVGPU_LEAN_GPU)."""


def _frames(stream):
    while True:
        head = stream.read(8)
        if len(head) < 8:
            return
        (n,) = struct.unpack("<Q", head)
        yield pickle.loads(stream.read(n))


def _send(stream, value) -> None:
    data = pickle.dumps(value, protocol=5)
    stream.write(struct.pack("<Q", len(data)) + data)
    stream.flush()


class EmulatorError(RuntimeError):
    """A program the server could not run: its traceback, or the server's end and its last words."""


class Emulator:
    """One server process holding the emulated part `part` (an NVGPU_LEAN_GPU key), started on first use
    and ended with this process. Calls from several threads take turns."""

    _servers: dict = {}
    _made = threading.Lock()

    @classmethod
    def for_target(cls, target: str) -> "Emulator":
        """The server of `target`'s part (`PARTS`), one per part in this process."""
        return cls.of(PARTS[target])

    @classmethod
    def of(cls, part: str) -> "Emulator":
        with cls._made:
            if part not in cls._servers:
                cls._servers[part] = cls(part)
            return cls._servers[part]

    def __init__(self, part: str):
        self.part = part
        self._lock = threading.Lock()
        self._known: set[str] = set()
        self._proc = None

    def _start(self):
        env = dict(os.environ, NVGPU_LEAN_GPU=self.part)
        # The program's environment is the emulated device's (env.sh), not this process's platform.
        env.pop("JAX_PLATFORMS", None)
        # The host's GPUs kept for the accelerated mode's harness (harness.h's `hostVisible`) before they go.
        if "CUDA_VISIBLE_DEVICES" in env:
            env.setdefault("NVGPU_LEAN_HOST_DEVICES", env["CUDA_VISIBLE_DEVICES"])
        env.pop("CUDA_VISIBLE_DEVICES", None)
        # env.sh finds its bundle as ./nvgpu-lean where its shell names no file of its own (sh's `.`).
        bundle = os.path.dirname(PYTHON)
        command = (f'cd "{os.path.dirname(bundle)}" && . "./{os.path.basename(bundle)}/env.sh" && '
                   f'exec "{sys.executable}" -m nvgpu_lean.emulator')
        self._proc = subprocess.Popen(["sh", "-c", command], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, env=env)
        self._stderr: list[str] = []
        threading.Thread(target=self._drain, daemon=True).start()
        atexit.register(self.close)

    def _drain(self):
        for line in self._proc.stderr:
            self._stderr = (self._stderr + [line.decode(errors="replace")])[-200:]
            if os.environ.get("NVGPU_LEAN_VERBOSE"):
                sys.stderr.write(f"[{self.part}] {line.decode(errors='replace')}")

    def run(self, program: bytes, args) -> list:
        """`program`'s outputs (a serialized `jax.export.Exported`) on `args` (NumPy arrays), as NumPy
        arrays in its flattened output order."""
        return self.call(program, args)["outputs"]

    def call(self, program: bytes, args) -> dict:
        """`run`'s reply whole: its outputs, the server's seconds and, timed, the device's nanoseconds."""
        key = hashlib.sha256(program).hexdigest()
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start()
                self._known.clear()
            request = {"key": key, "program": None if key in self._known else program, "args": list(args)}
            try:
                _send(self._proc.stdin, request)
                reply = next(_frames(self._proc.stdout), None)
            except (BrokenPipeError, OSError):
                reply = None
            if reply is None:
                time.sleep(0.2)
                raise EmulatorError(f"the {self.part} server ended (exit {self._proc.poll()}):\n"
                                    + "".join(self._stderr[-60:]))
            if "error" in reply:
                raise EmulatorError(f"the {self.part} server could not run the program:\n{reply['error']}")
            self._known.add(key)
            return reply

    def close(self):
        if self._proc is not None and self._proc.poll() is None:
            self._proc.stdin.close()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()


def serve() -> None:
    """The server: JAX on the one emulated device NVGPU_LEAN_GPU names (jax_mesh.setup), each program
    deserialized and compiled once by its key, each request's outputs back as NumPy arrays."""
    sys.path.insert(0, PYTHON)
    from jax_mesh import check_devices, setup

    out = sys.stdout.buffer
    sys.stdout = sys.stderr
    jax = setup()
    check_devices(jax)
    import traceback

    from jax import export
    device = jax.devices()[0]
    lib = None
    if os.environ.get("NVGPU_LEAN_TIMED") == "1":
        import ctypes
        lib = ctypes.CDLL("libcuda.so.1")
        lib.nvgpuLeanDeviceNs.restype = ctypes.c_uint64
        lib.nvgpuLeanDeviceNs.argtypes = [ctypes.c_int]
    programs = {}
    for request in _frames(sys.stdin.buffer):
        t0 = time.monotonic()
        try:
            key = request["key"]
            if key not in programs:
                programs[key] = jax.jit(export.deserialize(bytearray(request["program"])).call)
            args = [jax.device_put(a, device) for a in request["args"]]
            before = _device_ns(lib)
            outs = jax.block_until_ready(programs[key](*args))
            after = _device_ns(lib)
            _send(out, {"outputs": [jax.device_get(o) for o in jax.tree.leaves(outs)],
                        "seconds": time.monotonic() - t0,
                        "device_ns": None if before is None else after - before})
        except Exception:
            _send(out, {"error": traceback.format_exc()})


def _device_ns(lib):
    """The device's simulated nanoseconds so far (timed: the driver's clock, `nvgpuLeanDeviceNs`); None
    functional."""
    return None if lib is None else lib.nvgpuLeanDeviceNs(0)


if __name__ == "__main__":
    serve()
