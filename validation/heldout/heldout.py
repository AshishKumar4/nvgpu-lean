"""nvgpu-lean's held-out timing cells, never fitted to: Dew's kernels at real training shapes, compute-bound (the
MXFP8 grouped GEMM, attention at 32K keys) and memory-bound (the RMS norm's rows, the short conv, the gated delta
rule's recurrence at 32K tokens). The same script runs on the GPU and on its emulation (`run.sh`, on a CPU host such
as the dispatcher's emulated kind on Dew's CI fleet; the emulated B300 by default):

    MODE=device CELLS=gmm,attn32k,... python heldout.py     # CUPTI per kernel, median of 5 rounds of 3 calls
    MODE=once CELL=gmm python heldout.py                    # one call (on an emulated GPU nvgpu-lean's launch log
                                                            # gives its cycles; under ncu, its launches' counters)
    MODE=lower CHIP=sm103 python heldout.py                 # compile-only, every cell's launches named

Every line printed is one JSON record: the cell, its kernels with device milliseconds (device mode), the SM clock
nvidia-smi read across the timed rounds. A cell's kernels are named by their own names, by which a profiler's
counters on the real part and the emulator's timed launches are matched.
"""

import json
import os
import statistics
import subprocess
import sys
import time
import traceback
import zlib

import jax
import jax.numpy as jnp
import numpy as np


def emit(**record):
    print(json.dumps(record, default=str), flush=True)


def gmm():
    """An MXFP8 projection (dew_gmm), 2560->4096 at 12288 rows, native route; forward alone."""
    from dew.nn.kernels import generation, projections

    rows, depth, width = 12288, 2560, 4096
    keys = jax.random.split(jax.random.key(zlib.crc32(b"2560->4096")), 2)
    x = jax.random.normal(keys[0], (rows, depth), jnp.float32).astype(jnp.bfloat16)
    w = (jax.random.normal(keys[1], (1, depth, width), jnp.float32) / np.sqrt(depth)).astype(jnp.bfloat16)
    blocks = jnp.asarray([rows // 128], jnp.int32)

    def forward(x, w):
        with generation.chosen(mxfp8="mosaic"):
            return projections.mxfp8_projection(x, w, blocks, out_dtype=jnp.bfloat16)
    return forward, (x, w)


def attention(keys_, training):
    """Causal attention, 32 query heads over 8 key heads of 128, bf16, on the template (`attention_mainloop=
    'mosaic'`): forward, or forward and reverse (`training`)."""
    from dew.nn.attention import scaled_dot_product_attention as attend
    from dew.nn.kernels import generation

    q, k = (1, keys_, 32, 128), (1, keys_, 8, 128)
    xs = tuple(0.5 * jax.random.normal(jax.random.key(i), s, jnp.bfloat16) for i, s in enumerate((q, k, k, q)))

    def forward(q, k, v):
        return attend(q, k, v, causal=True, implementation="template")

    def step(q, k, v, cotangent):
        with generation.chosen(attention_mainloop="mosaic"):
            if not training:
                return forward(q, k, v)
            out, pull = jax.vjp(forward, q, k, v)
            return pull(cotangent)
    return step, xs


def rms():
    """The RMS norm of 32768 rows of 4096 bf16 (a 4B model's step of 8 x 4096 tokens), forward and reverse, on
    the rows kernel (`implementation='pallas'`), its statistics in float32."""
    from dew.nn.norms import rms_normalized

    rng = jax.random.split(jax.random.key(4096), 3)
    x = jax.random.normal(rng[0], (32768, 4096), jnp.float32).astype(jnp.bfloat16)
    scale = 1 + 0.1 * jax.random.normal(rng[1], (4096,), jnp.float32)
    bar = jax.random.normal(rng[2], (32768, 4096), jnp.float32).astype(jnp.bfloat16)

    def step(x, scale, bar):
        def norm(x, s):
            return rms_normalized(x, s, 1e-6, jnp.bfloat16, False, False, True, implementation="pallas")
        out, pull = jax.vjp(norm, x, scale)
        return out, pull(bar)
    return step, (x, scale, bar)


CONV_PARTS = ((2048, 128), (2048, 128), (4096, None))


def conv(backward):
    """Qwen3.5-9B's short conv on the B300 operands (12288 packed tokens of 8192 channels, 4 taps, three
    parts), forward or its reverse."""
    from dew.nn.linear import causal_conv1d

    tokens, channels = 12288, 8192
    rng = np.random.default_rng(12288)
    real, lengths = tokens - 110, []
    while sum(lengths) < real:
        lengths.append(int(rng.integers(64, 3001)))
    lengths[-1] -= sum(lengths) - real
    segments = jnp.asarray(np.concatenate([np.full(n, i, np.int32) for i, n in enumerate(lengths)]
                                          + [np.full(tokens - real, len(lengths), np.int32)])[None])
    keys = jax.random.split(jax.random.key(9), 2 + len(CONV_PARTS))
    x = jax.random.normal(keys[0], (1, tokens, channels), jnp.float32).astype(jnp.bfloat16)
    taps = jax.random.uniform(keys[1], (channels, 4), jnp.float32, -0.5, 0.5)
    dys = tuple(jax.random.normal(key, (1, tokens, width), jnp.float32).astype(jnp.bfloat16)
                for key, (width, _) in zip(keys[2:], CONV_PARTS, strict=True))

    def run(x, taps, dys):
        def fn(x, taps):
            return causal_conv1d(x, taps, True, None, valid=None, segments=segments, parts=CONV_PARTS,
                                 dtype=jnp.bfloat16)
        if not backward:
            return fn(x, taps)
        return jax.vjp(fn, x, taps)[1](dys)
    return run, (x, taps, dys)


def gdn():
    """A gated delta net layer (16 key heads, 32 value heads of 128, width 2560: Qwen3.5-4B's) over one row of
    32768 packed tokens of 64-3000-token documents, forward and reverse: its short conv and the recurrence's
    chunked launches."""
    from dew.layout import coordinates
    from dew.nn.inputs import AttentionMetadata, MixerCall
    from dew.nn.linear import GatedDeltaNet

    tokens, width = 32768, 2560
    rng = np.random.default_rng(32768)
    real, lengths = tokens - 15, []
    while sum(lengths) < real:
        lengths.append(int(rng.integers(64, 3001)))
    lengths[-1] -= sum(lengths) - real
    segs = jnp.asarray(np.concatenate([np.full(n, i + 1, np.int32) for i, n in enumerate(lengths)]
                                      + [np.zeros(tokens - real, np.int32)])[None])
    layer = GatedDeltaNet(emb_features=width, num_k_heads=16, num_v_heads=32, head_k_dim=128, head_v_dim=128,
                          conv_kernel=4, dtype=jnp.bfloat16)
    call = MixerCall(metadata=AttentionMetadata(coordinates=coordinates(segments=segs, right_padded=True)))
    x = jax.random.normal(jax.random.key(1), (1, tokens, width), jnp.float32).astype(jnp.bfloat16)
    params = jax.jit(lambda key, x: layer.init(key, x, call))(jax.random.key(0), x)
    bar = jax.random.normal(jax.random.key(2), (1, tokens, width), jnp.float32)

    def step(params, x, bar):
        def loss(params, x):
            return jnp.sum(layer.apply(params, x, call).astype(jnp.float32) * bar)
        return jax.grad(loss, argnums=(0, 1))(params, x)
    return step, (params, x, bar)


CELLS = {
    "gmm": gmm,
    "attn32k": lambda: attention(32768, False),
    "attn32k_train": lambda: attention(32768, True),
    "rms": rms,
    "conv": lambda: conv(False),
    "conv_bwd": lambda: conv(True),
    "gdn32k": gdn,
}


def clocks(gpu):
    """The SM clock (MHz) nvidia-smi reports now, or None off a GPU's driver."""
    try:
        out = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return int(out.splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def device(names):
    from dew.telemetry.benchmark import device_time

    gpu = os.environ.get("GPU", "0")
    emit(device=jax.devices()[0].device_kind, jax=jax.__version__)
    failed = []
    with device_time() as timer:
        for name in names:
            try:
                fn, args = CELLS[name]()
                args = jax.block_until_ready(args)
                exe = jax.jit(fn)
                jax.block_until_ready(exe(*args))
                rounds, seen, mhz = [], None, []
                for _ in range(5):
                    samples = [timer.kernels(exe, *args) for _ in range(3)]
                    mhz.append(clocks(gpu))
                    rounds.append(statistics.median(sum(k.milliseconds for k in s) for s in samples))
                    seen = samples[-1]
                emit(cell=name, median_ms=statistics.median(rounds), rounds_ms=rounds,
                     kernels=[(k.name, k.milliseconds) for k in seen], sm_mhz=mhz)
            except Exception:  # noqa: BLE001 - every cell runs, each failure recorded
                failed.append(name)
                emit(cell=name, status="failed", error=traceback.format_exc()[-4000:])
    return failed


def lowered(names, chip):
    """Each cell traced and compiled for `chip` on a compile-only target (tests/kernel_compile.py's
    `lowered_for`), its launches' names: a cell's API checked before a GPU window runs it."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import kernel_calls

    failed = []
    for name in names:
        try:
            fn, args = CELLS[name]()
            abstract = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), args)
            with generation.assumed(chip):
                lowered = lowered_for(fn, abstract, chip)
            emit(cell=name, chip=chip, launches=sorted({c.name for c in kernel_calls(lowered, unrun=True)}))
        except Exception:  # noqa: BLE001 - every cell runs, each failure recorded
            failed.append(name)
            emit(cell=name, status="failed", error=traceback.format_exc()[-4000:])
    return failed


def once(name):
    # The operands drawn on the CPU and copied over: on an emulated GPU, drawing them there is a simulated
    # launch of its own each.
    with jax.default_device(jax.devices("cpu")[0]):
        fn, args = CELLS[name]()
        args = jax.block_until_ready(args)
    args = jax.device_put(args, jax.devices()[0])
    exe = jax.jit(fn).lower(*args).compile()
    began = time.time()
    out = jax.block_until_ready(exe(*args))
    finite = all(bool(np.isfinite(np.asarray(o, np.float32)).all()) for o in jax.tree.leaves(out))
    emit(cell=name, wall_seconds=round(time.time() - began, 1), finite=finite)


if __name__ == "__main__":
    mode = os.environ.get("MODE", "device")
    if mode == "once":
        once(os.environ["CELL"])
    elif mode == "lower":
        sys.exit(1 if lowered(os.environ.get("CELLS", ",".join(CELLS)).split(","), os.environ.get("CHIP", "sm103"))
                 else 0)
    else:
        sys.exit(1 if device(os.environ.get("CELLS", ",".join(CELLS)).split(",")) else 0)
