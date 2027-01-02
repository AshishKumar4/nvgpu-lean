#!/usr/bin/env python3
"""The digits the demo trains on and its kernels' launch specs: `mnist.py` writes site/public/demo/mnist and the specs
in site/public/demo/kernels (after fixtures.py, which compiles examples/specs/mnist.cu).

MNIST (LeCun, Cortes and Burges), from its public mirror: the first 1,024 training digits and the first 256 test digits,
each 28 x 28 digit's middle 24 x 24 averaged to 16 x 16 bytes. `images.bin` is their pixels, `labels.bin` their labels, a
byte each. `w1.bin` and `w2.bin` are the weights training starts from, normal with a standard deviation of
sqrt(2 / inputs) from a fixed seed.

`kernels/<target>/mnist<batch>.json`: one training step on the first batch (`lake exe sim` runs it). Its images are the
first 128 as floats, `kernels/mnist.x.bin`; the page writes all of them there, in the browser's memory.
"""

import gzip
import hashlib
import json
import random
import struct
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "site/public/demo"
MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
SHA = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
TRAIN, TEST = 1024, 256
# The images' rows: those, then a batch of room for a digit drawn on the page.
ROWS = TRAIN + TEST + 128
TARGETS = ["sm_80", "sm_90a", "sm_100a", "sm_103a"]
RATE = {16: 0.1, 64: 0.3, 128: 0.5}


def fetched(name):
    data = urllib.request.urlopen(MIRROR + name).read()
    if hashlib.sha256(data).hexdigest() != SHA[name]:
        raise SystemExit(f"{name}: not the archive it was")
    return gzip.decompress(data)


def small(digit):
    """A 28 x 28 digit's middle 24 x 24, each pixel of 16 x 16 the mean of the 1.5 x 1.5 it covers."""
    out = bytearray()
    for r in range(16):
        for c in range(16):
            total = 0
            for y, wy in ((3 * r // 2, 2 - r % 2), (3 * r // 2 + 1, 1 + r % 2)):
                for x, wx in ((3 * c // 2, 2 - c % 2), (3 * c // 2 + 1, 1 + c % 2)):
                    total += wy * wx * digit[28 * (y + 2) + x + 2]
            out.append((2 * total + 9) // 18)
    return bytes(out)


def split(images, labels, count):
    pixels = fetched(images)[16:]
    return [small(pixels[784 * i:784 * (i + 1)]) for i in range(count)], fetched(labels)[8:8 + count]


def floats(values):
    return b"".join(struct.pack("<f", v) for v in values)


def tensor_map(name, buffer, dims, lines, along):
    """A matrix in boxes of 32 floats by `lines` rows, swizzled as an operand whose rows run along K or across it."""
    return {"name": name, "dtype": "f32", "buffer": buffer, "dims": dims, "strides": [4 * dims[0]], "box": [32, lines],
            "swizzle": "128B" if along else "128B_atom_32B"}


def shared(target, n, k, a_along, b_along):
    """The shared memory a product of N columns over at most K takes (mnist.cu, `product`): 64 rows of D but on
    Blackwell, and but on Ampere the operands, a K-major one (and on Blackwell either) in whole boxes of 32 floats."""
    blackwell = target in ("sm_100a", "sm_103a")
    boxes = (k + 31) // 32
    a = 128 * boxes * 128 if a_along else 64 * k * 4
    b = n * boxes * 128 if b_along else (n + 31) // 32 * 128 * k if blackwell else n * k * 4
    return (0 if blackwell else 64 * n * 4) + (0 if target == "sm_80" else a + b)


def spec(batch, target):
    def launch(function, product, *params):
        given = [{"ordinal": i, **({"tensorMap": p} if "_by_" in p else {"ptr": p})} for i, p in enumerate(params)]
        return {"launch": {"code": "mnist", "function": function, "grid": [1], "block": [128],
                           "dynamicShared": shared(target, *product), "params": given}}

    def stored(name, path):
        return {"gen": "file", "path": path}

    rows = max(batch, 64)  # of D, and so of its first operand where that is K-major: tcgen05.mma takes no fewer
    return {
        "buffers": [
            {"name": "x", "bytes": ROWS * 1024, "init": stored("x", "../mnist.x.bin")},
            {"name": "labels", "bytes": ROWS * 4, "init": stored("labels", "../mnist.labels.bin")},
            {"name": "w1", "bytes": 64 * 1024, "init": stored("w1", "../mnist.w1.bin")},
            {"name": "w2", "bytes": 16 * 256, "init": stored("w2", "../mnist.w2.bin")},
            {"name": "h", "bytes": 128 * 256}, {"name": "p", "bytes": 128 * 64}, {"name": "dl", "bytes": 128 * 128},
            {"name": "dh", "bytes": 128 * 256}, {"name": "score", "bytes": 8},
            {"name": "now", "bytes": 12, "writes": [{"offset": 0, "s32": batch}, {"offset": 4, "s32": 0}, {"offset": 8, "f32": RATE[batch]}]}],
        "tensorMaps": [
            tensor_map("x_by_k", "x", [256, ROWS], rows, True), tensor_map("x_by_n", "x", [256, ROWS], batch, False),
            tensor_map("w1_by_k", "w1", [256, 64], 64, True),
            tensor_map("h_by_k", "h", [64, 128], rows, True), tensor_map("h_by_m", "h", [64, 128], batch, False),
            tensor_map("w2_by_k", "w2", [64, 16], 16, True), tensor_map("w2_by_n", "w2", [64, 16], 16, False),
            tensor_map("dl_by_k", "dl", [32, 128], rows, True), tensor_map("dl_by_n", "dl", [32, 128], batch, False),
            tensor_map("dh_by_m", "dh", [64, 128], batch, False)],
        "steps": [
            launch("forward1", (64, 256, True, True), "x_by_k", "w1_by_k", "x", "w1", "h", "now"),
            launch("forward2", (16, 64, True, True), "h_by_k", "w2_by_k", "h", "w2", "labels", "p", "dl", "score", "now"),
            launch("backward", (64, 16, True, False), "dl_by_k", "w2_by_n", "dl", "w2", "h", "dh", "now"),
            launch("update2", (16, 128, False, False), "h_by_m", "dl_by_n", "h", "dl", "w2", "now"),
            launch("update1", (256, 128, False, False), "dh_by_m", "x_by_n", "dh", "x", "w1", "now")],
    }


def main():
    train, train_labels = split("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", TRAIN)
    test, test_labels = split("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz", TEST)
    (DEMO / "mnist").mkdir(exist_ok=True)
    (DEMO / "mnist/images.bin").write_bytes(b"".join(train + test))
    labels = bytes(train_labels) + bytes(test_labels)
    kernels = DEMO / "kernels"
    (kernels / "mnist.labels.bin").write_bytes(struct.pack(f"<{ROWS}i", *labels, *[0] * (ROWS - len(labels))))
    (kernels / "mnist.x.bin").write_bytes(floats(v / 255 for image in train[:128] for v in image))
    draw = random.Random(1)
    (kernels / "mnist.w1.bin").write_bytes(floats(draw.gauss(0, (2 / 256) ** 0.5) for _ in range(64 * 256)))
    (kernels / "mnist.w2.bin").write_bytes(floats(draw.gauss(0, (2 / 64) ** 0.5) if c < 10 else 0.0 for c in range(16) for _ in range(64)))
    for batch in RATE:
        for target in TARGETS:
            (kernels / target / f"mnist{batch}.json").write_text(json.dumps(spec(batch, target)) + "\n")


if __name__ == "__main__":
    main()
