#!/usr/bin/env python3
"""The kernels of the browser demo, compiled: `fixtures.py` writes site/public/demo/kernels.

For each kernel and each target it is offered on, `<target>/<code>.sass` and `.elf` (what `cuobjdump` prints of the
pinned `nvcc`'s or `ptxas`'s cubin) and `<target>/<kernel>.json`, its launch spec from examples/ naming that listing:
`lake exe sim site/public/demo/kernels/sm_103a/rotate.json --gpu b300` runs what the page runs, with no CUDA tools.
`index.json` lists them. `<target>/<code>.refused.txt` is the compiler's error for a target it will not build one for. The files the specs read lie beside the target directories. Also the inputs and expected
outputs of the PTX kernels in site/public/demo/ptx, from their definitions; each of those must pass `ptxas`.

Needs the CUDA tools on PATH (tools/cuda/install.sh).
"""

import json
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "site/public/demo"
OUT = DEMO / "kernels"
ALL = ["sm_80", "sm_90a", "sm_100a", "sm_103a"]
BLACKWELL = ["sm_100a", "sm_103a"]
SPECS = {
    "examples/checks/rotate.json": ALL,
    "examples/checks/rotate_race.json": ALL,
    "examples/specs/tcgen05_gemm.json": BLACKWELL,
    "examples/specs/tcgen05_pair.json": BLACKWELL,
    "examples/specs/tcgen05_kinds.json": ["sm_100a"],
    "examples/specs/tc5mx.json": BLACKWELL,
    "examples/checks/tc_restage_race.json": BLACKWELL,
    "examples/checks/tc_restage_ordered.json": BLACKWELL,
}

# Sources whose specs mnist.py writes.
CODE = {"examples/specs/mnist.cu": ALL}
# What NVIDIA's compiler refuses, and its words for it: the B300's tensor core takes no INT8.
REFUSED = [("examples/specs/tcgen05_kinds.cu", "sm_103a")]


def tool(*args):
    return subprocess.run([str(a) for a in args], check=True, stdout=subprocess.PIPE, text=True).stdout


def listing(source, target, work):
    """`cuobjdump`'s two listings of `source` for `target`, compiled as `lake exe sim` compiles it (NV/Launch/Load.lean)."""
    cubin = work / f"{source.stem}.{target}.cubin"
    if source.suffix == ".ptx":
        ptx = work / f"{source.stem}.{target}.ptx"
        ptx.write_text(re.sub(r"(?m)^\.target .*$", f".target {target}", source.read_text(), count=1))
        tool("ptxas", f"-arch={target}", "-m64", ptx, "-o", cubin)
    else:
        tool("nvcc", "-cubin", "-O3", f"-arch={target}", source, "-o", cubin)
    return tool("cuobjdump", "-sass", cubin), tool("cuobjdump", "-elf", cubin)


def half(k):
    return struct.pack("<e", k)


def operand(rows, value):
    """A K-major operand of 16 halves a row without swizzling: 8 rows by 16 bytes to a core matrix, the two along K 128
    bytes apart (examples/specs/tcgen05_gemm.cu, `at`)."""
    out = bytearray(rows * 32)
    for r in range(rows):
        for k in range(16):
            at = (r // 8) * 256 + (k // 8) * 128 + (r % 8) * 16 + (k % 8) * 2
            out[at:at + 2] = half(value(r, k))
    return bytes(out)


def ptx_data():
    ptx = DEMO / "ptx"
    (ptx / "shared_sum.expected.bin").write_bytes(struct.pack("<I", sum(range(1, 129))))
    (ptx / "copy_wait.expected.bin").write_bytes(b"".join(struct.pack("<I", 2 * (t + 1)) for t in range(128)))
    a = operand(128, lambda i, k: (i + k) % 5 - 2)
    b = operand(64, lambda j, k: (3 * k + j) % 7 - 3)
    (ptx / "tensor_core.in.bin").write_bytes(a + b)
    shutil.copy(ROOT / "examples/specs/tcgen05_gemm.expected.bin", ptx / "tensor_core.expected.bin")
    with tempfile.TemporaryDirectory() as work:
        for source in sorted(ptx.glob("*.ptx")):
            tool("ptxas", "-arch=sm_103a", "-m64", source, "-o", Path(work) / "out.cubin")


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    index = {}
    with tempfile.TemporaryDirectory() as work:
        for path, targets in SPECS.items():
            path = ROOT / path
            spec = json.loads(path.read_text())
            source = (path.parent / spec["code"]).resolve()
            for target in targets:
                folder = OUT / target
                folder.mkdir(parents=True, exist_ok=True)
                if not (folder / f"{source.stem}.sass").exists():
                    sass, elf = listing(source, target, Path(work))
                    (folder / f"{source.stem}.sass").write_text(sass)
                    (folder / f"{source.stem}.elf").write_text(elf)
                here = json.loads(path.read_text())
                here["code"] = source.stem
                named = [b["init"] for b in here["buffers"] if b.get("init", {}).get("gen") == "file"]
                for entry, key in [(i, "path") for i in named] + [(e, "file") for e in here.get("expect", [])]:
                    shutil.copy(path.parent / entry[key], OUT / entry[key])
                    entry[key] = f"../{entry[key]}"
                (folder / path.name).write_text(json.dumps(here) + "\n")
            index[path.stem] = {"code": source.stem, "targets": targets, "source": str(source.relative_to(ROOT)),
                                "files": sorted(entry[key][3:] for entry, key in
                                                [(i, "path") for i in named] + [(e, "file") for e in here.get("expect", [])])}
        for path, targets in CODE.items():
            for target in targets:
                source = ROOT / path
                for text, suffix in zip(listing(source, target, Path(work)), ("sass", "elf")):
                    (OUT / target / f"{source.stem}.{suffix}").write_text(text)
    for source, target in REFUSED:
        source = ROOT / source
        done = subprocess.run(["nvcc", "-cubin", "-O3", f"-arch={target}", str(source), "-o", "/dev/null"], text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        said = re.search(r"error\s*: (.*)", done.stdout)
        if done.returncode == 0 or not said:
            raise SystemExit(f"{source} compiles for {target}: {done.stdout}")
        (OUT / target / f"{source.stem}.refused.txt").write_text(said[1] + "\n")
    (OUT / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    ptx_data()


if __name__ == "__main__":
    main()
