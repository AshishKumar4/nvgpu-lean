#!/usr/bin/env python3
"""The simulator as a WebAssembly module: Tools/WasmDemo.lean and what it imports, for the browser.

    build.py c                  the C of the library modules of Lean it needs, one file each, in .lake/build/wasm/c
    build.py link 64|32 OUT     compile and link, into OUT: nvgpu64.mjs (the loader) and nvgpu64.wasm.gz

`lake build WasmDemo` first: it leaves the C of this repository's modules in .lake/build/ir. Lean ships no C for its own
library, only objects for the host, so `c` has the same compiler emit it from the sources the toolchain carries. `link`
needs `em++` on PATH. The module has one thread: no SharedArrayBuffer, so the page needs no isolation headers.

64: 64-bit memory, where a `Nat` below 2^63 and every `UInt32` is a machine word. 32 is for browsers without it, and
slower: there both are often allocated.
"""

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "tools/wasm"
BUILD = ROOT / ".lake/build/wasm"
ENTRY = "Tools.WasmDemo"

LEAN = (ROOT / "lean-toolchain").read_text().strip().split(":v")[1]
# Sources: Lean's runtime, its allocator at the version it pins, and libuv's headers (`uv.c`).
SOURCES = {
    "lean": (f"https://github.com/leanprover/lean4/archive/refs/tags/v{LEAN}.tar.gz", f"lean4-{LEAN}",
             "6747b099d03d3675f2716e7cf5924a16bfbf75822b13a3d36f51f933ffcc307b"),
    "mimalloc": ("https://github.com/microsoft/mimalloc/archive/refs/tags/v3.4.5.tar.gz", "mimalloc-3.4.5",
                 "19a43af0645c57d348e729d5b31e23e912582911bb1047f795790834d3416221"),
    "libuv": ("https://github.com/libuv/libuv/archive/refs/tags/v1.48.0.tar.gz", "libuv-1.48.0",
              "8c253adb0f800926a6cbd1c6576abae0bc8eb86a4f891049b72f9e5b7dc58f33"),
}
# The runtime's files for what a browser has none of: .olean files and TLS.
RUNTIME_WITHOUT = {"compact.cpp", "openssl.cpp"}


def run(cmd, **kw):
    done = subprocess.run([str(c) for c in cmd], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
    if done.returncode != 0:
        sys.exit(f"{' '.join(map(str, cmd))[:400]}\n{done.stdout[-6000:]}")
    return done.stdout


def parallel(what, work, items):
    began = time.time()
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        out = list(pool.map(work, items))
    print(f"{what}: {len(items)} in {time.time() - began:.0f} s", flush=True)
    return out


def source(name):
    url, inner, sha = SOURCES[name]
    path = BUILD / "src" / inner
    if not path.exists():
        data = urllib.request.urlopen(url).read()
        if hashlib.sha256(data).hexdigest() != sha:
            sys.exit(f"{url}: not the pinned archive")
        path.parent.mkdir(parents=True, exist_ok=True)
        archive = path.parent / f"{inner}.tar.gz"
        archive.write_bytes(data)
        with tarfile.open(archive) as tar:
            tar.extractall(path.parent, filter="data")
    return path


def runtime_source():
    """Lean's sources, two functions of its runtime without the argument no caller passes any more: WebAssembly checks a
    call's arity, where the host's calling convention ignores the difference."""
    lean = source("lean")
    io = lean / "src/runtime/io.cpp"
    text = io.read_text()
    fixed, count = re.subn(r"(lean_io_create_temp(?:file|dir))\(lean_object \* /\* w \*/\)", r"\1()", text)
    if count:
        io.write_text(fixed)
    return lean


def toolchain():
    return Path(run(["lean", "--print-prefix"], cwd=ROOT).strip())


def file_of(root, module):
    return root.joinpath(*module.split(".")).with_suffix(".lean")


def modules():
    """This repository's modules, and Lean's own, that ENTRY reaches at run time; and those of Lean's that this
    repository's import directly."""
    lean = toolchain() / "src/lean"
    ours, theirs, direct = set(), set(), set()
    level = [ENTRY]
    while level:
        files = [file_of(ROOT if file_of(ROOT, m).exists() else lean, m) for m in level]
        headers = json.loads(run(["lean", "--deps-json", *files], cwd=ROOT))["imports"]
        found = set()
        for module, header in zip(level, headers):
            if header["errors"]:
                sys.exit(f"{module}: {header['errors']}")
            mine = file_of(ROOT, module).exists()
            (ours if mine else theirs).add(module)
            for imported in header["result"]["imports"]:
                # A `meta import` is used while the importing module compiles.
                if imported["isMeta"]:
                    continue
                found.add(imported["module"])
                if mine and not file_of(ROOT, imported["module"]).exists():
                    direct.add(imported["module"])
        level = sorted(found - ours - theirs)
    return sorted(ours), sorted(theirs), sorted(direct)


def emit_c():
    _, theirs, _ = modules()
    src = toolchain() / "src/lean"
    out = BUILD / "c"
    out.mkdir(parents=True, exist_ok=True)

    def emit(module):
        target = out / f"{module}.c"
        if not target.exists():
            run(["lean", f"--root={src}", "-c", target, file_of(src, module)], cwd=src)

    parallel("Lean's modules to C", emit, theirs)


def link(bits, out):
    ours, theirs, direct = modules()
    lean, mimalloc, libuv = runtime_source(), source("mimalloc"), source("libuv")
    tool = toolchain()
    obj = BUILD / f"obj{bits}"
    obj.mkdir(parents=True, exist_ok=True)
    (obj / "githash.h").write_text('#define LEAN_GITHASH ""\n')
    # Initializing a module of Lean's from one of ours is initializing what it has at run time, not its macros.
    initializer = {m: "initialize_" + m.replace("_", "__").replace(".", "_") for m in direct}
    renamed = "".join(f"#define {i} runtime_{i}\n" for i in initializer.values())
    (obj / "runtime.h").write_text(renamed)

    memory = ["-sMEMORY64=1"] if bits == "64" else []
    common = ["-O3", "-DNDEBUG", "-ffp-contract=off", "-fdata-sections", "-fwasm-exceptions", *memory, "-I", tool / "include"]
    c = ["emcc", "-c", *common, "-w"]
    # `lean.h` takes LEAN_EMSCRIPTEN to mean 32-bit pointers, which only its runtime is right to be told here.
    generated = [*c, *([] if bits == "64" else ["-DLEAN_EMSCRIPTEN"])]
    cpp = ["em++", "-c", *common, "-w", "-std=c++20", "-DLEAN_EMSCRIPTEN", "-DLEAN_MULTI_THREAD",
           '-DLEAN_BUILD_TYPE="Release"', "-I", lean / "src", "-I", obj, "-I", libuv / "include"]
    ir = ROOT / ".lake/build/ir"

    jobs = [([*generated, BUILD / "c" / f"{m}.c"], f"{m}.o") for m in theirs]
    jobs += [([*generated, "-include", obj / "runtime.h", file_of(ir, m).with_suffix(".c")], f"{m}.o") for m in ours]
    runtime = [f for f in sorted((lean / "src/runtime").glob("*.cpp"))
               if f.name not in RUNTIME_WITHOUT | {"mimalloc.cpp"}]
    jobs += [([*cpp, f], f"rt_{f.stem}.o") for f in runtime if f.name != "object.cpp"]
    # `String.toList` ends its list in a boxed character, which is `[]` only where pointers have 64 bits.
    nil = "obj_res  r = lean_box_uint32(0);"
    text = (lean / "src/runtime/object.cpp").read_text()
    if text.count(nil) != 1:
        sys.exit(f"object.cpp: {text.count(nil)} of `{nil}`")
    (obj / "object.cpp").write_text(text.replace(nil, "obj_res  r = lean_box(0);"))
    jobs += [([*cpp, obj / "object.cpp"], "rt_object.o")]
    # As Lean's own build has it: the allocator and the runtime's allocation entry point in one unit.
    jobs += [([*cpp, "-DMI_MAX_ALIGN_SIZE=8", "-DMI_SECURE=0", "-I", mimalloc / "include",
               "-I", mimalloc / "src", lean / "src/runtime/mimalloc.cpp"], "rt_mimalloc.o")]
    jobs += [([*c, "-I", libuv / "include", HERE / f], f"{f}.o") for f in ("main.c", "uv.c")]

    def compile_one(job):
        cmd, name = job
        unit = Path(cmd[-1])
        # Kept between builds by what goes into it.
        key = hashlib.sha256(unit.read_bytes() + "\0".join([*map(str, cmd), renamed]).encode()).hexdigest()
        target, stamp = obj / name, obj / f"{name}.key"
        if not (target.exists() and stamp.exists() and stamp.read_text() == key):
            run([*cmd, "-o", target])
            stamp.write_text(key)
        return target

    objects = parallel(f"wasm{bits} objects", compile_one, jobs)
    out.mkdir(parents=True, exist_ok=True)
    response = obj / "objects.rsp"
    response.write_text("\n".join(map(str, objects)))
    loader = out / f"nvgpu{bits}.mjs"
    began = time.time()
    print(run([
        "em++", f"@{response}", "-o", loader, "-O3", "-fwasm-exceptions", *memory,
        "-sMODULARIZE", "-sEXPORT_ES6", "-sENVIRONMENT=worker,node", "-sMALLOC=emmalloc",
        "-sALLOW_MEMORY_GROWTH", "-sINITIAL_MEMORY=128MB", "-sMAXIMUM_MEMORY=4GB", "-sSTACK_SIZE=16MB",
        "-sEXPORTED_FUNCTIONS=_nvgpu_start,_nvgpu_answer", "-sEXPORTED_RUNTIME_METHODS=ccall,FS,getExceptionMessage", "-sEXPORT_EXCEPTION_HANDLING_HELPERS", "-sEXCEPTION_STACK_TRACES",
        "-sFORCE_FILESYSTEM",
        "-sINCOMING_MODULE_JS_API=instantiateWasm,print,printErr",
        "-sMIN_SAFARI_VERSION=150400", "-Wl,--fatal-warnings", "--emit-symbol-map"]))
    # The functions' names, which the module itself goes without.
    Path(f"{loader}.symbols").rename(BUILD / f"symbols{bits}")
    module = loader.with_suffix(".wasm")
    raw = module.read_bytes()
    packed = module.with_suffix(".wasm.gz")
    packed.write_bytes(gzip.compress(raw, 9, mtime=0))
    module.unlink()
    print(f"wasm{bits}: linked in {time.time() - began:.0f} s, {len(raw)} bytes, {packed.stat().st_size} gzipped")


if __name__ == "__main__":
    for needed in ("lean",) + (("em++",) if sys.argv[1:2] == ["link"] else ()):
        if not shutil.which(needed):
            sys.exit(f"{needed} is not on PATH")
    match sys.argv[1:]:
        case ["c"]:
            emit_c()
        case ["link", ("64" | "32") as width, folder]:
            link(width, Path(folder))
        case _:
            sys.exit(__doc__)
