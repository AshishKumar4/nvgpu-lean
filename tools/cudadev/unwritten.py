"""The unwritten check of a whole program on the emulated device (README, `NVGPU_LEAN_FILL`): its two
runs' device-to-host logs (`NVGPU_LEAN_D2H_LOG`), the first with fresh memory zero and the second
0xA5, record by record. A byte read back 0 in the first and 0xA5 in the second is one no kernel or
copy wrote (`NV.Launch.unwritten`'s rule). Records are paired in order; runs whose copies differ in
number, address or size are not comparable, and are reported so.

    python3 tools/cudadev/unwritten.py ZERO.log A5.log     # exit 0: none unwritten; 1: some; 2: not comparable
"""

import sys


def records(path):
    """(address, bytes) per record."""
    out = []
    with open(path, "rb") as f:
        while True:
            head = f.readline()
            if not head:
                return out
            word, address, size = head.split()
            if word != b"d2h":
                raise SystemExit(f"{path}: record {len(out)}: not a copy's header: {head[:60]!r}")
            data = f.read(int(size))
            if len(data) != int(size):
                raise SystemExit(f"{path}: record {len(out)}: {len(data)} of {int(size)} bytes")
            out.append((int(address, 16), data))


def ranges(zero, a5):
    """The byte ranges [start, end) read back 0 in the zero run and 0xA5 in the 0xA5 run."""
    found, start = [], None
    for i, (x, y) in enumerate(zip(zero, a5)):
        hit = x == 0 and y == 0xA5
        if hit and start is None:
            start = i
        elif not hit and start is not None:
            found.append((start, i))
            start = None
    if start is not None:
        found.append((start, len(zero)))
    return found


def main(first, second):
    zero, a5 = records(first), records(second)
    if len(zero) != len(a5):
        print(f"not comparable: {len(zero)} copies back in the zero run, {len(a5)} in the 0xA5 run")
        return 2
    unwritten = 0
    for i, ((ax, x), (ay, y)) in enumerate(zip(zero, a5)):
        if ax != ay or len(x) != len(y):
            print(f"not comparable: copy {i}: {len(x)} bytes from {ax:#x}, then {len(y)} bytes from {ay:#x}")
            return 2
        found = ranges(x, y)
        if found:
            n = sum(e - s for s, e in found)
            unwritten += n
            shown = ", ".join(f"[{s}, {e})" for s, e in found[:8])
            print(f"unwritten: copy {i}, {len(x)} bytes from {ax:#x}: {n} bytes at {shown}{' ...' if len(found) > 8 else ''}")
    total = sum(len(x) for _, x in zero)
    print(f"unwritten: {unwritten} of {total} bytes read back, in {len(zero)} copies" if unwritten
          else f"unwritten: none ({total} bytes read back, in {len(zero)} copies)")
    return 1 if unwritten else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
