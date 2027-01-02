#!/usr/bin/env python3
"""The picture `examples/checks/rotate.cu` turns: a sunset over mountains and water, 128 x 128 RGBA bytes, drawn from
formulas. `picture.py DIR` writes `rotate.expected.bin`, the picture upright, and `rotate.in.bin`, the same a quarter
turn counterclockwise."""

import math
import struct
import sys
from pathlib import Path

S = 128
HORIZON = 84
SUN = (64, 62, 15)


def mix(a, b, t):
    t = min(max(t, 0.0), 1.0)
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def sky(x, y):
    bands = [(0, (24, 18, 58)), (30, (92, 36, 108)), (56, (222, 84, 92)), (74, (252, 158, 84)), (90, (255, 214, 130))]
    color = next(mix(a, b, (y - ya) / (yb - ya)) for (ya, a), (yb, b) in zip(bands, bands[1:]) if y <= yb)
    sx, sy, r = SUN
    far = math.hypot(x - sx, y - sy)
    color = mix(color, (255, 232, 168), 0.75 * math.exp(-max(far - r, 0) / 13))
    return mix((255, 246, 212), color, far - r)


def ridge(x, base, height, phase):
    return base - height * (0.5 + 0.5 * math.sin(x / 17 + phase)) - 0.35 * height * abs(math.sin(x / 7.3 + 2 * phase)) \
        - 0.12 * height * math.sin(x / 2.9 + 5 * phase)


RIDGES = [((168, 74, 116), 78, 20, 0.4), ((104, 44, 96), 84, 22, 2.7), ((42, 22, 62), 90, 16, 4.6)]


def land(x, y):
    color = sky(x, y)
    for paint, base, height, phase in RIDGES:
        color = mix(color, paint, y - ridge(x, base, height, phase) + 0.5)
    return color


def pixel(x, y):
    if y < HORIZON:
        return land(x, y)
    # Water: the scene mirrored, rippled and darker, with the sun's path on it.
    depth = y - HORIZON
    ripple = 1.6 * math.sin(depth * 1.9 + math.sin(x / 9)) * (0.4 + depth / 30)
    color = mix(land(x + ripple, HORIZON - 1 - depth * 1.25), (20, 18, 52), 0.28 + depth / 110)
    path = math.exp(-((x - SUN[0] + 2 * ripple) / (5 + depth / 4)) ** 2) * (0.5 + 0.5 * math.sin(depth * 1.45))
    return mix(color, (255, 226, 158), 0.8 * path)


def main(out):
    upright = [[(*(int(min(max(c, 0), 255) + 0.5) for c in pixel(x, y)), 255) for x in range(S)] for y in range(S)]
    # A quarter turn clockwise takes row S - 1 - c, column r to row r, column c.
    turned = [[None] * S for _ in range(S)]
    for r in range(S):
        for c in range(S):
            turned[S - 1 - c][r] = upright[r][c]
    for name, rows in (("rotate.expected.bin", upright), ("rotate.in.bin", turned)):
        (out / name).write_bytes(b"".join(struct.pack("4B", *p) for row in rows for p in row))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
