"""Dew's lock LOCK without its JAX packages (jax, jaxlib, the CUDA plugin and PJRT) and the index of the fork's
release it pinned, for the held-out workflow to install those at another release: `relock.py LOCK RELEASE`."""
import re
import sys

JAX = re.compile(r"^(jax|jaxlib|jax-cuda\d+-(plugin|pjrt))==")


def main(lock, release):
    out, skip = [], False
    for line in open(lock):
        if line.startswith("--extra-index-url") and "/staging/" in line and release not in line:
            continue
        if not line.startswith((" ", "\t")):
            skip = bool(JAX.match(line))
        if not skip:
            out.append(line)
    sys.stdout.write("".join(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
