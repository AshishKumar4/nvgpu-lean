"""Dew's lock LOCK with its JAX packages (jax, jaxlib, the CUDA plugin and PJRT) at the fork's release RELEASE,
hashed as the fork's index serves them, and without the index of the release it pinned: the fork's index keeps
its recent releases only. `relock.py LOCK RELEASE INDEX`."""
import re
import sys
import urllib.request

JAX = re.compile(r"^(jax|jaxlib|jax-cuda\d+-(?:plugin|pjrt))==")


def hashes(index, name, release):
    """The sha256 of every file of `name` at `release` the index lists."""
    request = urllib.request.Request(f"{index}/{name}/", headers={"User-Agent": "uv"})
    page = urllib.request.urlopen(request).read().decode()
    files = re.findall(r'href="[^"#]*/([^"/#]+)#sha256=([0-9a-f]{64})"', page)
    norm = name.replace("-", "_")
    return [h for f, h in files if f.startswith(f"{norm}-{release}-") or f.startswith(f"{name}-{release}-")]


def main(lock, release, index):
    out, skip = [], False
    for line in open(lock):
        if line.startswith("--extra-index-url") and "/staging/" in line:
            continue
        if not line.startswith((" ", "\t")):
            m = JAX.match(line)
            skip = bool(m)
            if m:
                hs = hashes(index, m.group(1), release)
                if not hs:
                    sys.exit(f"{m.group(1)} {release}: not on {index}")
                out.append(f"{m.group(1)}=={release} \\\n" + " \\\n".join(f"    --hash=sha256:{h}" for h in hs) + "\n")
        if not skip:
            out.append(line)
    sys.stdout.write("".join(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
